"""Native CMU ASF/AMC forward kinematics, in meters with Z up.

ASF bones describe segments: ``positions[name]`` is the segment's END,
not its joint origin. This distinction matters when creating IK landmarks.
"""
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

Y_TO_Z = Rotation.from_euler("x", 90, degrees=True).as_matrix()
# CMU neutral body axes: forward +Z, left +X, up +Y (native Y-up).
ANATOMICAL_BASIS = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])


def load_asf_amc(asf_path, amc_path, fps=120.):
    text = Path(asf_path).read_text()
    length = float(re.search(r"\blength\s+([\d.]+)", text.split(":units")[1].split(":documentation")[0]).group(1))
    bones = {}
    for block in re.findall(r"\bbegin\s+(.*?)\bend\b", text.split(":bonedata")[1].split(":hierarchy")[0], re.S):
        fields = {parts[0]: parts[1:] for line in block.splitlines() if (parts := line.split())}
        name = fields["name"][0]
        bones[name] = dict(direction=np.array(fields["direction"], float),
                           length=float(fields["length"][0]),
                           axis=Rotation.from_euler(fields["axis"][3].lower(),
                               np.array(fields["axis"][:3], float), degrees=True).as_matrix(),
                           dof=fields.get("dof", []))
    hierarchy = {}
    for line in text.split(":hierarchy")[1].splitlines():
        parts = line.split()
        if len(parts) > 1:
            for child in parts[1:]:
                hierarchy[child] = parts[0]
    names = ["root"]
    while len(names) < len(bones) + 1:
        ready = [name for name in bones if name not in names and hierarchy[name] in names]
        if not ready:
            raise ValueError("Invalid ASF hierarchy")
        names.extend(ready)
    parents = np.array([-1] + [names.index(hierarchy[name]) for name in names[1:]])
    frames = []
    for line in Path(amc_path).read_text().splitlines():
        parts = line.split()
        if not parts or parts[0].startswith(("#", ":")):
            continue
        if parts[0].isdigit():
            frames.append({})
        else:
            frames[-1][parts[0]] = np.array(parts[1:], float)
    if len(frames) < 2:
        raise ValueError("AMC needs at least two frames")
    root_spec = text.split(":root")[1].split(":bonedata")[0]
    root_order = re.search(r"order\s+([^\n]+)", root_spec).group(1).split()
    root_axis = re.search(r"axis\s+(\w+)", root_spec).group(1)
    orientation = np.fromstring(re.search(r"orientation\s+([^\n]+)", root_spec).group(1), sep=" ")
    root_C = Rotation.from_euler(root_axis.lower(), orientation, degrees=True).as_matrix()
    pos = np.zeros((len(frames), len(names), 3))
    rot = np.zeros((len(frames), len(names), 3, 3))
    values = np.array([frame["root"] for frame in frames])
    pos[:, 0] = values[:, [root_order.index("T"+axis) for axis in "XYZ"]]
    rot[:, 0] = root_C @ Rotation.from_euler("xyz", values[:, [root_order.index("R"+axis) for axis in "XYZ"]], degrees=True).as_matrix()
    for j, name in enumerate(names[1:], 1):
        bone = bones[name]
        angles = np.zeros((len(frames), 3))
        values = np.array([frame.get(name, np.zeros(len(bone["dof"]))) for frame in frames])
        for k, dof in enumerate(bone["dof"]):
            if dof not in ("rx", "ry", "rz"):
                raise ValueError(f"Unsupported CMU bone DOF: {dof}")
            angles[:, "xyz".index(dof[1])] = values[:, k]
        joint = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        rot[:, j] = rot[:, parents[j]] @ bone["axis"] @ joint @ bone["axis"].T
        pos[:, j] = pos[:, parents[j]] + np.einsum("tij,j->ti", rot[:, j], bone["direction"]*bone["length"])
    pos = pos @ Y_TO_Z.T * (0.0254/length)
    pos -= np.array([*pos[0, 0, :2], 0.])
    # A left-multiply changes world axes; retain ASF's bone coordinate basis.
    rot = Y_TO_Z @ rot
    if not np.isfinite(pos).all() or not np.isfinite(rot).all():
        raise ValueError("Non-finite CMU FK")
    return dict(positions=pos, rotations=rot, parents=parents, names=names,
                fps=float(fps), kind="human", source_frames=len(frames))


def resample_motion(clip, fps=50.):
    duration = (len(clip["positions"])-1)/clip["fps"]
    times = np.arange(int(np.floor(duration*fps+1e-8))+1)/fps
    source_times = np.arange(len(clip["positions"]))/clip["fps"]
    values = clip["positions"].reshape(len(source_times), -1)
    pos = np.stack([np.interp(times, source_times, values[:, i]) for i in range(values.shape[1])], axis=1)
    pos = pos.reshape(len(times), -1, 3)
    rot = np.stack([Slerp(source_times, Rotation.from_matrix(clip["rotations"][:, j]))(times).as_matrix()
                    for j in range(len(clip["names"]))], axis=1)
    return dict(clip, positions=pos, rotations=rot, fps=float(fps))


def q1_landmarks(clip):
    """Map ASF joint origins to the human landmarks expected by Q1 contact IK.

    Quaternions use anatomical +X forward/+Y left/+Z up, not LAFAN bone
    frames. The retargeter must use identity orientation offsets for them.
    """
    ids = {name: i for i, name in enumerate(clip["names"])}
    pos, rot = clip["positions"], clip["rotations"]
    mapping = {"Hips": ("root", "root"), "Spine2": ("thorax", "thorax"),
               "Head": ("head", "head")}
    for prefix, side in (("l", "Left"), ("r", "Right")):
        mapping.update({side+"UpLeg": (prefix+"hipjoint", prefix+"femur"),
                        side+"Leg": (prefix+"femur", prefix+"tibia"),
                        side+"Foot": (prefix+"tibia", prefix+"foot"),
                        side+"FootMod": (prefix+"tibia", prefix+"foot"),
                        side+"Toe": (prefix+"toes", prefix+"foot"),
                        side+"Arm": (prefix+"clavicle", prefix+"humerus"),
                        side+"ForeArm": (prefix+"humerus", prefix+"radius"),
                        side+"Hand": (prefix+"radius", prefix+"hand")})
    positions = {name: pos[:, ids[p]].copy() for name, (p, _) in mapping.items()}
    quats = {name: Rotation.from_matrix(rot[:, ids[r]] @ ANATOMICAL_BASIS).as_quat(scalar_first=True)
             for name, (_, r) in mapping.items()}
    frames = [{name: (positions[name][i], quats[name][i]) for name in mapping} for i in range(len(pos))]
    return frames
