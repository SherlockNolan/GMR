"""Browse retargeted Q1 motion clips in Viser, without a simulator or policy.

Run with the GMR ``viewer`` extra. NPZ is the preferred interchange format;
trusted local GMR pickle exports are supported for reviewing earlier runs.
All MuJoCo state changes and playback operations belong to the main loop.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import pickle
import threading
import time

os.environ["MUJOCO_GL"] = "disable"

import mujoco
import numpy as np
import trimesh
import viser


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Entry:
    path: Path
    label: str
    category: str
    quality: str
    metadata: dict


@dataclass
class Motion:
    path: Path
    qpos: np.ndarray
    times: np.ndarray
    fps: float
    metadata: dict
    quality_ok: np.ndarray | None
    source_positions: np.ndarray | None
    source_parents: np.ndarray | None
    target_positions: np.ndarray | None
    quality_checks: dict[str, np.ndarray]
    metrics: dict[str, np.ndarray]


def model_joints(model):
    ids = [i for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    return [model.joint(i).name for i in ids], np.asarray([model.jnt_qposadr[i] for i in ids])


def scalar(value):
    array = np.asarray(value)
    return array.item() if array.size == 1 else value


class NumpyCompatibleUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Existing Q1 exports include NumPy 2 pickles; this runtime also supports NumPy 1.26.
        if module.startswith("numpy._core") and np.lib.NumpyVersion(np.__version__) < "2.0.0":
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


def load_motion(path: Path, joint_names: list[str], qpos_addresses: np.ndarray, nq: int) -> Motion:
    """Validate a complete candidate before replacing the currently loaded clip."""
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
    elif path.suffix in (".pkl", ".pickle"):
        # Pickle is only for the user's existing, trusted local GMR outputs.
        with path.open("rb") as stream:
            data = NumpyCompatibleUnpickler(stream).load()
    else:
        raise ValueError("Expected NPZ or a trusted GMR pickle")
    metadata = data.get("metadata", {})
    if isinstance(metadata, np.ndarray) and metadata.size == 1:
        metadata = scalar(metadata)
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    if not isinstance(metadata, dict):
        metadata = {}
    sidecar = path.with_suffix(".json")
    if sidecar.is_file():
        metadata = {**json.loads(sidecar.read_text()), **metadata}
    fps = float(scalar(data.get("fps", data.get("motion_fps", 50.0))))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Clip FPS must be finite and positive")

    positions = np.asarray(data.get("root_pos", data.get("root_position", [])), dtype=np.float64)
    joints = np.asarray(data.get("joint_pos", data.get("dof_pos", [])), dtype=np.float64)
    if "root_quat_wxyz" in data:
        rotations = np.asarray(data["root_quat_wxyz"], dtype=np.float64)
    elif "root_rot" in data:
        rotations = np.asarray(data["root_rot"], dtype=np.float64)
        order = str(scalar(data.get("quaternion_order", "xyzw")))
        if order == "xyzw":
            rotations = rotations[:, [3, 0, 1, 2]]
        elif order != "wxyz":
            raise ValueError(f"Unsupported quaternion_order: {order}")
    elif "qpos" in data:
        raw = np.asarray(data["qpos"], dtype=np.float64)
        if raw.ndim != 2 or raw.shape[1] != nq:
            raise ValueError("qpos does not match the selected Q1 model")
        positions, rotations, joints = raw[:, :3], raw[:, 3:7], raw[:, qpos_addresses]
    else:
        raise ValueError("Missing root_quat_wxyz (or legacy root_rot/qpos)")
    if positions.ndim != 2 or positions.shape[1:] != (3,) or len(positions) == 0:
        raise ValueError("root_pos must have shape [frames, 3]")
    frames = len(positions)
    if rotations.shape != (frames, 4) or joints.shape != (frames, len(joint_names)):
        raise ValueError("Q1 root/joint shapes or frame counts disagree")
    if "joint_names" in data:
        recorded = [str(name) for name in np.asarray(data["joint_names"]).tolist()]
        if len(set(recorded)) != len(recorded) or set(recorded) != set(joint_names):
            raise ValueError("Clip joint_names differ from the selected Q1 model")
        joints = joints[:, [recorded.index(name) for name in joint_names]]
    norms = np.linalg.norm(rotations, axis=1)
    if not all(np.isfinite(array).all() for array in (positions, rotations, joints)) or np.any(norms < 1e-8):
        raise ValueError("Clip contains nonfinite poses or invalid quaternions")
    qpos = np.zeros((frames, nq), dtype=np.float64)
    qpos[:, :3], qpos[:, 3:7] = positions, rotations / norms[:, None]
    qpos[:, qpos_addresses] = joints
    if "timestamps" in data:
        times = np.asarray(data["timestamps"], dtype=np.float64).reshape(-1)
        if times.shape != (frames,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("timestamps must be finite, increasing, and match the poses")
        times = times - times[0]
    else:
        times = np.arange(frames, dtype=np.float64) / fps
    quality = data.get("quality_ok")
    if quality is not None:
        quality = np.asarray(quality, dtype=bool).reshape(-1)
        if quality.shape != (frames,):
            raise ValueError("quality_ok must contain one recorded flag per frame")
    source_positions, source_parents = None, None
    if "source_positions" in data:
        source_positions = np.asarray(data["source_positions"], dtype=np.float64)
        source_parents = np.asarray(data.get("source_parents", []), dtype=np.int64)
        if (source_positions.ndim != 3 or source_positions.shape[0] != frames
                or source_positions.shape[2] != 3 or not np.isfinite(source_positions).all()):
            raise ValueError("source_positions must be finite [frames, source joints, 3]")
        count = source_positions.shape[1]
        if (source_parents.shape != (count,) or np.any(source_parents < -1)
                or np.any(source_parents >= count)):
            raise ValueError("source_parents must contain a valid parent index per source joint")
    target_positions = None
    if "target_positions" in data:
        target_positions = np.asarray(data["target_positions"], dtype=np.float64)
        if (target_positions.ndim != 3 or target_positions.shape[0] != frames
                or target_positions.shape[2] != 3 or not np.isfinite(target_positions).all()):
            raise ValueError("target_positions must be finite [frames, IK targets, 3]")
    quality_checks = {key: np.asarray(value, dtype=bool) for key, value in data.items()
                      if key.startswith("quality_") and key != "quality_ok" and np.asarray(value).shape == (frames,)}
    metrics = {key: np.asarray(data[key], dtype=float) for key in
               ("position_rmse_m", "foot_penetration_m", "body_penetration_m", "floor_correction_m")
               if key in data and np.asarray(data[key]).shape == (frames,)}
    return Motion(path, qpos, times, fps, metadata, quality, source_positions, source_parents,
                  target_positions, quality_checks, metrics)


def read_catalog(directory: Path, catalog: Path | None) -> list[Entry]:
    """Index metadata only; pose arrays are read after an explicit Load action."""
    entries = {}
    if catalog and catalog.is_file():
        if catalog.suffix == ".jsonl":
            records = []
            with catalog.open() as stream:
                for line in stream:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        # A growing catalog may end in an incomplete append.
                        continue
        else:
            records = json.loads(catalog.read_text())
            if isinstance(records, dict):
                records = records.get("clips", records.get("records", records.get("entries", [])))
        for row in records:
            value = next((row[key] for key in ("output_relative", "output_path", "output_npz", "npz", "output", "path", "motion_path")
                          if isinstance(row.get(key), str) and row[key]), None)
            if not value:
                continue
            path = Path(value)
            if not path.is_absolute():
                path = catalog.parent / path
            if str(row.get("status", "")).lower() in ("failed", "error", "pending", "running", "queued"):
                entries.pop(str(path.resolve()), None)
                continue
            if path.suffix not in (".npz", ".pkl", ".pickle") or not path.is_file():
                continue
            source = str(row.get("source_relative", ""))
            family = Path(source).parts[0] if len(Path(source).parts) > 1 else "Uncategorized"
            category = str(row.get("category", row.get("package", row.get("family", family))))
            quality = row.get("quality_ok", row.get("quality", "unknown"))
            if "quality_ok_fraction" in row:
                quality = float(row["quality_ok_fraction"]) >= 1.
            quality = "passed" if quality is True else "review" if quality is False else str(quality)
            label = str(row.get("clip_id", row.get("name", source or path.stem)))
            entries[str(path.resolve())] = Entry(path.resolve(), label, category, quality, row)
    else:
        for suffix in ("*.npz", "*.pkl", "*.pickle"):
            for path in directory.rglob(suffix):
                if any(part in ("contacts", ".download", "__pycache__") for part in path.relative_to(directory).parts):
                    continue
                label = str(path.relative_to(directory).with_suffix(""))
                entries[str(path.resolve())] = Entry(path.resolve(), label, "Uncategorized", "unknown", {})
    return sorted(entries.values(), key=lambda item: item.label)


class Intents:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest = {}
        self.actions = deque(maxlen=256)

    def put(self, name, value=None, *, coalesce=False):
        with self.lock:
            if coalesce:
                self.latest[name] = value
            else:
                self.actions.append((name, value))

    def take(self):
        with self.lock:
            values = list(self.actions) + list(self.latest.items())
            self.actions.clear()
            self.latest.clear()
        return values


def shape_mesh(model, geom):
    kind, size = model.geom_type[geom], model.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = int(model.geom_dataid[geom])
        va, vn = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        fa, fn = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
        return trimesh.Trimesh(model.mesh_vert[va:va + vn].copy(), model.mesh_face[fa:fa + fn].copy(), process=False)
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return trimesh.creation.box(extents=2 * size)
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return trimesh.creation.icosphere(radius=size[0], subdivisions=1)
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return trimesh.creation.cylinder(radius=size[0], height=2 * size[1], sections=20)
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return trimesh.creation.capsule(radius=size[0], height=2 * size[1], count=(8, 12))
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return trimesh.creation.icosphere(subdivisions=2).apply_scale(size)
    return None


class RobotScene:
    """Send static geometry once, then only update MuJoCo geom world poses."""
    def __init__(self, server, model, face_limit):
        self.model, self.server = model, server
        self.visuals, self.collisions = {}, {}
        self.root = server.scene.add_frame("/q1", show_axes=False)
        self.collision_root = server.scene.add_frame("/collision", show_axes=False, visible=False)
        self.axes = server.scene.add_frame("/root_axes", axes_length=.2, axes_radius=.004, visible=False)
        self.geometry_faces = 0
        warned = False
        for geom in range(model.ngeom):
            if int(model.geom_bodyid[geom]) == 0:
                continue
            visual = int(model.geom_group[geom]) == 1
            rgba = model.geom_rgba[geom].copy()
            if visual and rgba[3] <= 0:
                continue
            mesh = shape_mesh(model, geom)
            if mesh is None:
                continue
            if visual and face_limit and len(mesh.faces) > face_limit:
                try:
                    mesh = mesh.simplify_quadric_decimation(face_count=face_limit)
                except (ModuleNotFoundError, ImportError):
                    if not warned:
                        print("[VISER] fast-simplification unavailable; using original display meshes.", flush=True)
                        warned = True
            if visual:
                material = int(model.geom_matid[geom])
                if material >= 0:
                    rgba = model.mat_rgba[material].copy()
                color = tuple(map(int, np.clip(np.round(rgba[:3] * 255), 0, 255)))
                opacity = float(rgba[3])
            else:
                color, opacity = (250, 150, 45), .3
            name = f"/{'q1' if visual else 'collision'}/geom_{geom}"
            handle = server.scene.add_mesh_simple(name, vertices=np.asarray(mesh.vertices, np.float32),
                faces=np.asarray(mesh.faces, np.uint32), color=color, opacity=opacity,
                side="double", wireframe=not visual, cast_shadow=visual)
            (self.visuals if visual else self.collisions)[geom] = handle
            self.geometry_faces += len(mesh.faces)
        self.trail = server.scene.add_line_segments("/root_path", points=np.zeros((0, 2, 3), np.float32),
            colors=(50, 160, 235), line_width=2.)
        self.world = server.scene.add_frame("/world_axes", axes_length=.3, axes_radius=.004)
        self.grid = server.scene.add_grid("/ground_grid", width=100., height=100., cell_size=.1, section_size=1.)
        self.human_root = server.scene.add_frame("/human_source", show_axes=False, visible=False)
        self.human = server.scene.add_line_segments("/human_source/bones", points=np.zeros((0, 2, 3), np.float32),
            colors=(235, 165, 70), line_width=3.)
        self.human_points = server.scene.add_point_cloud("/human_source/joints", points=np.zeros((0, 3), np.float32),
            colors=(235, 165, 70), point_size=.018)
        self.human_label = server.scene.add_label("/human_source/label", text="Human source", position=(0., 1.5, 2.))
        self.targets = server.scene.add_point_cloud("/ik_targets", points=np.zeros((0, 3), np.float32),
            colors=(125, 230, 100), point_size=.025, visible=False)

    def update(self, data):
        with self.server.atomic():
            for geom, handle in list(self.visuals.items()) + list(self.collisions.items()):
                handle.position = data.geom_xpos[geom]
                quat = np.zeros(4)
                mujoco.mju_mat2Quat(quat, data.geom_xmat[geom])
                handle.wxyz = quat
            self.axes.position = data.qpos[:3]
            self.axes.wxyz = data.qpos[3:7]

    def set_path(self, motion):
        indices = np.unique(np.linspace(0, len(motion.qpos) - 1, min(2000, len(motion.qpos))).astype(int))
        points = motion.qpos[indices, :3].astype(np.float32)
        self.trail.points = np.stack((points[:-1], points[1:]), axis=1) if len(points) > 1 else np.zeros((0, 2, 3), np.float32)

    def update_overlays(self, motion, frame, source_offset):
        if motion.source_positions is not None:
            points = motion.source_positions[frame].astype(np.float32)
            children = np.flatnonzero(motion.source_parents >= 0)
            self.human.points = np.stack((points[motion.source_parents[children]], points[children]), axis=1)
            self.human_points.points = points
            self.human_root.position = (0., source_offset, 0.)
            self.human_label.position = points[0] + np.array([0., 0., .8])
        if motion.target_positions is not None:
            self.targets.points = motion.target_positions[frame].astype(np.float32)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-dir", type=Path, required=True)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "assets/q1/q1_contact_v2.xml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8135)
    parser.add_argument("--display-fps", type=float, default=25.)
    parser.add_argument("--visual-mesh-faces", type=int, default=0,
                        help="Optional per-geom display simplification; 0 preserves original surfaces (default)")
    parser.add_argument("--wait", action="store_true", help="Pause the replay clock while no browser is connected")
    parser.add_argument("--paused", action="store_true")
    parser.add_argument("--clip", help="Initial filename/ID substring; the first matching clip will be loaded")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.display_fps <= 0 or args.visual_mesh_faces < 0:
        raise SystemExit("Display FPS must be positive; mesh face limit must be nonnegative")
    args.motion_dir = args.motion_dir.expanduser().resolve()
    if args.catalog is None and (args.motion_dir / "catalog.jsonl").exists():
        args.catalog = args.motion_dir / "catalog.jsonl"
    if args.catalog:
        args.catalog = args.catalog.expanduser().resolve()
    model = mujoco.MjModel.from_xml_path(str(args.model.expanduser().resolve()))
    names, addresses = model_joints(model)
    if model.nq != 29 or len(names) != 22:
        raise SystemExit("This viewer expects the floating-base, 22-joint Q1 model")
    data = mujoco.MjData(model)
    server = viser.ViserServer(host=args.host, port=args.port, label="Q1 · retargeted motion dataset")
    server.scene.set_up_direction("+z")
    server.gui.configure_theme(control_width="medium")
    server.gui.main_panel.dock_right()
    scene = RobotScene(server, model, args.visual_mesh_faces)
    mujoco.mj_forward(model, data)
    scene.update(data)
    intents = Intents()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="q1-motion-reader")
    tabs = server.gui.add_tab_group()
    with tabs.add_tab("Controls"):
        with server.gui.add_folder("Camera"):
            track = server.gui.add_checkbox("Track camera", initial_value=True)
            camera_reset = server.gui.add_button("Reset camera")
        with server.gui.add_folder("Status"):
            status = server.gui.add_markdown("**Recorded reference replay**\n\nLoading catalog…")
            error_text = server.gui.add_markdown("")
        with server.gui.add_folder("Playback"):
            playing = server.gui.add_checkbox("Play", initial_value=not args.paused)
            step = server.gui.add_button("Step one recorded frame")
            reset = server.gui.add_button("Restart clip")
            speed = server.gui.add_slider("Playback speed", min=.1, max=3., step=.1, initial_value=1.)
            loop = server.gui.add_checkbox("Loop", initial_value=True)
        with server.gui.add_folder("Replay"):
            search = server.gui.add_text("Search name / action", initial_value=args.clip or "")
            category = server.gui.add_dropdown("Category", options=("All",), initial_value="All")
            quality = server.gui.add_dropdown("Recorded quality", options=("All", "Passed", "Needs review"), initial_value="All")
            refresh = server.gui.add_button("Refresh dataset")
            candidates = server.gui.add_dropdown("Candidate clip", options=("No completed clips",), initial_value="No completed clips")
            match_text = server.gui.add_markdown("")
            load = server.gui.add_button("Load selected clip")
            previous = server.gui.add_button("Previous match")
            following = server.gui.add_button("Next match")
            frame = server.gui.add_slider("Recorded frame", min=0, max=1, step=1, initial_value=0, disabled=True)
            clock_text = server.gui.add_markdown("")
    with tabs.add_tab("Visualization"):
        with server.gui.add_folder("Motion overlays"):
            trail = server.gui.add_checkbox("Show root trajectory", initial_value=True)
            root_axes = server.gui.add_checkbox("Show root axes", initial_value=False)
            human_source = server.gui.add_checkbox("Show human source", initial_value=False, disabled=True)
            source_offset = server.gui.add_slider("Human lateral offset (m)", min=.5, max=3., step=.1, initial_value=1.5)
            ik_targets = server.gui.add_checkbox("Show recorded IK targets", initial_value=False, disabled=True)
            server.gui.add_markdown("Blue shows the recorded Q1 root trajectory. Orange shows the recorded human skeleton with a display-only lateral offset. Poses use recorded samples and joint-name FK.")
        with server.gui.add_folder("Scene"):
            collision = server.gui.add_checkbox("Show collision geometry", initial_value=False)
            show_mesh = server.gui.add_checkbox("Show visual meshes", initial_value=True)
            show_grid = server.gui.add_checkbox("Show ground grid", initial_value=True)
            server.gui.add_markdown("Orange wireframes display the model collision geometry. Per-frame quality flags come from the retarget export.")
        with server.gui.add_folder("Display Quality"):
            display_fps = server.gui.add_slider("Pose publish limit (Hz)", min=5., max=32., step=1., initial_value=float(np.clip(args.display_fps, 5, 32)))
            performance = server.gui.add_markdown("")

    def update_callback(widget, action, *, value=True):
        @widget.on_update
        def updated(event):
            if event.client_id is not None:
                intents.put(action, widget.value if value else None, coalesce=True)

    for widget, action in ((track, "track"), (playing, "playing"), (speed, "speed"), (loop, "loop"),
                           (frame, "seek"), (search, "filter"), (category, "filter"), (quality, "filter"),
                           (trail, "scene"), (root_axes, "scene"), (collision, "scene"),
                           (human_source, "scene"), (source_offset, "overlay"), (ik_targets, "scene"),
                           (show_mesh, "scene"), (show_grid, "scene")):
        update_callback(widget, action)
    for widget, action in ((camera_reset, "camera_reset"), (step, "step"), (reset, "restart"),
                           (refresh, "refresh"), (load, "load"), (previous, "previous"), (following, "next")):
        widget.on_click(lambda _, name=action: intents.put(name))
    server.on_client_connect(lambda client: intents.put("client", client.client_id))

    entries, matches, options = [], [], {}
    motion, loaded_entry = None, None
    future, active_generation, generation, pending = None, 0, 0, None
    current_frame, current_time = 0, 0.
    wall_anchor, motion_anchor = time.monotonic(), 0.
    last_pose, last_text, last_rendered_frame = 0., 0., -1
    previous_root = data.qpos[:3].copy()
    published, performance_start = 0, time.monotonic()
    actual_hz = 0.
    needs_pose, needs_text = True, True
    last_error = ""

    def camera_reset_for(client):
        root = data.qpos[:3].copy()
        client.camera.position = root + np.array([1.4, -2., 1.])
        client.camera.look_at = root + np.array([0., 0., .12])
        client.camera.up_direction = (0., 0., 1.)

    def translate_camera(client, offset):
        position = np.asarray(client.camera.position).copy()
        look_at = np.asarray(client.camera.look_at).copy()
        client.camera.position = position + offset
        client.camera.look_at = look_at + offset

    def filter_entries():
        nonlocal matches, options
        query = search.value.casefold().strip()
        matches = [entry for entry in entries if (category.value == "All" or entry.category == category.value)
                   and (not query or query in (entry.label + " " + entry.category + " " + str(entry.metadata)).casefold())
                   and (quality.value == "All" or (quality.value == "Passed" and entry.quality.lower() in ("passed", "ok", "true"))
                        or (quality.value == "Needs review" and entry.quality.lower() in ("review", "false", "failed", "requires_review")))]
        options = {f"{index + 1:04d} · {entry.label}": entry for index, entry in enumerate(matches[:300])}
        old = candidates.value
        candidates.options = tuple(options) or ("No completed clips",)
        candidates.value = old if old in candidates.options else candidates.options[0]
        load.disabled = not bool(options)
        previous.disabled = following.disabled = not bool(options)
        match_text.content = f"**{len(matches):,} matches / {len(entries):,} indexed clips.** Showing the first 300; narrow the search to find any clip.\n\nSelection is a candidate until **Load selected clip** succeeds."

    def refresh_entries():
        nonlocal entries
        entries = read_catalog(args.motion_dir, args.catalog)
        categories = ("All", *sorted({entry.category for entry in entries}))
        old = category.value
        category.options = categories
        category.value = old if old in categories else "All"
        filter_entries()

    def request_load(entry):
        nonlocal generation, pending, needs_text
        generation += 1
        pending = (generation, entry)
        needs_text = True

    refresh_entries()
    if options:
        request_load(next(iter(options.values())))
    print(f"[Q1 DATASET VISER] http://{args.host}:{server.get_port()} · model={args.model} · catalog={args.catalog or args.motion_dir}", flush=True)
    print(f"[Q1 DATASET VISER] Indexed {len(entries)} completed clips; display geometry {scene.geometry_faces:,} triangles.", flush=True)
    try:
        while True:
            now = time.monotonic()
            for action, value in intents.take():
                if action in ("playing", "speed", "seek", "step", "restart", "loop"):
                    if motion is not None:
                        if action == "seek":
                            current_frame = int(np.clip(value, 0, len(motion.times) - 1))
                        elif action == "step":
                            playing.value = False
                            current_frame = min(current_frame + 1, len(motion.times) - 1)
                        elif action == "restart":
                            current_frame = 0
                        current_time = float(motion.times[current_frame])
                    wall_anchor, motion_anchor = now, current_time
                    needs_pose = needs_text = True
                elif action in ("refresh", "filter"):
                    try:
                        refresh_entries() if action == "refresh" else filter_entries()
                    except Exception as error:
                        last_error = f"Catalog: {type(error).__name__}: {error}"
                    needs_text = True
                elif action in ("load", "previous", "next") and options:
                    keys = list(options)
                    index = keys.index(candidates.value) if candidates.value in options else 0
                    if action != "load":
                        index = (index + (1 if action == "next" else -1)) % len(keys)
                        candidates.value = keys[index]
                    request_load(options[keys[index]])
                elif action in ("client", "camera_reset"):
                    for client in server.get_clients().values():
                        if value is None or client.client_id == value:
                            camera_reset_for(client)
                elif action == "track":
                    if track.value:
                        for client in server.get_clients().values():
                            offset = data.qpos[:3] + np.array([0., 0., .12]) - np.asarray(client.camera.look_at)
                            translate_camera(client, offset)
                elif action == "scene":
                    scene.root.visible = show_mesh.value
                    scene.collision_root.visible = collision.value
                    scene.grid.visible = show_grid.value
                    scene.trail.visible = trail.value
                    scene.axes.visible = root_axes.value
                    scene.human_root.visible = human_source.value and not human_source.disabled
                    scene.targets.visible = ik_targets.value and not ik_targets.disabled
                elif action == "overlay":
                    needs_pose = True

            if future is not None and future.done():
                try:
                    candidate_motion = future.result()
                    if active_generation == generation:
                        motion, loaded_entry = candidate_motion, active_entry
                        current_frame, current_time = 0, 0.
                        frame.max, frame.value, frame.disabled = max(1, len(motion.times) - 1), 0, False
                        scene.set_path(motion)
                        human_source.disabled = motion.source_positions is None
                        ik_targets.disabled = motion.target_positions is None
                        scene.human_root.visible = human_source.value and not human_source.disabled
                        scene.targets.visible = ik_targets.value and not ik_targets.disabled
                        last_rendered_frame = -1
                        wall_anchor, motion_anchor = now, 0.
                        last_error = ""
                        needs_pose = needs_text = True
                        print(f"[LOAD] {motion.path} · {len(motion.times)} frames · {motion.fps:g} Hz", flush=True)
                except Exception as error:
                    if active_generation == generation:
                        last_error = f"Load failed: {type(error).__name__}: {error}"
                        needs_text = True
                        print("[LOAD ERROR] " + last_error, flush=True)
                future = None
            if future is None and pending is not None:
                active_generation, active_entry = pending
                pending = None
                future = executor.submit(load_motion, active_entry.path, names, addresses, model.nq)
                needs_text = True

            if motion is not None:
                waiting = args.wait and not server.get_clients()
                if waiting or not playing.value:
                    wall_anchor, motion_anchor = now, current_time
                else:
                    current_time = motion_anchor + (now - wall_anchor) * speed.value
                    duration = float(motion.times[-1]) + 1. / motion.fps
                    if current_time >= duration:
                        if loop.value:
                            current_time %= duration
                            wall_anchor, motion_anchor = now, current_time
                        else:
                            current_time = float(motion.times[-1])
                            playing.value = False
                    current_frame = min(len(motion.times) - 1, int(np.searchsorted(motion.times, current_time, side="right") - 1))
                if (needs_pose or current_frame != last_rendered_frame) and now - last_pose >= 1. / display_fps.value:
                    data.qpos[:] = motion.qpos[current_frame]
                    mujoco.mj_forward(model, data)
                    root = data.qpos[:3].copy()
                    if previous_root is not None and track.value:
                        delta = root - previous_root
                        for client in server.get_clients().values():
                            translate_camera(client, delta)
                    previous_root = root
                    scene.update(data)
                    scene.update_overlays(motion, current_frame, source_offset.value)
                    frame.value = current_frame
                    interval = 1. / display_fps.value
                    last_pose = max(last_pose + interval, now - interval)
                    last_rendered_frame, needs_pose = current_frame, False
                    published += 1

            if now - performance_start >= 2.:
                actual_hz = published / (now - performance_start)
                published, performance_start = 0, now
            if needs_text or now - last_text >= 1.:
                loading = future is not None or pending is not None
                loaded = f"`{motion.path}`" if motion is not None else "None"
                mode = "Waiting for browser" if args.wait and not server.get_clients() else "Playing" if playing.value else "Paused"
                status.content = f"**Recorded reference replay** · {mode}\n\n**Loaded** {loaded}\n\n**Model** `{args.model}`\n\n{'Loading requested clip…' if loading else 'Ready' if motion else 'Waiting for completed retargeted clips. Click Refresh dataset.'}"
                error_text.content = f"**Last error** {last_error}" if last_error else ""
                if motion is not None:
                    quality_note = "not recorded" if motion.quality_ok is None else "passed" if motion.quality_ok[current_frame] else "**flagged for review**"
                    meta = {**(loaded_entry.metadata if loaded_entry else {}), **motion.metadata}
                    description = str(meta.get("description", meta.get("content_short_description", meta.get("source_relative", meta.get("category", "")))))
                    failed = [key.removeprefix("quality_").replace("_", " ") for key, values in motion.quality_checks.items()
                              if not values[current_frame]]
                    measurements = " · ".join(f"{key.removesuffix('_m').replace('_', ' ')} {values[current_frame] * 100:.1f} cm"
                                               for key, values in motion.metrics.items())
                    quality_details = ("\n\nFlagged checks — " + ", ".join(failed)) if failed else ""
                    clip_quality = "" if motion.quality_ok is None else f" · Clip QC {motion.quality_ok.mean():.1%} frames passed"
                    clock_text.content = f"**Frame** {current_frame + 1:,}/{len(motion.times):,} · **Time** {motion.times[current_frame]:.3f}/{motion.times[-1]:.3f} s\n\nRecorded rate **{motion.fps:g} Hz** · Frame QC {quality_note}{clip_quality}{quality_details}\n\n{measurements}\n\n{description}"
                performance.content = f"Server pose publications **{actual_hz:.1f} Hz**.\n\nDisplay triangles **{scene.geometry_faces:,}**. Static meshes are sent once."
                needs_text, last_text = False, now
            time.sleep(1. / 32.)
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        server.stop()


if __name__ == "__main__":
    main()
