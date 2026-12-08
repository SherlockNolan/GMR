"""Read BONES-SEED SOMA BVH into global transforms in Z-up meters.

BONES position channels contain absolute local translations in centimeters.
Each channel replaces the matching OFFSET coordinate. Rotations use intrinsic
Euler axes in the order declared independently by each joint. This loader
retains an optional ``Root`` wrapper and includes its transform in FK.

Output rotations are scalar-first ``wxyz`` quaternions. World coordinates use
``(x, y, z)_out = (x, -z, y)_source``. Joint-local axes remain the raw BVH axes.
No LAFAN, Kimodo, anatomical, or robot-specific orientation offsets are applied.
"""

from dataclasses import dataclass
from io import StringIO
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


Y_UP_TO_Z_UP = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])


@dataclass(frozen=True)
class BonesMotion:
    """Global source-joint motion with unmodified names and hierarchy order.

    ``rest_positions`` evaluates OFFSETs with identity local rotations and no
    animated channels. This is a BVH zero pose, which need not be an anatomical
    T-pose. Use a separately supplied neutral clip for orientation calibration.

    Resampling retains both endpoint times. ``fps`` is the effective uniform
    sampling rate, which can differ slightly from the requested rate when the
    source duration is not an integer multiple of the requested interval.
    """

    joint_names: tuple[str, ...]
    parents: np.ndarray
    positions: np.ndarray
    rotations_wxyz: np.ndarray
    fps: float
    times: np.ndarray
    source_fps: float
    source_frames: int
    rest_positions: np.ndarray
    rest_rotations_wxyz: np.ndarray

    @property
    def frame_time(self):
        return 1. / self.fps

    @property
    def duration(self):
        return float(self.times[-1])


def _parse_hierarchy(text):
    tokens = iter(re.findall(r"[{}]|[^\s{}]+", text))
    names, parents, offsets, layouts = [], [], [], []

    def expect(expected):
        found = next(tokens)
        if found != expected:
            raise ValueError(f"Expected {expected!r} in BVH hierarchy, found {found!r}")

    def offset():
        expect("OFFSET")
        return [float(next(tokens)) for _ in range(3)]

    def read_joint(parent):
        name = next(tokens)
        if name in names:
            raise ValueError(f"Duplicate BVH joint {name!r}")
        joint = len(names)
        names.append(name)
        parents.append(parent)
        expect("{")
        offsets.append(offset())
        expect("CHANNELS")
        count = int(next(tokens))
        if not 0 <= count <= 6:
            raise ValueError(f"Unsupported channel count for {name!r}: {count}")
        channels = tuple(next(tokens) for _ in range(count))
        allowed = {axis + kind for axis in "XYZ" for kind in ("position", "rotation")}
        if len(set(channels)) != count or any(channel not in allowed for channel in channels):
            raise ValueError(f"Invalid channels for {name!r}: {channels}")
        layouts.append(channels)
        while True:
            token = next(tokens)
            if token == "}":
                return
            if token == "JOINT":
                read_joint(joint)
            elif token == "End":
                expect("Site")
                expect("{")
                if not np.isfinite(offset()).all():
                    raise ValueError("Non-finite End Site OFFSET")
                expect("}")
            else:
                raise ValueError(f"Unexpected hierarchy token {token!r}")

    try:
        expect("HIERARCHY")
        expect("ROOT")
        read_joint(-1)
        if next(tokens, None) is not None:
            raise ValueError("Unexpected data after BVH hierarchy")
    except (StopIteration, RecursionError) as error:
        raise ValueError("Incomplete or excessively nested BVH hierarchy") from error
    offsets = np.asarray(offsets, dtype=np.float64)
    if not np.isfinite(offsets).all():
        raise ValueError("BVH OFFSET contains NaN or infinity")
    return tuple(names), np.asarray(parents, dtype=np.int64), offsets, layouts


def _global_transforms(local_positions, local_rotations, parents):
    """Evaluate each hierarchy level with all frames processed together."""
    positions = np.empty_like(local_positions)
    rotations = np.empty_like(local_rotations)
    for joint, parent in enumerate(parents):
        if parent < 0:
            positions[:, joint] = local_positions[:, joint]
            rotations[:, joint] = local_rotations[:, joint]
        else:
            positions[:, joint] = positions[:, parent] + np.einsum(
                "tij,tj->ti", rotations[:, parent], local_positions[:, joint]
            )
            rotations[:, joint] = rotations[:, parent] @ local_rotations[:, joint]
    return positions, rotations


def _world_quaternions(rotations):
    shape = rotations.shape[:-2]
    values = Rotation.from_matrix(
        (Y_UP_TO_Z_UP @ rotations).reshape(-1, 3, 3)
    ).as_quat(scalar_first=True).reshape(*shape, 4)
    if len(values) > 1:
        signs = np.where(np.sum(values[1:] * values[:-1], axis=-1) < 0., -1., 1.)
        values[1:] *= np.cumprod(signs, axis=0)[..., None]
    return values


def load_bones_bvh(path, target_fps=None):
    """Load a BONES-SEED BVH without changing translation or body orientation.

    An optional positive target FPS resamples local translations linearly and
    local rotations using SLERP before forward kinematics. Thus resampling
    preserves bone geometry and clip endpoint times. A single-frame clip keeps
    its sole pose. Unknown channels, malformed row counts, and non-finite data
    raise ``ValueError``.
    """
    if target_fps is not None and (not np.isfinite(target_fps) or target_fps <= 0.):
        raise ValueError("target_fps must be a finite positive number")
    source = Path(path)
    sections = re.split(r"\bMOTION\b", source.read_text(encoding="utf-8-sig"), maxsplit=1)
    if len(sections) != 2:
        raise ValueError(f"BVH has no MOTION section: {source}")
    names, parents, offsets, layouts = _parse_hierarchy(sections[0])
    header = re.match(
        r"\s*Frames\s*:\s*(\d+)\s+Frame\s+Time\s*:\s*([^\s]+)[ \t\r]*(?:\n|$)",
        sections[1],
    )
    if header is None:
        raise ValueError(f"Invalid BVH motion header: {source}")
    count, interval = int(header[1]), float(header[2])
    if count < 1 or not np.isfinite(interval) or interval <= 0.:
        raise ValueError("BVH frame count and frame interval must be positive")
    channel_count = sum(map(len, layouts))
    if channel_count == 0:
        raise ValueError("BVH has no motion channels")
    values = np.loadtxt(StringIO(sections[1][header.end():]), dtype=np.float64, ndmin=2)
    if values.shape != (count, channel_count):
        raise ValueError(
            f"BVH declares {count} rows of {channel_count} channels, found {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("BVH motion contains NaN or infinity")
    local_positions = np.broadcast_to(offsets, (count, len(names), 3)).copy()
    local_rotations = np.broadcast_to(np.eye(3), (count, len(names), 3, 3)).copy()
    cursor = 0
    for joint, channels in enumerate(layouts):
        rotation_axes, rotation_columns = [], []
        for channel in channels:
            if channel.endswith("position"):
                local_positions[:, joint, "XYZ".index(channel[0])] = values[:, cursor]
            else:
                rotation_axes.append(channel[0])
                rotation_columns.append(cursor)
            cursor += 1
        if rotation_columns:
            angles = values[:, rotation_columns]
            if len(rotation_columns) == 1:
                angles = angles[:, 0]
            local_rotations[:, joint] = Rotation.from_euler(
                "".join(rotation_axes), angles, degrees=True
            ).as_matrix()
    source_fps = 1. / interval
    times = np.arange(count, dtype=np.float64) * interval
    fps = source_fps
    if target_fps is not None:
        fps = float(target_fps)
        if count > 1:
            sample_count = max(2, int(round(times[-1] * fps)) + 1)
            new_times = np.linspace(0., times[-1], sample_count)
            new_positions = np.empty((sample_count, len(names), 3))
            new_rotations = np.empty((sample_count, len(names), 3, 3))
            for joint in range(len(names)):
                for axis in range(3):
                    new_positions[:, joint, axis] = np.interp(
                        new_times, times, local_positions[:, joint, axis]
                    )
                new_rotations[:, joint] = Slerp(
                    times, Rotation.from_matrix(local_rotations[:, joint])
                )(new_times).as_matrix()
            local_positions, local_rotations = new_positions, new_rotations
            times = new_times
            fps = (sample_count - 1) / times[-1]
    positions, rotations = _global_transforms(local_positions, local_rotations, parents)
    rest_positions, rest_rotations = _global_transforms(
        offsets[None], np.broadcast_to(np.eye(3), (1, len(names), 3, 3)), parents
    )
    return BonesMotion(
        joint_names=names,
        parents=parents,
        positions=(positions @ Y_UP_TO_Z_UP.T) * .01,
        rotations_wxyz=_world_quaternions(rotations),
        fps=float(fps),
        times=times,
        source_fps=source_fps,
        source_frames=count,
        rest_positions=(rest_positions[0] @ Y_UP_TO_Z_UP.T) * .01,
        rest_rotations_wxyz=_world_quaternions(rest_rotations)[0],
    )
