#!/usr/bin/env python3
"""Retarget BONES-SEED SOMA BVH clips to Q1 using GMR/Mink on CPU.

Per-frame quality flags require finite data, joint-limit error <=1e-5 rad,
adjacent-frame joint speeds <=1.05 times URDF limits, foot/body penetration
<5 mm, floor correction <=3 cm, and landmark position RMSE <8 cm. These checks
do not establish
dynamic feasibility. Source support labels are height/speed estimates.

Outputs preserve source-relative paths. Completed exports resume only when
source, configuration, implementation, assets, and output hashes still match.
The parent process alone appends catalog.jsonl and updates status.json.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
_WORKER = {}
QUALITY_THRESHOLDS = {
    "joint_limit_tolerance_rad": 1e-5,
    "joint_speed_limit_multiplier": 1.05,
    "foot_penetration_limit_m": .005,
    "body_penetration_limit_m": .005,
    "floor_correction_limit_m": .03,
    "landmark_rmse_limit_m": .08,
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def initialize_worker(config):
    import mujoco as mj
    from general_motion_retargeting.utils.bones import load_bones_bvh

    assets = Path(config["assets_dir"])
    metadata = json.loads((assets / "q1_contact_geometry.json").read_text())
    metadata["model"] = str(assets / "q1_contact_v2.xml")
    model = mj.MjModel.from_xml_path(metadata["model"])
    _WORKER.update(config=config, metadata=metadata, model=model,
                   neutral=load_bones_bvh(assets / "soma_base_skel_minimal.bvh"))


def source_support(motion, np):
    """Estimate foot support from source marker heights and complete 3D speed."""
    indices = {name: i for i, name in enumerate(motion.joint_names)}
    names = [side + suffix for side in ("Left", "Right")
             for suffix in ("Foot", "ToeBase", "ToeEnd")]
    points = motion.positions[:, [indices[name] for name in names]]
    floor = np.quantile(points[:, :, 2], .02, axis=0)
    floor = np.minimum(floor, floor[[3, 4, 5, 0, 1, 2]] + .05)
    velocity = np.zeros_like(points)
    if len(points) > 1:
        velocity = np.gradient(points, motion.times, axis=0)
    support = ((points[:, :, 2] - floor <= .035)
               & (np.linalg.norm(velocity, axis=-1) <= .25))
    return support.reshape(len(points), 2, 3).any(axis=2)


def retarget_clip(relative):
    import mujoco as mj
    import numpy as np
    from general_motion_retargeting.q1_bones import BonesQ1Retargeter
    from general_motion_retargeting.utils.bones import load_bones_bvh

    started = time.monotonic()
    config, metadata, model = (_WORKER[key] for key in ("config", "metadata", "model"))
    source = Path(config["input_dir"]) / relative
    output_relative = str(Path(relative).with_suffix(".npz"))
    destination = Path(config["output_dir"]) / output_relative
    sidecar = destination.with_suffix(".json")
    summary = {"source_relative": relative, "output_relative": output_relative}
    fingerprint = None
    try:
        source_hash = sha256_file(source)
        fingerprint = hashlib.sha256(json.dumps(
            {"source_sha256": source_hash, "source_relative": relative,
             "configuration_sha256": config["configuration_sha256"]}, sort_keys=True
        ).encode()).hexdigest()
        if sidecar.is_file() and destination.is_file():
            try:
                old = json.loads(sidecar.read_text())
            except (OSError, ValueError):
                old = {}
            if (old.get("status") == "completed" and old.get("fingerprint") == fingerprint
                    and old.get("output_sha256") == sha256_file(destination)):
                return dict(summary, status="completed", resumed=True,
                            frames=old["frames"], quality_ok_fraction=old["quality_ok_fraction"],
                            elapsed_seconds=time.monotonic() - started)
        motion = load_bones_bvh(source, target_fps=config["fps"])
        resampled_frames = len(motion.times)
        if config["max_frames"] is not None:
            count = config["max_frames"]
            motion = replace(motion, positions=motion.positions[:count],
                             rotations_wxyz=motion.rotations_wxyz[:count], times=motion.times[:count])
        retargeter = BonesQ1Retargeter(metadata, motion, _WORKER["neutral"],
                                     iterations=config["iterations"], model=model)
        hinges = np.flatnonzero(model.jnt_type == mj.mjtJoint.mjJNT_HINGE)
        joint_names = [model.joint(int(joint)).name for joint in hinges]
        qids = model.jnt_qposadr[hinges]
        body_ids = np.arange(1, model.nbody)
        body_names = [model.body(int(body)).name for body in body_ids]
        if model.nq != 29 or len(hinges) != 22 or not np.array_equal(qids, np.arange(7, 29)):
            raise ValueError("Expected floating-root Q1 with 22 ordered hinges and nq=29")
        count = len(motion.times)
        qpos = np.empty((count, model.nq))
        body_pos = np.empty((count, len(body_ids), 3))
        body_quat = np.empty((count, len(body_ids), 4))
        foot_points = np.empty((count, 2, 4, 3))
        rmse, penetration, body_penetration, floor_correction = (np.empty(count) for _ in range(4))
        data = mj.MjData(model)
        site_ids = np.array([[model.site(f"{side}_contact_{i}").id for i in range(4)]
                             for side in ("left", "right")])
        for frame in range(count):
            qpos[frame], metrics = retargeter.retarget(
                motion.positions[frame], motion.rotations_wxyz[frame])
            if not np.isfinite(qpos[frame]).all():
                raise ValueError(f"IK produced non-finite qpos at frame {frame}")
            data.qpos[:] = qpos[frame]
            mj.mj_forward(model, data)
            body_pos[frame], body_quat[frame] = data.xpos[body_ids], data.xquat[body_ids]
            foot_points[frame] = data.site_xpos[site_ids]
            rmse[frame] = metrics["position_rmse_m"]
            penetration[frame] = metrics["foot_penetration_m"]
            body_penetration[frame] = metrics["body_penetration_m"]
            floor_correction[frame] = metrics["floor_correction_m"]
        # Keep quaternion signs continuous for direct consumers/interpolators.
        for values in (qpos[:, 3:7], body_quat):
            if count > 1:
                signs = np.where(np.sum(values[1:] * values[:-1], axis=-1) < 0., -1., 1.)
                values[1:] *= np.cumprod(signs, axis=0)[..., None]
        joint_pos = qpos[:, qids]
        joint_vel = np.zeros_like(joint_pos)
        root_vel = np.zeros((count, 6))
        adjacent_speed = np.zeros_like(joint_pos)
        foot_speed = np.zeros((count, 2, 4))
        if count > 1:
            joint_vel = np.gradient(joint_pos, motion.times, axis=0)
            interval_speed = np.abs(np.diff(joint_pos, axis=0) / np.diff(motion.times)[:, None])
            adjacent_speed[:-1] = interval_speed
            adjacent_speed[1:] = np.maximum(adjacent_speed[1:], interval_speed)
            for frame, interval in enumerate(np.diff(motion.times)):
                velocity = np.empty(model.nv)
                mj.mj_differentiatePos(model, velocity, interval, qpos[frame], qpos[frame + 1])
                root_vel[frame] = velocity[:6]
            root_vel[-1] = root_vel[-2]
            foot_speed = np.linalg.norm(np.gradient(foot_points[..., :2], motion.times, axis=0), axis=-1)
        ranges = model.jnt_range[hinges]
        violation = np.maximum(np.maximum(ranges[:, 0] - joint_pos, joint_pos - ranges[:, 1]), 0.)
        vmax = np.array([metadata["urdf_joint_limits"][name]["velocity"] for name in joint_names])
        speed_ratio = adjacent_speed / vmax
        finite = (np.isfinite(qpos).all(axis=1) & np.isfinite(joint_vel).all(axis=1)
                  & np.isfinite(body_pos).all(axis=(1, 2)) & np.isfinite(body_quat).all(axis=(1, 2))
                  & np.isfinite(rmse) & np.isfinite(penetration) & np.isfinite(body_penetration)
                  & np.isfinite(floor_correction))
        masks = {
            "quality_finite": finite,
            "quality_joint_limits": violation.max(axis=1) <= QUALITY_THRESHOLDS["joint_limit_tolerance_rad"],
            "quality_joint_velocity": speed_ratio.max(axis=1) <= QUALITY_THRESHOLDS["joint_speed_limit_multiplier"],
            "quality_foot_clearance": penetration < QUALITY_THRESHOLDS["foot_penetration_limit_m"],
            "quality_body_clearance": body_penetration < QUALITY_THRESHOLDS["body_penetration_limit_m"],
            "quality_floor_correction": floor_correction <= QUALITY_THRESHOLDS["floor_correction_limit_m"],
            "quality_tracking": rmse < QUALITY_THRESHOLDS["landmark_rmse_limit_m"],
        }
        quality_ok = np.logical_and.reduce(list(masks.values()))
        support = source_support(motion, np)
        supported_speed = foot_speed.min(axis=2)[support]
        source_positions = motion.positions.copy()
        source_positions[:, :, :2] -= retargeter.origin_xy
        source_hip = motion.joint_names.index("Hips")
        source_travel = float(np.linalg.norm(np.diff(motion.positions[:, source_hip, :2], axis=0), axis=1).sum())
        target_travel = float(np.linalg.norm(np.diff(qpos[:, :2], axis=0), axis=1).sum())
        arrays = {
            "root_pos": qpos[:, :3].astype(np.float32),
            "root_quat_wxyz": qpos[:, 3:7].astype(np.float32),
            "joint_pos": joint_pos.astype(np.float32), "joint_vel": joint_vel.astype(np.float32),
            "root_vel": root_vel.astype(np.float32),
            "body_pos": body_pos.astype(np.float32), "body_quat_wxyz": body_quat.astype(np.float32),
            "body_quat": body_quat.astype(np.float32),
            "timestamps": motion.times, "fps": np.asarray(motion.fps),
            "joint_names": np.asarray(joint_names), "body_names": np.asarray(body_names),
            "source_positions": source_positions.astype(np.float32),
            "source_joint_names": np.asarray(motion.joint_names), "source_parents": motion.parents,
            "source_support_estimate": support, "quality_ok": quality_ok,
            "position_rmse_m": rmse.astype(np.float32), "foot_penetration_m": penetration.astype(np.float32),
            "body_penetration_m": body_penetration.astype(np.float32),
            "floor_correction_m": floor_correction.astype(np.float32),
            "source_scale": np.asarray(retargeter.scale), **masks,
        }
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
        try:
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **arrays)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        report = dict(summary, status="completed", fingerprint=fingerprint,
                      configuration_sha256=config["configuration_sha256"], source_sha256=source_hash,
                      output_sha256=sha256_file(destination), frames=count, source_frames=motion.source_frames,
                      source_fps=motion.source_fps, fps=motion.fps, duration_seconds=motion.duration,
                      resampled_frames=resampled_frames, truncated=count < resampled_frames,
                      quaternion_order="wxyz", coordinate_system="Z-up meters; source heading preserved",
                      root_velocity_convention="MuJoCo free-joint tangent velocity; xyz linear then xyz angular",
                      quality_thresholds=QUALITY_THRESHOLDS, quality_ok_fraction=float(quality_ok.mean()),
                      all_frames_quality_ok=bool(quality_ok.all()),
                      quality_failure_frames={name: int((~mask).sum()) for name, mask in masks.items()},
                      max_joint_limit_violation_rad=float(violation.max()),
                      max_joint_velocity_rad_s=float(adjacent_speed.max()),
                      max_joint_velocity_limit_ratio=float(speed_ratio.max()),
                      max_joint_velocity_excess_rad_s=float(np.maximum(adjacent_speed - vmax, 0.).max()),
                      position_rmse_mean_m=float(rmse.mean()), position_rmse_max_m=float(rmse.max()),
                      foot_penetration_max_m=float(penetration.max()),
                      body_penetration_max_m=float(body_penetration.max()),
                      floor_correction_max_m=float(floor_correction.max()),
                      estimated_support_foot_slip_mean_m_s=float(supported_speed.mean()) if supported_speed.size else None,
                      support_estimation="Source ankle/toe heights within 35mm of 2% floor and 3D speed<=0.25m/s; estimated support",
                      source_root_travel_m=source_travel, source_scale=float(retargeter.scale),
                      expected_target_root_travel_m=source_travel * retargeter.scale,
                      target_root_travel_m=target_travel,
                      target_expected_root_travel_ratio=target_travel / (source_travel * retargeter.scale)
                      if source_travel > 1e-8 else None,
                      elapsed_seconds=time.monotonic() - started)
        atomic_json(sidecar, report)
        return dict(summary, status="completed", resumed=False, frames=count,
                    quality_ok_fraction=report["quality_ok_fraction"], elapsed_seconds=report["elapsed_seconds"])
    except Exception as error:
        report = dict(summary, status="failed", fingerprint=fingerprint,
                      configuration_sha256=config["configuration_sha256"],
                      error_type=type(error).__name__, error=str(error),
                      traceback=traceback.format_exc(), elapsed_seconds=time.monotonic() - started)
        atomic_json(sidecar, report)
        return dict(summary, status="failed", error=str(error), elapsed_seconds=report["elapsed_seconds"])


def configuration_hash(args):
    assets = Path(args.assets_dir)
    paths = [Path(__file__), REPO_ROOT / "general_motion_retargeting/q1_bones.py",
             REPO_ROOT / "general_motion_retargeting/q1_contact.py",
             REPO_ROOT / "general_motion_retargeting/utils/bones.py"]
    paths.extend(sorted(path for path in assets.rglob("*") if path.is_file()))
    packages = {}
    for package in ("mujoco", "mink", "numpy", "scipy", "qpsolvers"):
        packages[package] = importlib.metadata.version(package)
    manifest = {"fps": args.fps, "iterations": args.iterations, "max_frames": args.max_frames,
                "quality_thresholds": QUALITY_THRESHOLDS, "packages": packages,
                "files": {str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT)
                          else str(path): sha256_file(path) for path in paths}}
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return digest, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--assets-dir", type=Path, default=REPO_ROOT / "assets/q1")
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--fps", type=float, default=50.)
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-frames", type=int, help="Truncate clips for pilot profiling")
    parser.add_argument("--file-list", type=Path, help="Internal newline-delimited BVH paths, relative to input-dir")
    parser.add_argument("--expected-clips", type=int, help="Expected complete source count, recorded for progress")
    args = parser.parse_args()
    if args.workers < 1 or args.iterations < 1 or not 0 < args.fps <= 1000:
        parser.error("workers/iterations must be positive and fps must be in (0,1000]")
    if any(value is not None and value < 1 for value in (args.limit, args.max_frames, args.expected_clips)):
        parser.error("limit/max-frames/expected-clips must be positive")
    args.input_dir, args.output_dir, args.assets_dir = (
        path.expanduser().resolve() for path in (args.input_dir, args.output_dir, args.assets_dir))
    if not args.input_dir.is_dir():
        parser.error(f"Source directory does not exist: {args.input_dir}")
    if args.file_list:
        files = []
        for line in args.file_list.read_text().splitlines():
            if line.strip():
                path = Path(line.strip())
                files.append((args.input_dir / path).resolve().relative_to(args.input_dir))
        files = sorted(set(files))
    else:
        files = sorted(path.relative_to(args.input_dir) for path in args.input_dir.rglob("*")
                       if path.is_file() and path.suffix.lower() == ".bvh")
    discovered = len(files)
    if args.limit:
        files = files[:args.limit]
    if not files:
        parser.error("No BVH clips discovered")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    digest, manifest = configuration_hash(args)
    atomic_json(args.output_dir / "configuration.json", dict(sha256=digest, **manifest))
    config = {"input_dir": str(args.input_dir), "output_dir": str(args.output_dir),
              "assets_dir": str(args.assets_dir), "fps": args.fps, "iterations": args.iterations,
              "max_frames": args.max_frames, "configuration_sha256": digest}
    started, started_at = time.monotonic(), datetime.now(timezone.utc).isoformat()
    stats = {"completed": 0, "failed": 0, "resumed": 0, "new_frames": 0, "quality_ok_fraction_sum": 0.}

    def write_status(state, last=None):
        elapsed = time.monotonic() - started
        done = stats["completed"] + stats["failed"]
        work_done = done - stats["resumed"]
        rate = work_done / elapsed if elapsed > 0 else 0.
        status = dict(stats, status=state, started_at=started_at,
                      updated_at=datetime.now(timezone.utc).isoformat(), discovered_source_clips=discovered,
                      selected_clips=len(files), expected_clips=args.expected_clips,
                      processed=done, pending=len(files) - done, elapsed_seconds=elapsed,
                      new_clips_per_hour=rate * 3600., new_frames_per_second=stats["new_frames"] / max(elapsed, 1e-9),
                      eta_seconds=(len(files) - done) / rate if rate else None,
                      last_clip=last, configuration_sha256=digest)
        atomic_json(args.output_dir / "status.json", status)

    write_status("running")
    print(f"Discovered {discovered} BVHs; selected {len(files)}; workers={args.workers}; target_fps={args.fps}", flush=True)
    iterator = iter(str(path) for path in files)
    with (args.output_dir / "catalog.jsonl").open("a", buffering=1) as catalog:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize_worker, initargs=(config,)) as pool:
            pending = {}
            for relative in iterator:
                pending[pool.submit(retarget_clip, relative)] = relative
                if len(pending) >= 2 * args.workers:
                    break
            while pending:
                finished, _ = wait(pending, timeout=5., return_when=FIRST_COMPLETED)
                last = None
                for future in finished:
                    relative = pending.pop(future)
                    try:
                        result = future.result()
                    except Exception as error:
                        result = {"source_relative": relative, "status": "failed", "error": str(error)}
                        atomic_json(args.output_dir / Path(relative).with_suffix(".json"), result)
                    catalog.write(json.dumps(result, allow_nan=False) + "\n")
                    stats[result["status"]] += 1
                    if result["status"] == "completed":
                        stats["quality_ok_fraction_sum"] += result["quality_ok_fraction"]
                        if result["resumed"]:
                            stats["resumed"] += 1
                        else:
                            stats["new_frames"] += result["frames"]
                    last = relative
                    next_relative = next(iterator, None)
                    if next_relative is not None:
                        pending[pool.submit(retarget_clip, next_relative)] = next_relative
                write_status("running", last)
                if finished:
                    print(f"{stats['completed'] + stats['failed']}/{len(files)} completed={stats['completed']} "
                          f"failed={stats['failed']} resumed={stats['resumed']} last={last}", flush=True)
    write_status("completed" if not stats["failed"] else "completed_with_failures")
    return 0 if not stats["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
