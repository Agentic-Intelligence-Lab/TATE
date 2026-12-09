"""Build a head-camera Pi0.5 dataset from transformed labels and real FK episodes."""
import argparse
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from evaluation.loaders import load_real_fk_json
from training.build_arx_cotrain_datasets import (
    CANONICAL_ARM, DatasetWriter, TaskSpec, VIDEO_KEYS, contiguous_runs,
    continuous_quaternions, eef_mask,
)


def labels(base, row, sides, frames=None):
    arms = {}
    if row["domain"] == "real":
        trajectory = load_real_fk_json(base / row["fk"])
        for side in sides:
            arm = trajectory.sides[side]
            arms[side] = (trajectory.timestamps_s, arm.pose_xyzw, arm.gripper_binary, arm.valid, arm.frame_name)
    elif row["domain"] == "ego":
        for side in sides:
            with np.load(base / row[side]) as data:
                if str(data["side"]) != side:
                    raise ValueError(f"Unexpected arm label for {side}")
                pose = np.column_stack((data["position_m"], data["quaternion_xyzw"]))
                arms[side] = (data["timestamps_s"], pose, data["gripper"], data["valid"], str(data["frame"]))
    else:
        raise ValueError("domain must be ego or real")
    times = arms[sides[0]][0]
    valid = np.ones(len(times), dtype=bool)
    state = np.tile(CANONICAL_ARM, (len(times), 2))
    for side, (t, pose, grip, mask, frame) in arms.items():
        if frame != (frames[side] if frames else f"{side}_flange_zero") or not np.array_equal(t, times):
            raise ValueError("Arm reference frame or timestamps disagree")
        start = 0 if side == "left" else 8
        valid &= mask
        state[:, start:start + 8] = np.column_stack((pose, grip))
        state[mask, start+3:start+7] = continuous_quaternions(pose[mask, 3:7])
    return times, state, valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ego-count", type=int, help="First N ego input episodes in manifest order (default: all)")
    parser.add_argument("--robot-count", type=int, help="First N real input episodes in manifest order (default: all)")
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text())
    sides = tuple(spec["sides"])
    if sides not in (("right",), ("left",), ("left", "right")):
        raise ValueError("Expected active sides in left/right order")
    base = args.manifest.parent
    info = json.loads((base / spec["robot_info"]).read_text())
    ids = {d: [r["id"] for r in spec["episodes"] if r["domain"] == d] for d in ("ego", "real")}
    if any(len(set(v)) != len(v) for v in ids.values()):
        raise ValueError("Episode IDs must be unique within each domain")
    for domain, count in (("ego", args.ego_count), ("real", args.robot_count)):
        if count is not None:
            if not 0 <= count <= len(ids[domain]):
                parser.error(f"{domain} count must be between 0 and {len(ids[domain])}")
            ids[domain] = ids[domain][:count]
    spec["episodes"] = [r for r in spec["episodes"] if r["id"] in ids[r["domain"]]]
    if not spec["episodes"]:
        parser.error("Select at least one training episode")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp) / "dataset"
        task = TaskSpec("custom", "", "", spec["prompt"], sides)
        for key in VIDEO_KEYS:
            info["features"][key] = info["features"][VIDEO_KEYS[0]]
        writer = DatasetWriter(root, info, task, "train", "mixed", "head_only", ids["ego"],
                               ids["real"], eef_mask(sides), "manifest", False)
        for row in spec["episodes"]:
            t, state, valid = labels(base, row, sides, spec.get("frames"))
            video = base / row["video"]
            cap = cv2.VideoCapture(str(video))
            try:
                fps = info["fps"]
                height, width, _ = info["features"][VIDEO_KEYS[0]]["shape"]
                resolution = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                if (resolution != (width, height) or not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(t)
                        or abs(cap.get(cv2.CAP_PROP_FPS) - fps) > .05
                        or not np.allclose(t - t[0], np.arange(len(t))/fps, atol=.5/fps, rtol=0)):
                    raise ValueError(f"{video}: expected frame-synchronous {fps} Hz video and labels")
            finally:
                cap.release()
            runs = [run for run in contiguous_runs(np.flatnonzero(valid)) if len(run) >= 2]
            if not runs:
                raise ValueError(f"{video}: no consecutive valid frames")
            for run in runs:
                idx = run[:-1]
                writer.add(source=row["domain"], source_root=base, source_episode=row["id"],
                           selected=idx, source_length=len(t), state=state[idx], action=state[idx+1],
                           source_frame_index=idx, image_mask=np.tile([True, False, False], (len(idx), 1)),
                           video_paths=dict.fromkeys(VIDEO_KEYS, video))
        writer.finish()
        if "robot_type" in spec:
            info_path = root / "meta/info.json"
            metadata = json.loads(info_path.read_text())
            metadata["robot_type"] = spec["robot_type"]
            metadata["tate_eef"] = metadata.pop("arx_eef")
            metadata["tate_eef"].update(coordinate_frame=spec["frames"], gripper="binary: 0=open, 1=closed")
            info_path.write_text(json.dumps(metadata, indent=2))
        path = root / "cotrain_provenance.json"
        provenance = json.loads(path.read_text())
        for key in ("correction", "ego_variant", "real_dataset", "gripper_binary_threshold_raw", "gripper_binary_comparison", "ego_gripper_binary_threshold_raw"):
            provenance.pop(key, None)
        provenance["input_manifest"] = spec
        path.write_text(json.dumps(provenance, indent=2))
        root.rename(args.output)


if __name__ == "__main__":
    main()
