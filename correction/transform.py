"""Fit a per-arm TATE transformation and export native-time robot TCP labels."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

from correction.phase_grid import packed
from correction.unpaired_scene_bridge import SceneBridge
from evaluation.loaders import load_eef_json, load_real_fk_json


def cohort(manifest, rows, loader, side, events):
    samples = []
    scenes = []
    frames = set()
    for row in rows:
        tr = loader(manifest.parent / row["path"])
        samples.append(packed(tr, side, events))
        scenes.append(row["scene"])
        frames.add(tr.sides[side].frame_name)
    scene = np.asarray(scenes, dtype=float)
    if len(frames) != 1 or scene.shape != (len(rows), 2) or not np.isfinite(scene).all():
        raise ValueError("Expected one coordinate frame and a finite 2-D scene per episode")
    arrays = tuple(np.stack([s[key] for s in samples]) for key in ("p", "r"))
    return (*arrays, scene), frames.pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("manifest", type=Path)
    fit.add_argument("model", type=Path)
    apply = commands.add_parser("apply")
    apply.add_argument("model", type=Path)
    apply.add_argument("eef", type=Path)
    apply.add_argument("output", type=Path)
    apply.add_argument("--scene", type=float, nargs=2, required=True)
    args = parser.parse_args()
    if args.command == "fit":
        spec = json.loads(args.manifest.read_text())
        side, events = spec["side"], spec["events"]
        source, src_frame = cohort(args.manifest, spec["ego"], load_eef_json, side, events)
        target, dst_frame = cohort(args.manifest, spec["robot"], load_real_fk_json, side, events)
        if src_frame != spec.get("source_frame", src_frame) or dst_frame != spec.get("target_frame", dst_frame):
            raise ValueError("Episode frame does not match its robot adapter")
        model = SceneBridge().fit(*source, *target)
        with args.model.open("x") as file:
            json.dump(dict(side=side, events=events, source_frame=src_frame,
                           target_frame=dst_frame, source_robot=spec.get("source_robot"),
                           target_robot=spec.get("target_robot"), transform=model.artifact()), file, allow_nan=False)
        return
    spec = json.loads(args.model.read_text())
    side = spec["side"]
    tr = load_eef_json(args.eef)
    if tr.sides[side].frame_name != spec["source_frame"] or not np.isfinite(args.scene).all():
        raise ValueError("Check source frame and scene coordinates")
    sample = packed(tr, side, spec["events"])
    model = SceneBridge.from_artifact(spec["transform"])
    p, r = model.predict(sample["p"][None], sample["r"][None], np.asarray([args.scene]))
    pos = CubicSpline(sample["grid"], p[0], bc_type="natural")(sample["phase"])
    quat = RotationSpline(sample["gridt"], Rotation.from_matrix(r[0]))(tr.timestamps_s).as_quat()
    arm = tr.sides[side]
    with args.output.open("xb") as file:
        np.savez_compressed(file, timestamps_s=tr.timestamps_s, position_m=pos,
                            quaternion_xyzw=quat, valid=arm.valid, gripper=arm.gripper_binary,
                            frame=spec["target_frame"], side=side)


if __name__ == "__main__":
    main()
