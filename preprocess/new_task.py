"""Prepare a new ARX task from one task YAML and per-episode recordings."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from preprocess.task_scene import measure

ROOT = Path(__file__).resolve().parents[1]


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run(python, module, *args):
    subprocess.run([str(python), "-m", module, *map(str, args)], cwd=ROOT, check=True)


def prepare(config, output, preview_only):
    spec = yaml.safe_load(config.read_text())
    base = config.resolve().parent
    sides = spec["sides"]
    if sides not in (["left"], ["right"], ["left", "right"]):
        raise ValueError("sides must list left, right, or both in left/right order")
    groups = {}
    for domain in ("ego", "robot"):
        group = spec[domain]
        ids = group["ids"]
        if not ids or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"{domain}.ids must be unique nonnegative episode numbers")
        groups[domain] = [
            {"id": i, **{k: (base / group[k].format(id=i)).resolve()
                         for k in (("video",) if domain == "ego" else ("video", "parquet"))}}
            for i in ids
        ]
    holdout = set(spec["robot"].get("holdout_ids", []))
    if not holdout.issubset(spec["robot"]["ids"]):
        raise ValueError("Every holdout ID must be in robot.ids")
    if not preview_only and min(len(groups["ego"]), len(groups["robot"])-len(holdout)) < 6:
        raise ValueError("Need at least six distinct fitting episodes per domain")
    output.mkdir(parents=True, exist_ok=False)
    for domain, rows in groups.items():
        for row in rows:
            row["scene"] = {}
            for side in sides:
                preview = output / "scenes" / domain / f"{row['id']}-{side}.jpg"
                rule = spec["scene"][side]
                row["scene"][side] = measure(row["video"], rule.get(domain, rule), preview)
    write(output / "scenes.json", {k: {r["id"]: r["scene"] for r in v} for k, v in groups.items()})
    if preview_only:
        return

    rig = (base / spec["rig"]).resolve(strict=True)
    master = yaml.safe_load((ROOT / "cfg/preprocess/base/Preprocess.yaml").read_text())
    master["CameraCalibration_path"] = str(rig)
    master_path = output / "preprocess.yaml"
    master_path.write_text(yaml.safe_dump(master))
    info = (base / spec["robot"]["info"]).resolve(strict=True)
    fps = json.loads(info.read_text())["fps"]
    wilor_python = os.environ.get("TATE_WILOR_PYTHON", ROOT / ".venv-wilor/bin/python")
    train = []
    for row in groups["ego"]:
        i = row["id"]
        session = output / "ego" / str(i)
        if "eef" in spec["ego"]:
            row["path"] = str((base / spec["ego"]["eef"].format(id=i)).resolve(strict=True))
        else:
            row["path"] = str(session / "eef.json")
            run(wilor_python, "preprocess.reconstruct_wilor", "--video", row["video"],
                "--session", session, "--cfg", master_path, "--wilor-pretrained-dir", base / spec["wilor_models"])
            run(sys.executable, "preprocess.export_eef", "--hands", session / "preprocess/wilor_hands.json",
                "--out", row["path"], "--camera-calibration", rig, "--hand2gripper-mode", "finger_center",
                "--grasp-mode", "finger_center", "--arm-mode", "bimanual" if len(sides)==2 else "single_arm",
                "--active-sides", *sides)
        train.append(dict(domain="ego", id=i, video=str(row["video"])))
    for row in groups["robot"]:
        i = row["id"]
        folder = output / "robot" / str(i)
        run(sys.executable, "real_data.arx_lerobot_adapter", "--input", row["parquet"],
            "--out", folder, "--calibration", rig, "--fps", fps)
        records = json.loads((folder / "manifest.json").read_text())["episodes"]
        if len(records) != 1 or records[0]["episode_index"] != i:
            raise ValueError(f"Expected only episode {i} in {row['parquet']}")
        row["path"] = records[0]["output"]
        if i not in holdout:
            train.append(dict(domain="real", id=i, video=str(row["video"]), fk=row["path"]))
    def entries(rows):
        return [dict(path=row["path"], scene=row["scene"]) for row in rows]

    fitting = [r for r in groups["robot"] if r["id"] not in holdout]
    held = [r for r in groups["robot"] if r["id"] in holdout]
    for side in sides:
        fit = {"side": side, "events": spec["events"]}
        for key, rows in (("ego", groups["ego"]), ("robot", fitting)):
            fit[key] = [dict(path=r["path"], scene=r["scene"][side]) for r in rows]
        manifest, model = output / f"fit-{side}.json", output / f"model-{side}.json"
        write(manifest, fit)
        run(sys.executable, "correction.transform", "fit", manifest, model)
        for row, record in zip(groups["ego"], train):
            labels = output / "ego" / str(row["id"]) / f"{side}.npz"
            labels.parent.mkdir(parents=True, exist_ok=True)
            run(sys.executable, "correction.transform", "apply", model, row["path"], labels,
                "--scene", *row["scene"][side])
            record[side] = str(labels)
    ego_ids = spec["ego"]["ids"]
    held_ids = [r["id"] for r in held]
    pairs = [[ego_ids.index(e), held_ids.index(h)] for e, h in spec.get("pairs", [])]
    write(output / "evaluation.json", dict(sides=sides, events=spec["events"], ego=entries(groups["ego"]),
          robot=entries(fitting), holdout=entries(held), pairs=pairs, alignment=spec.get("alignment", {})))
    manifest = output / "train.json"
    write(manifest, dict(prompt=spec["prompt"], sides=sides, robot_info=str(info), episodes=train))
    run(sys.executable, "training.package_trajectories", manifest, output / "local" / "task")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preview", "prepare"])
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path, help="New run directory")
    args = parser.parse_args()
    prepare(args.config, args.output.resolve(), args.command == "preview")
