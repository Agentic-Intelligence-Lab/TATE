"""Prepare a new TATE task from one task YAML and per-episode recordings."""
import argparse
import json
import os
import re
from string import Formatter
from pathlib import Path
import subprocess
import sys

import yaml

from preprocess.task_scene import measure
from real_data.robot_profile import RobotProfile, target_reader

ROOT = Path(__file__).resolve().parents[1]


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run(python, module, *args):
    subprocess.run([str(python), "-m", module, *map(str, args)], cwd=ROOT, check=True)


def episode_ids(base, group):
    if group.get("ids", "auto") != "auto":
        return group["ids"]
    parts = list(Formatter().parse(group["video"]))
    if [key for _, key, _, _ in parts if key is not None] != ["id"]:
        raise ValueError("Auto-discovery expects one {id} field in the video path")
    pattern = "".join(literal + ("*" if key else "") for literal, key, _, _ in parts)
    regex = "".join(re.escape(literal) + (r"(\d+)" if key else "") for literal, key, _, _ in parts)
    import glob
    ids = []
    for match in glob.glob(str(base / pattern)):
        name = os.path.relpath(match, base) if not Path(pattern).is_absolute() else match
        number = re.fullmatch(regex, name)
        if number:
            ids.append(int(number.group(1)))
    return sorted(ids)


def extract_scenes(spec, base, sides, groups, output, wilor_python):
    scene = spec["scene"]
    method = scene.get("method", "hsv")
    if method not in ("hsv", "text", "boxes"):
        raise ValueError(f"Unknown scene method: {method}")
    text_mode = method in ("text", "boxes")
    overrides = json.loads((base / scene["boxes"]).read_text()) if text_mode and scene.get("boxes") else {}
    jobs, destinations = [], []
    for domain, rows in groups.items():
        for row in rows:
            row["scene"] = {}
            for side in sides:
                preview = output / "scenes" / domain / f"{row['id']}-{side}.jpg"
                rule = spec["scene"][side]
                if text_mode:
                    jobs.append(dict(video=str(row["video"]), preview=str(preview), **rule,
                                     boxes=overrides.get(domain, {}).get(str(row["id"]), {}).get(side, {})))
                    destinations.append((row, side))
                else:
                    row["scene"][side] = measure(row["video"], rule.get(domain, rule), preview)
    if jobs:
        request = output / "detection-input.json"
        result = output / "detections.json"
        write(request, dict(model=str((base / scene["model"]).resolve()) if method == "text" else None,
                            threshold=scene.get("threshold", .25), jobs=jobs))
        run(wilor_python if method == "text" else sys.executable, "preprocess.text_scene", request, result)
        for (row, side), detection in zip(destinations, json.loads(result.read_text()), strict=True):
            row["scene"][side] = detection["scene"]
    write(output / "scenes.json", {k: {r["id"]: r["scene"] for r in v} for k, v in groups.items()})


def prepare(config, output, preview_only, stage="all"):
    spec = yaml.safe_load(config.read_text())
    base = config.resolve().parent
    sides = spec["sides"]
    if sides not in (["left"], ["right"], ["left", "right"]):
        raise ValueError("sides must list left, right, or both in left/right order")
    groups = {}
    for domain in ("ego", "robot"):
        group = spec[domain]
        ids = episode_ids(base, group)
        if not ids or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"{domain}.ids must be unique nonnegative episode numbers")
        groups[domain] = [
            {"id": i, **{k: (base / group[k].format(id=i)).resolve()
                         for k in (("video",) if domain == "ego" else ("video", "parquet"))}}
            for i in ids
        ]
    holdout = set(spec["robot"].get("holdout_ids", []))
    if not holdout.issubset(r["id"] for r in groups["robot"]):
        raise ValueError("Every holdout ID must be in robot.ids")
    if not preview_only and min(len(groups["ego"]), len(groups["robot"])-len(holdout)) < 6:
        raise ValueError("Need at least six distinct fitting episodes per domain")
    task_input = dict(config=os.path.relpath(config.resolve(), output), spec=spec,
                      ids={key: [row["id"] for row in rows] for key, rows in groups.items()})
    wilor_python = os.environ.get("TATE_WILOR_PYTHON", ROOT / ".venv-wilor/bin/python")
    if preview_only or stage == "all":
        output.mkdir(parents=True, exist_ok=False)
        extract_scenes(spec, base, sides, groups, output, wilor_python)
        write(output / "task-input.json", task_input)
    else:
        if json.loads((output / "task-input.json").read_text()) != task_input:
            raise ValueError("Task configuration or episode selection changed; start a fresh run")
        scenes = json.loads((output / "scenes.json").read_text())
        for domain, rows in groups.items():
            for row in rows:
                row["scene"] = scenes[domain][str(row["id"])]
    if preview_only:
        return

    default_adapter = ROOT / "cfg/robots/arx.yaml"
    if "rig" in spec and ("source_robot" in spec or "target_robot" in spec):
        raise ValueError("Use per-robot calibration when source_robot or target_robot is specified")
    legacy_rig = (base / spec["rig"]).resolve(strict=True) if "rig" in spec else None
    source = RobotProfile(base / spec.get("source_robot", default_adapter), legacy_rig)
    target = RobotProfile(base / spec.get("target_robot", default_adapter), legacy_rig)
    if stage in ("all", "hands", "eef") and "eef" not in spec["ego"]:
        if not source.rig:
            raise ValueError("The source adapter needs a measured camera calibration")
        geometry = yaml.safe_load(source.rig.read_text())
        geometry["pose_semantics"] = "robot_tcp"
        rig = output / "source-calibration.yaml"
        rig.write_text(yaml.safe_dump(geometry))
        master = yaml.safe_load((ROOT / "cfg/preprocess/base/Preprocess.yaml").read_text())
        master["CameraCalibration_path"] = str(rig)
        master_path = output / "preprocess.yaml"
        master_path.write_text(yaml.safe_dump(master))
    robots = dict(source_robot=source.spec["id"], target_robot=target.spec["id"])
    train = []
    for row in groups["ego"]:
        i = row["id"]
        session = output / "ego" / str(i)
        if "eef" in spec["ego"]:
            row["path"] = str((base / spec["ego"]["eef"].format(id=i)).resolve(strict=True))
        else:
            row["path"] = str(session / "eef.json")
            if stage in ("all", "hands"):
                run(wilor_python, "preprocess.reconstruct_wilor", "--video", row["video"],
                    "--session", session, "--cfg", master_path, "--wilor-pretrained-dir", base / spec["wilor_models"])
            if stage in ("all", "eef"):
                run(sys.executable, "preprocess.export_eef", "--hands", session / "preprocess/wilor_hands.json",
                    "--out", row["path"], "--camera-calibration", rig, "--eef-config", source.asset("eef_config"), "--arm-mode", "bimanual" if len(sides)==2 else "single_arm",
                    "--active-sides", *sides)
        train.append(dict(domain="ego", id=i, video=os.path.relpath(row["video"], output)))
    if stage in ("hands", "eef"):
        return
    info = (base / spec["robot"]["info"]).resolve(strict=True)
    if stage in ("all", "robot"):
        metadata = json.loads(info.read_text())
        fk = target_reader(target, metadata, sides)
        fps = metadata["fps"]
    for row in groups["robot"]:
        i = row["id"]
        folder = output / "robot" / str(i)
        path = folder / "tcp.json"
        if stage in ("all", "robot"):
            fk.convert(row["parquet"], i, fps, path)
        row["path"] = str(path)
        if i not in holdout:
            train.append(dict(domain="real", id=i, video=os.path.relpath(row["video"], output), fk=os.path.relpath(path, output)))
    if stage == "robot":
        return

    def entries(rows):
        return [dict(path=os.path.relpath(row["path"], output), scene=row["scene"]) for row in rows]

    fitting = [r for r in groups["robot"] if r["id"] not in holdout]
    held = [r for r in groups["robot"] if r["id"] in holdout]
    for side in sides:
        fit = {**robots, "side": side, "events": spec["events"], "source_frame": source.frame(side), "target_frame": target.frame(side)}
        for key, rows in (("ego", groups["ego"]), ("robot", fitting)):
            fit[key] = [dict(path=os.path.relpath(r["path"], output), scene=r["scene"][side]) for r in rows]
        manifest, model = output / f"fit-{side}.json", output / f"model-{side}.json"
        write(manifest, fit)
        run(sys.executable, "correction.transform", "fit", manifest, model)
        for row, record in zip(groups["ego"], train):
            labels = output / "ego" / str(row["id"]) / f"{side}.npz"
            labels.parent.mkdir(parents=True, exist_ok=True)
            run(sys.executable, "correction.transform", "apply", model, row["path"], labels,
                "--scene", *row["scene"][side])
            record[side] = os.path.relpath(labels, output)
    ego_ids = [r["id"] for r in groups["ego"]]
    held_ids = [r["id"] for r in held]
    pairs = [[ego_ids.index(e), held_ids.index(h)] for e, h in spec.get("pairs", [])]
    write(output / "evaluation.json", dict(sides=sides, events=spec["events"], ego=entries(groups["ego"]),
          robot=entries(fitting), holdout=entries(held), pairs=pairs,
          compare_raw=source.spec["id"] == target.spec["id"] and all(source.frame(s)==target.frame(s) for s in sides), alignment=spec.get("alignment", {})))
    manifest = output / "train.json"
    write(manifest, dict(prompt=spec["prompt"], sides=sides, robot_info=os.path.relpath(info, output), robot_type=target.spec["id"], frames={s: target.frame(s) for s in sides}, episodes=train))
    if stage == "transform":
        return
    run(sys.executable, "training.package_trajectories", manifest, output / "local" / "task")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preview", "prepare", "hands", "eef", "robot", "transform"])
    parser.add_argument("config", type=Path, nargs="?", default=ROOT / "examples/new_task.yaml")
    parser.add_argument("output", type=Path, nargs="?", help="New run directory")
    args = parser.parse_args()
    if args.output is None and args.command not in ("preview", "prepare"):
        parser.error("For step-by-step processing, supply the task YAML and the run directory created by preview")
    name = "task-preview" if args.command == "preview" else "task-prepare"
    prepare(args.config, (args.output or ROOT / "outputs" / name).resolve(),
            args.command == "preview", "all" if args.command == "prepare" else args.command)
