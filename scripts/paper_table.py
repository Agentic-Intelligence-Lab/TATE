"""Aggregate four task means within each fit, then report across-fit variation."""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1] / "docs/paper-results"
TASKS = {"cube", "cola", "bowl", "drawer"}


def rows(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def average(records, metric):
    if len(records) != 4 or {r["task"] for r in records} != TASKS:
        raise ValueError(f"Expected one {metric} estimate per paper task")
    return mean(float(r[metric]) for r in records)


def report(records, metric, seed_column, scale):
    raw = average([r for r in records if r["method"] == "raw"], metric)
    fitted = [scale * average([r for r in records if r["method"] == "scene_bridge"
                               and r[seed_column] == str(seed)], metric)
              for seed in (112601, 112602, 112603)]
    print(f"{metric}: raw {scale * raw:.2f}, TATE {mean(fitted):.2f} ± {stdev(fitted):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mmd-dir", type=Path, help="Recomputed pose MMD output directory")
    parser.add_argument("--dtw-dir", type=Path, help="Recomputed ARX DTW output directory")
    args = parser.parse_args()
    mmd = rows(args.mmd_dir / "per_fit.csv" if args.mmd_dir else ROOT / "pose_mmd.csv")
    summary = rows(args.mmd_dir / "task_summary.csv" if args.mmd_dir else ROOT / "pose_summary.csv")
    dtw = rows(args.dtw_dir / "per_fit.csv" if args.dtw_dir else ROOT / "arx_dtw.csv")
    for robot in ("arx", "piper"):
        print(robot)
        report([r for r in mmd if r["robot"] == robot],
               "matched_mmd2", "fit_seed", 1000)
        reference = average([r for r in summary if r["robot"] == robot],
                            "real_real_mmd2")
        print(f"Real–Real: {1000 * reference:.2f}")
    full = [r for r in dtw if r["scope"] == "original" and r["group"] == "task"]
    for key in ("pos_mm", "rot_deg"):
        report(full, key, "seed", 1)
