"""Evaluate three 20-demo SceneBridge fits against a fixed real holdout."""
from __future__ import annotations

import argparse
import csv
import fcntl
from pathlib import Path
import signal
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_distribution_mmd import (
    ARX_BATCH, PIPER_WORK, TASKS, ArmTrajectory, DualArmTrajectory,
    csvwrite, load_pairs, phase_pack, read, sha, write,
)

import numpy as np
from scipy.spatial.transform import Rotation

from correction.unpaired_scene_bridge import SceneBridge
from evaluation.distribution import balanced_reference, mmd2_from_grams
from evaluation.pose_distribution import phase_pose_features, pose_kernel_triplets
from scripts.evaluate_pose_mmd import independent_score


FIT_SEEDS = (112601, 112602, 112603)
SPLIT_SEED = 112600
SUBSET_SEED = 112604
FIT_COUNT = 20
HOLDOUT_COUNT = 60
SUBSET_REPEATS = 200
MODES = {"mean_only": "mean", "scene_bridge": "transport"}


def load_arx(repo, task, side):
    batch = ARX_BATCH[task]
    work = repo / f"outputs/scenebridge_{batch}" / task
    old = repo / "outputs/scenebridge_r20_evaluation_1126" / f"{task}_{batch}_{side}"
    pairs = load_pairs(work, read(work / "results.json")["ego_total"])
    scenes = {row["episode"]: row for row in read(work / "scene_audit.json")}
    with np.load(old / "training_inputs.npz") as cached:
        source = tuple(cached[f"source_{k}"] for k in ("p", "r", "scene"))
        old_target = tuple(cached[f"target_{k}"] for k in ("p", "r", "scene"))
    with np.load(old / "scene_bridge_phase.npz") as cached:
        ego_ids = [pairs[int(i)]["ego_episode"] for i in cached["pair_ids"]]

    real_ids, positions, rotations, real_scenes = [], [], [], []
    offset = 0 if side == "left" else 8
    for pair in pairs.values():
        episode = pair["real_episode"]
        with np.load(work / f"real_native/episode_{episode:06d}.npz") as native:
            times, values = native["times"], native["values"]
            valid = native["valid"] if "valid" in native else np.ones(len(times), bool)
        arm = ArmTrajectory(
            values[:, offset:offset+7], valid, values[:, offset+7].astype(np.int8),
            f"{side}_flange_zero",
        )
        p, r, _ = phase_pack(DualArmTrajectory(episode, times, {side: arm}), side)
        scene = scenes[episode]
        real_scenes.append(scene["scene"] if "scene" in scene else scene["scenes"][side])
        real_ids.append(episode)
        positions.append(p)
        rotations.append(r)
    target = tuple(np.asarray(part) for part in (positions, rotations, real_scenes))
    old_train = read(old / "split.json")["calibration_real_ids"]
    for cached, rebuilt in zip(old_target, select(target, real_ids, old_train)):
        np.testing.assert_allclose(rebuilt, cached, atol=1e-12, rtol=0)
    return ego_ids, real_ids, source, target, old_train, old, pairs


def load_piper(repo, task, side):
    work = repo / "outputs" / PIPER_WORK[task]
    old = repo / "outputs/piper_mmd_both_normalized_r20_1126" / f"piper_{task}" / f"inputs_{side}"
    path = work / ("phase_inputs.npz" if task == "cube" else f"phase_inputs_{side}.npz")
    with np.load(path) as cached, np.load(old / "rebuilt_scenes.npz") as audited:
        ego_ids, real_ids = (list(map(int, cached[f"{domain}_ids"])) for domain in ("source", "target"))
        for domain in ("source", "target"):
            np.testing.assert_array_equal(cached[f"{domain}_ids"], audited[f"{domain}_ids"])
            np.testing.assert_array_equal(cached[f"{domain}_scene"], audited[f"{domain}_scene"])
        source, target = (
            (cached[f"{domain}_p"], cached[f"{domain}_r"], audited[f"{domain}_scene"])
            for domain in ("source", "target")
        )
    old_train = read(old / "fit_validation.json")["train_real_ids"]
    return ego_ids, real_ids, source, target, old_train, old, None


def select(arrays, ids, selected):
    indices = [ids.index(i) for i in selected]
    return tuple(a[indices] for a in arrays)


def fit(source, target, center_orientation):
    p, r, s = source
    tp, tr, ts = target
    offset = np.broadcast_to(np.eye(3), (r.shape[1], 3, 3)).copy()
    if center_orientation:
        source_mean = np.array([Rotation.from_matrix(r[:, k]).mean().as_matrix() for k in range(r.shape[1])])
        target_mean = np.array([Rotation.from_matrix(tr[:, k]).mean().as_matrix() for k in range(tr.shape[1])])
        offset = target_mean @ source_mean.transpose(0, 2, 1)
    model = SceneBridge(rank=6, outside_scale=.25, shrinkage=.3)
    model.fit(p, offset @ r, s, tp, tr, ts)
    return model, offset


def verify_previous_fit(data, centered):
    _, real_ids, source, target, old_train, old, _ = data
    model, offset = fit(source, select(target, real_ids, old_train), centered)
    p, r, s = source
    max_error = 0.
    for name, mode in MODES.items():
        predicted = model.predict(p, offset @ r, s, mode=mode)
        with np.load(old / f"{name}_phase.npz") as previous:
            for actual, key in zip(predicted, ("p", "r")):
                expected = previous[key]
                np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)
                max_error = max(max_error, float(np.max(np.abs(actual - expected))))
    return max_error


def evaluate_task(repo, out, robot, task):
    sides = ("left", "right") if task in ("cola", "drawer") else ("right",)
    loader = load_arx if robot == "arx" else load_piper
    arms = [loader(repo, task, side) for side in sides]
    centered = robot == "piper" and task != "cube"
    previous_error = max(verify_previous_fit(arm, centered) for arm in arms)
    real_ids = set.intersection(*(set(a[1]) for a in arms))
    ego_ids = set.intersection(*(set(a[0]) for a in arms))
    if robot == "arx":
        paired_ego = {p["real_episode"]: p["ego_episode"] for p in arms[0][-1].values()}
        eligible = sorted(i for i in real_ids if paired_ego[i] in ego_ids)
    else:
        eligible = sorted(real_ids)
    holdout = sorted(map(int, np.random.default_rng(SPLIT_SEED).choice(eligible, HOLDOUT_COUNT, replace=False)))
    test_ego = [paired_ego[i] for i in holdout] if robot == "arx" else sorted(ego_ids)
    fit_pool = sorted(real_ids - set(holdout))
    draws = {
        seed: list(map(int, np.random.default_rng(seed).choice(fit_pool, FIT_COUNT, replace=False)))
        for seed in FIT_SEEDS
    }
    assert len({frozenset(ids) for ids in draws.values()}) == len(FIT_SEEDS)
    assert all(len(set(ids)) == FIT_COUNT and not set(ids).intersection(holdout) for ids in draws.values())

    dest = out / f"{robot}_{task}"
    dest.mkdir(exist_ok=True)
    write(dest / "cohort.json", dict(
        robot=robot, task=task, sides=sides, centered_orientation=centered,
        split_seed=SPLIT_SEED, holdout_real_ids=holdout, evaluation_ego_ids=test_ego,
        fitting_pool_real_ids=fit_pool, fitting_real_ids_by_seed=draws,
        per_arm_source_fit_ego_ids={side: a[0] for side, a in zip(sides, arms)},
        previous_prediction_max_difference=previous_error,
    ))
    def combine(features):
        return np.concatenate(features, axis=1) / np.sqrt(len(arms))

    real_pose = combine([phase_pose_features(*select(a[3], a[1], holdout)[:2]) for a in arms])
    raw_pose = combine([phase_pose_features(*select(a[2], a[0], test_ego)[:2]) for a in arms])
    features = {"target_pose": real_pose, "raw_pose": raw_pose}
    rows = []
    reference = None
    def score(pose, method, seed):
        nonlocal reference
        grams = pose_kernel_triplets(pose, real_pose)["pose"]
        full = mmd2_from_grams(*grams)
        np.testing.assert_allclose(full, independent_score(pose, real_pose, None, None, False), atol=1e-10, rtol=0)
        balanced = balanced_reference(grams, repeats=SUBSET_REPEATS, seed=SUBSET_SEED)
        if reference is None:
            reference = balanced["real_real"]
        assert reference == balanced["real_real"]
        rows.append(dict(robot=robot, task=task, method=method, fit_seed=seed,
                         ego_n=len(pose), real_n=len(real_pose), matched_n_per_group=balanced["n_per_set"],
                         matched_mmd2=balanced["candidate"]["mean"], full_mmd2=full))

    score(raw_pose, "raw", "")
    for seed, train_ids in draws.items():
        predictions = {name: [] for name in MODES}
        for side, (source_ids, target_ids, source, target, *_) in zip(sides, arms):
            model, offset = fit(source, select(target, target_ids, train_ids), centered)
            write(dest / f"model_{seed}_{side}.json", dict(
                model=model.artifact(), orientation_pre_rotation=offset.tolist(), fitting_real_ids=train_ids,
            ))
            p, r, scene = select(source, source_ids, test_ego)
            for name, mode in MODES.items():
                predictions[name].append(phase_pose_features(*model.predict(p, offset @ r, scene, mode=mode)))
        for name, by_arm in predictions.items():
            pose = combine(by_arm)
            features[f"{name}_{seed}"] = pose
            score(pose, name, seed)

    np.savez_compressed(dest / "pose_features.npz", **features)
    write(dest / "real_real.json", dict(n_per_group=HOLDOUT_COUNT//2, repeats=SUBSET_REPEATS, **reference))
    summary = dict(robot=robot, task=task, ego_n=len(test_ego), real_n=len(holdout),
                   fitting_pool_n=len(fit_pool), matched_n_per_group=HOLDOUT_COUNT//2,
                   real_real_mmd2=reference["mean"], real_real_p05=reference["p05"], real_real_p95=reference["p95"])
    for method in ("raw", *MODES):
        subset = [r for r in rows if r["method"] == method]
        for metric in ("matched_mmd2", "full_mmd2"):
            values = [r[metric] for r in subset]
            summary[f"{method}_{metric}"] = float(np.mean(values))
            if method != "raw":
                summary[f"{method}_{metric}_fit_sd"] = float(np.std(values, ddof=1))
    print("COMPLETE", robot, task, flush=True)
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("outputs/distribution_mmd_pose_r20_three_draws"))
    args = parser.parse_args()
    out = args.repo / args.output
    out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    lock = (out / "pipeline.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    write(out / "protocol.json", dict(
        fit_count=FIT_COUNT, fit_seeds=FIT_SEEDS, holdout_count=HOLDOUT_COUNT,
        split_seed=SPLIT_SEED, subset_seed=SUBSET_SEED, subset_repeats=SUBSET_REPEATS,
        metric="V-statistic pose MMD squared, 21 phase nodes, 50 mm / 30 degrees, equal position/rotation weights",
        kernel_bandwidths=[.5, 1., 2.],
        fit_pool="all eligible real outside fixed holdout; draws may overlap across seeds",
        source_fit="all healthy ego per arm; transductive",
        matched_metric="200 common 30-vs-30 subsamples; Real-Real uses disjoint halves of holdout",
        script_sha256=sha(Path(__file__)),
    ))
    write(out / "status.json", {"state": "running"})
    try:
        summaries, all_rows = [], []
        for robot in ("arx", "piper"):
            for task in TASKS:
                summary, rows = evaluate_task(args.repo, out, robot, task)
                summaries.append(summary)
                all_rows.extend(rows)
        csvwrite(out / "task_summary.csv", summaries)
        csvwrite(out / "per_fit.csv", all_rows)
        write(out / "status.json", dict(state="complete", tasks=len(summaries), rows=len(all_rows)))
    except Exception:
        write(out / "status.json", dict(state="failed", traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
