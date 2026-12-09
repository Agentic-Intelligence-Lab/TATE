"""Evaluate native-time DTW before and after the three saved ARX r20 fits."""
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
    ARX_BATCH, TASKS, ArmTrajectory, DualArmTrajectory, csvwrite,
    load_eef_json, read, sha, write,
)

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

from correction.unpaired_scene_bridge import SceneBridge
from evaluation.align import align_pair
from evaluation.metrics import _rotation_errors_deg
from evaluation.pose_distribution import phase_pose_features
from scripts.evaluate_five_task_corrections import compile_dtw
from scripts.evaluate_pose_mmd_resampled import FIT_COUNT, FIT_SEEDS, load_arx, select
from scripts.evaluate_scenebridge_modes_1124 import packed


def native_real(work, episode, side):
    offset = 0 if side == "left" else 8
    with np.load(work / f"real_native/episode_{episode:06d}.npz") as native:
        t, values = native["times"], native["values"]
        valid = native["valid"] if "valid" in native else np.ones(len(t), bool)
    arm = ArmTrajectory(values[:, offset:offset+7], valid, values[:, offset+7].astype(np.int8),
                        f"{side}_flange_zero")
    return DualArmTrajectory(episode, t, {side: arm})


def transformed_native(source, side, p, r):
    raw = source["trajectory"]
    arm = raw.sides[side]
    pos = CubicSpline(source["grid"], p, bc_type="natural")(source["phase"])
    rot = RotationSpline(source["gridt"], Rotation.from_matrix(r))(raw.timestamps_s).as_quat()
    pose = np.column_stack((pos, rot))
    assert np.isfinite(pose).all()
    return DualArmTrajectory(raw.episode_id, raw.timestamps_s, {
        side: ArmTrajectory(pose, arm.valid, arm.gripper_binary, arm.frame_name)
    })


def evaluate_task(repo, task, prior):
    work = repo / f"outputs/scenebridge_{ARX_BATCH[task]}" / task
    saved = prior / f"arx_{task}"
    cohort = read(saved / "cohort.json")
    sides = cohort["sides"]
    real_ids = cohort["holdout_real_ids"]
    ego_ids = cohort["evaluation_ego_ids"]
    fitting_pool = set(cohort["fitting_pool_real_ids"])
    assert len(real_ids) == len(ego_ids) == 60
    assert not fitting_pool.intersection(real_ids)
    assert set(cohort["fitting_real_ids_by_seed"]) == set(map(str, FIT_SEEDS))

    audits = {row["episode"]: row for row in read(work / "ego_audit.json")}
    with (work / "per_episode.csv").open() as f:
        baseline = {
            (row.get("side", "right"), int(row["ego_episode"]), int(row["real_episode"])): row
            for row in csv.DictReader(f) if row["variant"] == "raw"
        }
    cfg = read(work / "eval_config.json")
    configs = {
        "original": cfg,
        "grasp_to_release": dict(cfg, segment=dict(start_event=1, end_event=2)),
    }
    expected = ["open", "close", "open"] + (["close"] if len(sides) == 2 else [])
    rows = []
    phase_features = {seed: [] for seed in FIT_SEEDS}
    feature_error = baseline_error = 0.
    for side in sides:
        ego_index, _, source, _, _, _, pairs = load_arx(repo, task, side)
        source_p, source_r, source_scene = select(source, ego_index, ego_ids)
        paired = {p["real_episode"]: p["ego_episode"] for p in pairs.values()}
        assert [paired[i] for i in real_ids] == ego_ids
        assert cohort["per_arm_source_fit_ego_ids"][side] == ego_index
        ego_native = []
        for j, episode in enumerate(ego_ids):
            record = audits[episode]
            tr = load_eef_json(Path(record["path"]), episode)
            assert tr.source["fingerprint"] == record["sha256"]
            phases = packed(tr, side, expected)
            np.testing.assert_allclose(phases["p"], source_p[j], atol=1e-12, rtol=0)
            np.testing.assert_allclose(phases["r"], source_r[j], atol=1e-12, rtol=0)
            ego_native.append(phases)
        real_native = [native_real(work, episode, side) for episode in real_ids]
        predictions = {}
        for seed in FIT_SEEDS:
            data = read(saved / f"model_{seed}_{side}.json")
            train = data["fitting_real_ids"]
            assert train == cohort["fitting_real_ids_by_seed"][str(seed)]
            assert len(set(train)) == FIT_COUNT and set(train) <= fitting_pool
            offset = np.asarray(data["orientation_pre_rotation"])
            model = SceneBridge.from_artifact(data["model"])
            p, r = model.predict(source_p, offset @ source_r, source_scene, mode="transport")
            predictions[seed] = (p, r)
            phase_features[seed].append(phase_pose_features(p, r))
        for j, (ego, real) in enumerate(zip(ego_native, real_native)):
            raw = ego["trajectory"]
            variants = [("raw", "", raw)]
            for seed, (p, r) in predictions.items():
                variants.append(("scene_bridge", seed, transformed_native(ego, side, p[j], r[j])))
            for method, seed, tr in variants:
                for scope, config in configs.items():
                    alignment = align_pair(tr, real, side, config)
                    q_ego = alignment.ego.pose_xyzw[alignment.ego_indices, 3:]
                    q_real = alignment.real.pose_xyzw[alignment.real_indices, 3:]
                    pos = alignment.normalized_cost * 1000
                    rot = float(_rotation_errors_deg(q_ego, q_real).mean())
                    if method == "raw" and scope == "original":
                        old = baseline[side, raw.episode_id, real.episode_id]
                        error = max(abs(pos-float(old["D_pos_mm"])), abs(rot-float(old["D_rot_deg"])))
                        assert error < 1e-6
                        baseline_error = max(baseline_error, error)
                    rows.append(dict(task=task, side=side, scope=scope, method=method, seed=seed,
                                     ego_episode=raw.episode_id, real_episode=real.episode_id,
                                     pos_mm=pos, rot_deg=rot))
    with np.load(saved / "pose_features.npz") as earlier:
        for seed, by_arm in phase_features.items():
            combined = np.concatenate(by_arm, axis=1) / np.sqrt(len(sides))
            # Earlier MMD saved features in the same cohort evaluation order.
            old = earlier[f"scene_bridge_{seed}"]
            np.testing.assert_allclose(combined, old, atol=1e-10, rtol=0)
            feature_error = max(feature_error, float(np.max(np.abs(combined - old))))
    return rows, dict(task=task, matches=60, sides=sides, original_config=cfg,
                      historical_raw_dtw_max_difference=baseline_error,
                      saved_model_pose_features_max_difference=feature_error)


def summarize(rows):
    per_fit, summary = [], []
    for task in TASKS:
        task_rows = [row for row in rows if row["task"] == task]
        for scope in ("original", "grasp_to_release"):
            for group in ("task", *sorted({row["side"] for row in task_rows})):
                selected = [row for row in task_rows if row["scope"] == scope
                            and (group == "task" or row["side"] == group)]
                metrics = {}
                for method, seed in [("raw", ""), *(("scene_bridge", s) for s in FIT_SEEDS)]:
                    pairs = {}
                    for row in selected:
                        if row["seed"] == seed and row["method"] == method:
                            pairs.setdefault(row["ego_episode"], []).append([row["pos_mm"], row["rot_deg"]])
                    assert len(pairs) == 60 and len({len(v) for v in pairs.values()}) == 1
                    values = np.array([np.mean(v, axis=0) for v in pairs.values()])
                    mean = values.mean(axis=0)
                    per_fit.append(dict(task=task, scope=scope, group=group, method=method, seed=seed,
                                        n_pairs=len(pairs), pos_mm=mean[0], rot_deg=mean[1],
                                        pos_pair_sd_mm=values[:, 0].std(ddof=1),
                                        rot_pair_sd_deg=values[:, 1].std(ddof=1)))
                    metrics[seed] = mean
                raw = metrics[""]
                fitted = np.array([metrics[s] for s in FIT_SEEDS])
                mean, sd = fitted.mean(axis=0), fitted.std(axis=0, ddof=1)
                summary.append(dict(task=task, scope=scope, group=group, n_pairs=60,
                                    raw_pos_mm=raw[0], transformed_pos_mm=mean[0], transformed_pos_fit_sd_mm=sd[0],
                                    raw_rot_deg=raw[1], transformed_rot_deg=mean[1], transformed_rot_fit_sd_deg=sd[1]))
    return per_fit, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("outputs/arx_dtw_r20_three_draws"))
    args = parser.parse_args()
    prior = args.repo / "outputs/distribution_mmd_pose_r20_three_draws"
    out = args.repo / args.output
    out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    lock = (out / "pipeline.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    write(out / "status.json", dict(state="running"))
    try:
        write(out / "protocol.json", dict(
            robot="arx", tasks=TASKS, fit_count=FIT_COUNT, fit_seeds=FIT_SEEDS,
            original="each task's historical event range", grasp_to_release="event 1 through event 2",
            aggregation="per-pair arm mean, then mean over fixed 60 pairs; sample SD across three fitted models",
            position="accumulated position DTW divided by mean valid input length",
            orientation="mean SO(3) geodesic angle along the position DTW path",
            prior=str(prior), code_sha256=sha(Path(__file__)), dtw_validation=compile_dtw(),
        ))
        rows, checks = [], []
        for task in TASKS:
            scores, verification = evaluate_task(args.repo, task, prior)
            rows.extend(scores)
            checks.append(verification)
            print("COMPLETE", task, verification, flush=True)
        assert len(rows) == 2880
        per_fit, summary = summarize(rows)
        csvwrite(out / "per_pair.csv", rows)
        csvwrite(out / "per_fit.csv", per_fit)
        csvwrite(out / "summary.csv", summary)
        write(out / "validation.json", dict(tasks=checks))
        write(out / "status.json", dict(state="complete", rows=len(rows)))
    except Exception:
        write(out / "status.json", dict(state="failed", traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
