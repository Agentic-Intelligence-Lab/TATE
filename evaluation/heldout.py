"""Evaluate new ARX episodes using three unpaired fits and explicit held-out references."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

from correction.phase_grid import packed
from correction.unpaired_scene_bridge import SceneBridge
from evaluation.align import align_pair
from evaluation.distribution import balanced_reference
from evaluation.loaders import load_eef_json, load_real_fk_json
from evaluation.metrics import _rotation_errors_deg
from evaluation.pose_distribution import phase_pose_features, pose_kernel_triplets
from evaluation.types import ArmTrajectory, DualArmTrajectory


def records(base, rows, loader):
    result = [(loader(base / row["path"]), row.get("scene", [])) for row in rows]
    hashes = [tr.source["fingerprint"] for tr, _ in result]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Repeated episode in cohort")
    return result


def evaluate(spec, base):
    ego = records(base, spec["ego"], load_eef_json)
    pool = records(base, spec["robot"], load_real_fk_json)
    hold = records(base, spec["holdout"], load_real_fk_json)
    if {t.source["fingerprint"] for t, _ in pool} & {t.source["fingerprint"] for t, _ in hold}:
        raise ValueError("A held-out robot trajectory was included in fitting")
    matches = spec.get("pairs", [])
    if matches and any(len(set(indices)) != len(indices) for indices in zip(*matches)):
        raise ValueError("Expected distinct held-out matched pairs")
    for e, h in matches:
        if not (0 <= e < len(ego) and 0 <= h < len(hold)):
            raise ValueError("Pair index outside cohort")
    sides = spec["sides"]
    results = []
    for seed in (112601, 112602, 112603):
        selected = np.random.default_rng(seed).choice(len(pool), 20, replace=False)
        features = {name: [] for name in ("raw", "target", "transformed")}
        errors = {"transformed": []}
        if spec.get("compare_raw", True):
            errors["raw"] = []
        for side in sides:
            def pack(rows):
                return [packed(tr, side, spec["events"]) for tr, _ in rows]

            def arrays(samples):
                return tuple(np.stack([s[key] for s in samples]) for key in ("p", "r"))

            source, target = pack(ego), pack([pool[i] for i in selected])
            p, r = arrays(source)
            def scenes(rows):
                return np.stack([s[side] if isinstance(s, dict) else s for _, s in rows])

            scene = scenes(ego)
            model = SceneBridge().fit(p, r, scene, *arrays(target), scenes([pool[i] for i in selected]))
            pp, rr = model.predict(p, r, scene)
            for name, poses in (("raw", (p, r)), ("target", arrays(pack(hold))), ("transformed", (pp, rr))):
                features[name].append(phase_pose_features(*poses))
            for e, h in matches:
                raw, ref = ego[e][0], hold[h][0]
                sample = source[e]
                xyz = CubicSpline(sample["grid"], pp[e], bc_type="natural")(sample["phase"])
                q = RotationSpline(sample["gridt"], Rotation.from_matrix(rr[e]))(raw.timestamps_s).as_quat()
                arm = raw.sides[side]
                predicted = DualArmTrajectory(e, raw.timestamps_s, {side: ArmTrajectory(
                    np.column_stack((xyz, q)), arm.valid, arm.gripper_binary, ref.sides[side].frame_name)})
                for name, tr in (("raw", raw), ("transformed", predicted)):
                    if name not in errors:
                        continue
                    path = align_pair(tr, ref, side, spec.get("alignment", {}))
                    angle = _rotation_errors_deg(path.ego.pose_xyzw[path.ego_indices, 3:],
                                                 path.real.pose_xyzw[path.real_indices, 3:]).mean()
                    errors[name].append([1000 * path.normalized_cost, angle])
        vectors = {k: np.concatenate(v, axis=1)/np.sqrt(len(sides)) for k, v in features.items()}
        scores = {}
        for name in errors:
            grams = pose_kernel_triplets(vectors[name], vectors["target"])["pose"]
            scores[name] = balanced_reference(grams, repeats=200, seed=112604)
            if matches:
                scores[name]["dtw_mm_deg"] = np.mean(errors[name], axis=0).tolist()
        results.append(dict(seed=seed, fitting_paths=[spec["robot"][i]["path"] for i in selected], scores=scores))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(json.loads(args.manifest.read_text()), args.manifest.parent),
                     indent=2, allow_nan=False))
