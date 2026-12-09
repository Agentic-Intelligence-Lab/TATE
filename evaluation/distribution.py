"""Episode-level multi-bandwidth RBF MMD for scene/trajectory distributions.

The public score is the nonnegative empirical (V-statistic) MMD squared.
It has finite-sample bias: neither zero nor a real/real score is an acceptance
threshold. Kernels and feature scales must be frozen across compared methods.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

BANDWIDTHS = (0.5, 1.0, 2.0)


def squared_distances(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("Expected two feature matrices with equal feature dimension")
    if not len(x) or not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Features must be nonempty and finite")
    return cdist(x, y, metric="sqeuclidean")


def mixture_rbf(x, y, bandwidths=BANDWIDTHS):
    bandwidths = np.asarray(bandwidths, dtype=float)
    if bandwidths.ndim != 1 or not len(bandwidths) or not np.isfinite(bandwidths).all() or np.any(bandwidths <= 0):
        raise ValueError("Bandwidths must be finite and positive")
    d2 = squared_distances(x, y)
    return np.mean([np.exp(-d2 / (2 * sigma**2)) for sigma in bandwidths], axis=0)


def mmd2_from_grams(xx, yy, xy):
    xx, yy, xy = (np.asarray(k, dtype=float) for k in (xx, yy, xy))
    if xx.ndim != 2 or yy.ndim != 2 or xx.shape[0] != xx.shape[1] or yy.shape[0] != yy.shape[1] or xy.shape != (len(xx), len(yy)):
        raise ValueError("Inconsistent Gram matrix shapes")
    if not xx.size or not yy.size or not all(np.isfinite(k).all() for k in (xx, yy, xy)):
        raise ValueError("Gram matrices must be nonempty and finite")
    value = float(xx.mean() + yy.mean() - 2 * xy.mean())
    if value < -1e-10:
        raise ValueError("Negative V-statistic: the supplied matrices are not a consistent PSD kernel")
    return max(value, 0.0)


def kernel_triplets(source, target, bandwidths=BANDWIDTHS):
    """Return pose, action, scene and product-kernel joint Gram matrices.

    source/target contain 'pose', 'action', 'scene' feature matrices. Joint is
    k_scene * k_action, not an average of marginal MMDs. Each component kernel
    is an equal mixture of three RBF bandwidths by default.
    """
    result = {}
    for name in ("pose", "action", "scene"):
        x, y = source[name], target[name]
        result[name] = (mixture_rbf(x, x, bandwidths), mixture_rbf(y, y, bandwidths), mixture_rbf(x, y, bandwidths))
    result["joint"] = tuple(a * b for a, b in zip(result["scene"], result["action"]))
    return result


def scene_scaler(training_scenes):
    """Choose all scene normalization using the transformation-fitting set."""
    x = np.asarray(training_scenes, dtype=float)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Need at least two finite training scenes")
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-3)
    z = (x - center) / scale / np.sqrt(x.shape[1])
    d2 = squared_distances(z, z)[np.triu_indices(len(z), 1)]
    positive = d2[d2 > 1e-12]
    bandwidth = float(np.sqrt(np.median(positive))) if len(positive) else 1.0
    return dict(center=center.tolist(), scale=scale.tolist(), bandwidth=bandwidth)


def scale_scenes(scenes, scaler):
    x = np.asarray(scenes, dtype=float)
    return (x - scaler["center"]) / scaler["scale"] / (np.sqrt(x.shape[1]) * scaler["bandwidth"])


def arm_features(p, r, duration, gripper, position_scale_m=0.05, rotation_scale_rad=np.pi / 6):
    """Fixed geometry + native timing; one row per episode, no learned encoder.

    p: N,T,3; r: N,T,3,3. Rotation matrices avoid quaternion sign/Euler-wrap
    artefacts. Frobenius distance / sqrt(2) is locally the SO(3) angle.
    duration: four native intervals defined by first open/close/release.
    gripper: binary waveform on a uniform native-time grid.
    """
    p, r, duration, gripper = [np.asarray(a, dtype=float) for a in (p, r, duration, gripper)]
    if p.ndim != 3 or p.shape[-1] != 3 or r.shape != (*p.shape[:2], 3, 3):
        raise ValueError("Invalid phase position/rotation shape")
    n, t, _ = p.shape
    if duration.shape != (n, 4) or gripper.ndim != 2 or len(gripper) != n or np.any(duration <= 0):
        raise ValueError("Invalid native timing/gripper features")
    if not all(np.isfinite(a).all() for a in (p, r, duration, gripper)) or not np.isin(gripper, [0, 1]).all():
        raise ValueError("Features must be finite; gripper must be binary")
    if position_scale_m <= 0 or rotation_scale_rad <= 0:
        raise ValueError("Physical scales must be positive")
    # 21 equally spaced phase nodes, including endpoints, shared by all modes.
    nodes = np.rint(np.linspace(0, t - 1, 21)).astype(int)
    xyz = p[:, nodes].reshape(n, -1) / (position_scale_m * np.sqrt(len(nodes)))
    rot = r[:, nodes].reshape(n, -1) / (rotation_scale_rad * np.sqrt(2 * len(nodes)))
    pose = np.concatenate([xyz, rot], axis=1) / np.sqrt(2)
    timing = np.log1p(duration) / (np.log(2) * np.sqrt(4))
    grip = gripper / np.sqrt(gripper.shape[1])
    # Equal weight for position, orientation, timing and gripper blocks.
    action = np.concatenate([pose / np.sqrt(2), timing / 2, grip / 2], axis=1)
    return dict(pose=pose, action=action)


def combine_arms(arms):
    """One joint bimanual sample per episode; do not average two arm MMDs."""
    if not arms:
        raise ValueError("No arm features")
    return {key: np.concatenate([a[key] for a in arms], axis=1) / np.sqrt(len(arms)) for key in ("pose", "action")}


def bootstrap_scores(grams, paired, repeats=500, seed=1126):
    """Descriptive episode bootstrap conditional on the frozen fitted model.

    ARX resamples both domains by scene-pair ID. Piper resamples independently.
    These percentile ranges do not include transformation-fitting uncertainty.
    """
    xx, yy, xy = grams
    n, m = len(xx), len(yy)
    if paired and n != m:
        raise ValueError("Paired bootstrap requires equal sizes and aligned IDs")
    rng = np.random.default_rng(seed)
    wx = rng.multinomial(n, np.full(n, 1 / n), size=repeats) / n
    wy = wx if paired else rng.multinomial(m, np.full(m, 1 / m), size=repeats) / m
    values = np.einsum("bi,ij,bj->b", wx, xx, wx) + np.einsum("bi,ij,bj->b", wy, yy, wy) - 2 * np.einsum("bi,ij,bj->b", wx, xy, wy)
    return values


def balanced_reference(grams, repeats=200, seed=1126):
    """Matched-size method/real and disjoint real/real descriptive reference.

    Uses k=min(source_n,target_n//2) samples per set; no replacement within
    a replicate. Percentiles describe random subsets, not confidence bounds.
    """
    xx, yy, xy = grams
    n, m = len(xx), len(yy)
    k = min(n, m // 2)
    if k < 2:
        raise ValueError("Need at least four held-out real episodes")
    rng = np.random.default_rng(seed)
    candidate, reference = [], []
    for _ in range(repeats):
        a = rng.choice(n, k, replace=False)
        b, c = np.split(rng.choice(m, 2 * k, replace=False), 2)
        candidate.append(mmd2_from_grams(xx[np.ix_(a, a)], yy[np.ix_(b, b)], xy[np.ix_(a, b)]))
        reference.append(mmd2_from_grams(yy[np.ix_(b, b)], yy[np.ix_(c, c)], yy[np.ix_(b, c)]))
    def describe(values):
        return dict(mean=float(np.mean(values)), p05=float(np.quantile(values, .05)), p95=float(np.quantile(values, .95)))
    return dict(n_per_set=k, repeats=repeats, candidate=describe(candidate), real_real=describe(reference))
