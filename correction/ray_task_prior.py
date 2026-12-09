"""Experimental calibrated-ray depth correction using a robot height prior.

No source/target pairing or shared image coordinates. This first ablation uses
phase height only; it is not the full task-shape/contact estimator in the design.
All coordinates must use a calibrated metric, z-up robot/table frame.
"""
import numpy as np
from scipy.optimize import lsq_linear


class RayTaskPrior:
    def fit(self, robot_positions):
        p = np.asarray(robot_positions, dtype=float)
        if p.ndim != 3 or p.shape[2] != 3 or len(p) < 4 or not np.isfinite(p).all():
            raise ValueError('Require >=4 finite NxTx3 robot trajectories')
        self.height = np.median(p[:, :, 2], axis=0)
        self.spread = np.maximum(1.4826 * np.median(np.abs(p[:, :, 2]-self.height), axis=0), .015)
        return self

    def predict(self, positions, camera_in_output, depth_sigma=.20, smooth_sigma=.02):
        p = np.asarray(positions, dtype=float)
        transform = np.asarray(camera_in_output, dtype=float)
        if p.shape != (len(self.height), 3) or transform.shape != (4, 4):
            raise ValueError('Invalid trajectory or camera transform shape')
        rot, origin = transform[:3, :3], transform[:3, 3]
        if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-5):
            raise ValueError('Camera rotation must be orthonormal')
        cam = (p-origin) @ rot
        if not np.isfinite(cam).all() or np.any(cam[:, 2] <= 0):
            raise ValueError('Invalid or behind-camera observations')
        rays = (cam / cam[:, 2, None]) @ rot.T
        z = cam[:, 2]
        n = len(z)
        second = np.diff(np.eye(n), n=2, axis=0)
        # Smooth the depth *correction*, preserving observed motion where possible.
        a = np.vstack([np.diag(rays[:, 2]/self.spread), np.eye(n)/depth_sigma,
                       second/smooth_sigma])
        b = np.r_[(self.height-p[:, 2])/self.spread, np.zeros(n), np.zeros(n-2)]
        solution = lsq_linear(a, b, bounds=(.01-z, np.full(n, np.inf)))
        if not solution.success:
            raise RuntimeError(solution.message)
        corrected = origin + rays*(z+solution.x)[:, None]
        return corrected, dict(depth_delta_m=solution.x.tolist(), cost=float(solution.cost),
                              min_vertical_ray_component=float(np.min(np.abs(rays[:, 2]))))

    def artifact(self):
        return dict(schema='tate.ray_height_prior.experimental', height=self.height.tolist(),
                    spread=self.spread.tolist(), limitations='phase-height ablation; no orientation or IK')
