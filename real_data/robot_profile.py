"""Resolve robot-specific geometry and decode a measured joint episode to TCP poses."""
from pathlib import Path
import json

import numpy as np
import yaml


def rigid(value):
    m = np.asarray(value, dtype=float)
    if (m.shape != (4, 4) or not np.allclose(m[3], [0, 0, 0, 1])
            or not np.all(np.isfinite(m)) or not np.allclose(m[:3,:3].T @ m[:3,:3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(m[:3,:3]), 1, atol=1e-5)):
        raise ValueError("Expected a finite rigid homogeneous transform")
    return m


class RobotProfile:
    def __init__(self, path, calibration=None):
        self.path = Path(path).resolve()
        self.spec = yaml.safe_load(self.path.read_text())
        self.rig = calibration or self.asset("calibration")
        self.geometry = yaml.safe_load(self.rig.read_text())["arm_extrinsics"]

    def asset(self, key):
        return (self.path.parent / self.spec[key]).resolve(strict=True)

    def frame(self, side):
        return self.geometry[side]["eef_frame"]


class RobotFK:
    def __init__(self, profile, info, sides):
        import mujoco

        self.profile = profile
        self.model = mujoco.MjModel.from_xml_path(str(profile.asset("model")))
        self.data = mujoco.MjData(self.model)
        self.column = profile.spec["state_column"]
        names = info["features"][self.column].get("names") or profile.spec.get("state_names")
        if not isinstance(names, list) or len(set(names)) != len(names):
            raise ValueError("Provide unique state_names in the adapter or named LeRobot state features")
        self.width = len(names)
        self.arms = {}
        for side in sides:
            arm = profile.spec["arms"][side]
            joints = [self.model.joint(j) for j in arm["joints"]]
            if any(int(j.type[0]) not in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE) for j in joints):
                raise ValueError("Expected scalar prismatic/revolute joints")
            if len(joints) != len(arm["fields"]) or not joints:
                raise ValueError(f"{side}: joint and state field lists must correspond")
            g = arm["gripper"]
            if not min(g["open"], g["closed"]) < g["threshold"] < max(g["open"], g["closed"]):
                raise ValueError(f"{side}: threshold must lie between open and closed")
            if ("tcp_site" in arm) == ("tcp_body" in arm):
                raise ValueError(f"{side}: supply exactly one TCP site or body")
            kind = "site" if "tcp_site" in arm else "body"
            # Resolve the name before processing frames.
            tip = getattr(self.data, kind)(arm[f"tcp_{kind}"])
            self.arms[side] = dict(q=[int(j.qposadr[0]) for j in joints], fields=[names.index(k) for k in arm["fields"]],
                                   grip=names.index(g["field"]), g=g, tip=tip,
                                   offset=rigid(arm.get("T_tcp_in_tip", np.eye(4))),
                                   world_to_frame=np.linalg.inv(rigid(profile.geometry[side]["T_eef_frame_in_scene"])))

    def convert(self, parquet, index, fps, output):
        import mujoco
        import pandas as pd

        table = pd.read_parquet(parquet)
        if "episode_index" in table and set(table["episode_index"]) != {index}:
            raise ValueError(f"{parquet}: expected episode {index}")
        if "frame_index" in table:
            table = table.sort_values("frame_index")
            if not np.array_equal(table["frame_index"], np.arange(len(table))):
                raise ValueError(f"{parquet}: expected contiguous episode-local frames")
        states = np.stack(table[self.column]).astype(float)
        if states.shape != (len(table), self.width) or not np.isfinite(states).all():
            raise ValueError(f"{parquet}: invalid measured state")
        times = table["timestamp"].to_numpy() if "timestamp" in table else np.arange(len(table))/fps
        frames = []
        for t, state in zip(times-times[0], states):
            for arm in self.arms.values():
                self.data.qpos[arm["q"]] = state[arm["fields"]]
            mujoco.mj_forward(self.model, self.data)
            poses = {}
            for side, arm in self.arms.items():
                tip = np.eye(4)
                tip[:3, :3] = arm["tip"].xmat.reshape(3, 3)
                tip[:3, 3] = arm["tip"].xpos
                raw, g = state[arm["grip"]], arm["g"]
                closed = raw >= g["threshold"] if g["closed"] > g["open"] else raw <= g["threshold"]
                poses[side] = dict(output_frame=self.profile.frame(side),
                                   T_tcp_in_output_frame=(arm["world_to_frame"] @ tip @ arm["offset"]).tolist(),
                                   gripper=dict(binary=int(closed)))
            frames.append(dict(timestamp_s=float(t), arms=poses))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(dict(schema="tate.robot_tcp", schema_version=1,
                                          source=dict(episode_index=index), frames=frames), allow_nan=False))
