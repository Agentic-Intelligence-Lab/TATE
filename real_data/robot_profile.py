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
        self.rig = calibration or (self.asset("calibration") if "calibration" in self.spec else None)
        self.geometry = yaml.safe_load(self.rig.read_text())["arm_extrinsics"] if self.rig else self.spec["arms"]

    def asset(self, key):
        return (self.path.parent / self.spec[key]).resolve(strict=True)

    def frame(self, side):
        return self.geometry[side]["eef_frame"]


class RobotEpisodes:
    """Read one episode; subclasses supply TCP poses already in the target frame."""

    def __init__(self, profile, info, sides):
        self.profile = profile
        self.sides = sides
        self.column = profile.spec["state_column"]
        feature = info["features"][self.column]
        self.names = feature.get("names") or profile.spec.get("state_names")
        self.width = feature.get("shape", [len(self.names or [])])[0]
        self.grippers = {}
        for side in sides:
            g = profile.spec["arms"][side]["gripper"]
            index = g["index"] if "index" in g else self.field_index(g["field"])
            if not 0 <= index < self.width:
                raise ValueError(f"{side}: gripper index outside state vector")
            if not min(g["open"], g["closed"]) < g["threshold"] < max(g["open"], g["closed"]):
                raise ValueError(f"{side}: threshold must lie between open and closed")
            self.grippers[side] = index, g

    def field_index(self, field):
        if not isinstance(self.names, list) or len(set(self.names)) != len(self.names):
            raise ValueError("Supply unique LeRobot state field names or state_names in the adapter")
        return self.names.index(field)

    def convert(self, parquet, index, fps, output):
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
        stamp = self.profile.spec.get("timestamp_column", "timestamp")
        if "timestamp_column" in self.profile.spec and stamp not in table:
            raise ValueError(f"{parquet}: missing configured timestamp column {stamp}")
        times = table[stamp].to_numpy() if stamp in table else np.arange(len(table))/fps
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError(f"{parquet}: invalid timestamps")
        frames = []
        for t, state, tcp in zip(times-times[0], states, self.poses(table, states), strict=True):
            arms = {}
            for side, pose in tcp.items():
                col, g = self.grippers[side]
                direction = np.sign(g["closed"]-g["open"])
                distance = direction * (state[col]-g["threshold"])
                closed = distance >= 0 if g.get("inclusive", True) else distance > 0
                arms[side] = dict(output_frame=self.profile.frame(side), T_tcp_in_output_frame=pose.tolist(),
                                  gripper=dict(binary=int(closed)))
            frames.append(dict(timestamp_s=float(t), arms=arms))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(dict(schema="tate.robot_tcp", schema_version=1,
                                          source=dict(episode_index=index), frames=frames), allow_nan=False))


class RobotFK(RobotEpisodes):
    """Target joint positions in radians/metres, FK from an MJCF or URDF model."""

    def __init__(self, profile, info, sides):
        import mujoco

        super().__init__(profile, info, sides)
        self.model = mujoco.MjModel.from_xml_path(str(profile.asset("model")))
        self.data = mujoco.MjData(self.model)
        self.arms = {}
        for side in sides:
            arm = profile.spec["arms"][side]
            joints = [self.model.joint(j) for j in arm["joints"]]
            if any(int(j.type[0]) not in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE) for j in joints):
                raise ValueError("Expected scalar prismatic/revolute joints")
            if len(joints) != len(arm["fields"]) or not joints:
                raise ValueError(f"{side}: joint and state field lists must correspond")
            if ("tcp_site" in arm) == ("tcp_body" in arm):
                raise ValueError(f"{side}: supply exactly one TCP site or body")
            kind = "site" if "tcp_site" in arm else "body"
            tip = getattr(self.data, kind)(arm[f"tcp_{kind}"])
            self.arms[side] = dict(q=[int(j.qposadr[0]) for j in joints],
                                   fields=[self.field_index(k) for k in arm["fields"]], tip=tip,
                                   offset=rigid(arm.get("T_tcp_in_tip", np.eye(4))),
                                   world_to_frame=np.linalg.inv(rigid(profile.geometry[side]["T_eef_frame_in_scene"])))

    def poses(self, table, states):
        import mujoco

        for state in states:
            for arm in self.arms.values():
                self.data.qpos[arm["q"]] = state[arm["fields"]]
            mujoco.mj_forward(self.model, self.data)
            poses = {}
            for side, arm in self.arms.items():
                tip = np.eye(4)
                tip[:3, :3] = arm["tip"].xmat.reshape(3, 3)
                tip[:3, 3] = arm["tip"].xpos
                poses[side] = arm["world_to_frame"] @ tip @ arm["offset"]
            yield poses


class RecordedFlange(RobotEpisodes):
    """Controller flange poses measured in each arm's output frame."""

    def poses(self, table, states):
        from scipy.spatial.transform import Rotation

        recorded = np.stack(table[self.profile.spec["pose_column"]]).astype(float)
        if not np.isfinite(recorded).all():
            raise ValueError("Non-finite recorded flange pose")
        poses = {}
        for side in self.sides:
            arm = self.profile.spec["arms"][side]
            values = recorded[:, arm["pose_indices"]]
            if values.shape != (len(table), 6):
                raise ValueError("Expected xyz metres and three Euler angles in radians")
            flange = np.tile(np.eye(4), (len(table), 1, 1))
            flange[:, :3, :3] = Rotation.from_euler(arm["euler_order"], values[:, 3:]).as_matrix()
            flange[:, :3, 3] = values[:, :3]
            poses[side] = flange @ rigid(arm["T_tcp_in_tip"])
        for i in range(len(table)):
            yield {side: values[i] for side, values in poses.items()}


def target_reader(profile, info, sides):
    readers = {"joint_fk": RobotFK, "recorded_flange": RecordedFlange}
    return readers[profile.spec.get("backend", "joint_fk")](profile, info, sides)
