from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import yaml

from evaluation.loaders import load_real_fk_json
from preprocess.text_scene import describe
from real_data.robot_profile import RobotFK, RobotProfile, target_reader


class ProfileTests(unittest.TestCase):
    def test_urdf_target_offset_and_decreasing_gripper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "arm.urdf").write_text("""<robot name="test"><link name="world"/><link name="tip">
            <inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial></link>
            <joint name="slide" type="prismatic"><parent link="world"/><child link="tip"/><axis xyz="1 0 0"/>
            <limit lower="-1" upper="1" effort="10" velocity="1"/></joint></robot>""")
            target = np.eye(4)
            target[1, 3] = .4
            offset = np.eye(4)
            offset[2, 3] = .145
            (root/"rig.yaml").write_text(yaml.safe_dump(dict(arm_extrinsics=dict(right=dict(
                eef_frame="j_base", T_eef_frame_in_scene=target.tolist())))))
            arm = dict(fields=["q"], joints=["slide"], tcp_body="tip", T_tcp_in_tip=offset.tolist(),
                       gripper=dict(field="g", open=1, closed=0, threshold=.5))
            (root/"robot.yaml").write_text(yaml.safe_dump(dict(id="j", calibration="rig.yaml", model="arm.urdf",
                                                               state_column="state", arms=dict(right=arm))))
            converter = RobotFK(RobotProfile(root/"robot.yaml"), {"features":{"state":{"names":["g","q"]}}}, ["right"])
            pd.DataFrame(dict(state=[[1,.2],[0,.3]],episode_index=[4,4])).to_parquet(root/"ep.parquet")
            converter.convert(root/"ep.parquet",4,30,root/"tcp.json")
            tr = load_real_fk_json(root/"tcp.json")
            self.assertEqual(set(tr.sides), {"right"})
            arm = tr.sides["right"]
            self.assertEqual(arm.frame_name, "j_base")
            np.testing.assert_allclose(arm.position, [[.2,-.4,.145],[.3,-.4,.145]])
            np.testing.assert_array_equal(arm.gripper_binary,[0,1])

    def test_recorded_flange_rotates_tcp_and_handles_threshold(self):
        profile = RobotProfile(Path(__file__).resolve().parents[1] / "cfg/robots/piper.yaml")
        info = {"features": {"observation.state": {"shape": [14]}}}
        reader = target_reader(profile, info, ["left", "right"])
        state = np.zeros(14)
        state[6], state[13] = .055, .054
        pose = np.zeros(12)
        pose[10] = np.pi / 2
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame({"observation.state": [state], "observation.ee_pose": [pose]}).to_parquet(root/"ep.parquet")
            reader.convert(root/"ep.parquet", 0, 30, root/"tcp.json")
            sides = load_real_fk_json(root/"tcp.json").sides
            np.testing.assert_allclose(sides["left"].position, [[0, 0, .145]])
            np.testing.assert_allclose(sides["right"].position, [[.145, 0, 0]], atol=1e-12)
            self.assertEqual(sides["right"].frame_name, "piper_right_base")
            self.assertEqual(sides["left"].gripper_binary[0], 0)
            self.assertEqual(sides["right"].gripper_binary[0], 1)

    def test_box_descriptor(self):
        with tempfile.TemporaryDirectory() as tmp:
            boxes = dict(object=[0,0,20,20], target=[20,20,60,40])
            feature = describe(np.zeros((50,80,3),np.uint8), boxes, Path(tmp)/"preview.jpg")
            np.testing.assert_allclose(feature, [-.75,-1])
