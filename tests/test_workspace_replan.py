"""Workspace rejection and replanning without opening robot hardware."""
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from deployment import robot_runner as r
from deployment.eef_math import WorkspaceViolation, flange_to_tcp_state, tcp_action_to_flange


class EndTest(BaseException):
    """End the simulated run on its second policy request."""


class WorkspaceReplanTests(unittest.TestCase):
    def setUp(self):
        self.valid = np.array([.25, .1, -.05, 0., 0., 0., 1., .9])
        self.current = flange_to_tcp_state(np.zeros(6), -3.4)
        self.arm = Mock(fault=None)
        self.arm.get_joint_positions.return_value = np.zeros(7)
        self.sdk = types.ModuleType("bimanual")
        self.sdk.SingleArm = Mock(return_value=self.arm)
        self.sdk.forward_kinematics = Mock(return_value=np.zeros(6))
        self.sdk.inverse_kinematics = Mock(return_value=np.zeros(6))
        self.rig = Mock()
        self.rig.status.return_value = {role: {"online": True} for role in r.CAMERA_SERIALS}
        self.camera_module = types.ModuleType("arx_data_station.cameras")
        self.camera_module.RealSenseRig = Mock(return_value=self.rig)

    def test_each_workspace_axis_is_a_distinct_rejection(self):
        for axis, values in enumerate(((-.0201, .4501), (-.2001, .4008), (-.2501, .2501))):
            for value in values:
                with self.subTest(axis=axis, value=value):
                    action = self.valid.copy()
                    action[axis] = value
                    with self.assertRaises(WorkspaceViolation):
                        tcp_action_to_flange(action, self.current, r.GuardLimits())

    def test_invalid_quaternion_and_nonfinite_pose_remain_fatal(self):
        for index, value in ((6, .7), (0, np.nan)):
            action = self.valid.copy()
            action[index] = value
            with self.assertRaises(ValueError) as caught:
                tcp_action_to_flange(action, self.current, r.GuardLimits())
            self.assertNotIsInstance(caught.exception, WorkspaceViolation)

    def test_outside_target_never_reaches_ik_or_robot(self):
        action = np.concatenate((self.valid, self.valid))
        action[9] = .4008
        with self.assertRaises(WorkspaceViolation):
            r.execute_single_step(self.arm, self.sdk, action, np.zeros(7), self.current,
                                  r.GuardLimits(), np.array([.15, 0, 0]), .8, 0)
        self.sdk.inverse_kinematics.assert_not_called()
        self.arm.set_joint_positions.assert_not_called()
        self.arm.set_gripper_pos.assert_not_called()

    def run_replan(self, bimanual):
        action = np.concatenate((self.valid, self.valid))
        outside = action.copy()
        outside[9] = .4008
        # The third action must be discarded with the stale chunk.
        actions = np.stack((action, outside, action))
        with patch.object(r, "infer", side_effect=[(actions, .1), EndTest()]) as infer, \
             patch.object(r, "validate_ik_solution"), \
             patch.object(r.time, "sleep"), \
             patch("builtins.print") as output:
            if bimanual:
                control = Mock(shutdown=False, pause=False)
                control.interrupted.return_value = False
                args = SimpleNamespace(tcp_offset_m=[.15, 0, 0], max_runtime_seconds=300,
                                       fps=30, policy_url="unused", max_policy_latency=5,
                                       n_action_steps=50, gripper_threshold=.8, prompt="test",
                                       left_can="can1", right_can="can3")
                observation = ({}, {}, {})
                with patch.object(r, "prepare_bimanual", return_value=True), \
                     patch.object(r, "read_bimanual_observation", return_value=observation) as read, \
                     patch.object(r, "send_bimanual_targets") as send:
                    with self.assertRaises(EndTest):
                        r.run_bimanual(args, self.sdk, self.sdk.SingleArm,
                                       self.camera_module.RealSenseRig, control)
            else:
                modules = {"bimanual": self.sdk,
                           "arx_data_station": types.ModuleType("arx_data_station"),
                           "arx_data_station.cameras": self.camera_module}
                with patch.dict(sys.modules, modules), \
                     patch.dict(r.os.environ, {"TATE_ARM_LOCK_FD": "9"}), \
                     patch.object(r.os, "fstat"), patch.object(r.signal, "signal"), \
                     patch.object(r, "PAYLOAD_URDF", Mock(is_file=Mock(return_value=True))), \
                     patch.object(sys, "argv", ["robot_runner", "--execute"]), \
                     patch.object(r, "read_observation", return_value=({}, np.zeros(7), self.current)) as read, \
                     patch.object(r, "send_target") as send:
                    with self.assertRaises(EndTest):
                        r.main()
            self.assertEqual(infer.call_count, 2)
            self.assertEqual(read.call_count, 2)
            self.assertEqual(send.call_count, 1)
            logs = "\n".join(str(call.args[0]) for call in output.call_args_list)
            self.assertIn("WORKSPACE_SKIPPED step=1", logs)
            self.assertNotIn("CYCLE_REJECTED", logs)
            self.assertNotIn("HOLDING_POSITION", logs)

    def test_single_arm_discards_chunk_and_observes_again(self):
        self.run_replan(bimanual=False)

    def test_bimanual_discards_pair_and_observes_again(self):
        self.run_replan(bimanual=True)


if __name__ == "__main__":
    unittest.main()
