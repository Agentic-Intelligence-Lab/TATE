"""Grasp barrier timing, interruption and chunk control, using fake robots."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from deployment import grasp_wait as gw
from deployment import robot_runner as r


class Clock:
    def __init__(self):
        self.now = 0.0
        self.on_sleep = lambda: None

    def sleep(self, seconds):
        self.now += seconds
        self.on_sleep()


class GraspWaitTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.time_patch = patch.object(gw.time, "monotonic", side_effect=lambda: self.clock.now)
        self.sleep_patch = patch.object(gw.time, "sleep", side_effect=self.clock.sleep)
        self.time_patch.start()
        self.sleep_patch.start()
        self.addCleanup(self.time_patch.stop)
        self.addCleanup(self.sleep_patch.stop)
        self.arm = Mock(fault=None)
        self.feedback = np.asarray([.1, .2, .3, 0, 0, 0, r.GRIPPER_OPEN_RAW])
        self.arm.get_joint_positions.side_effect = lambda: self.feedback.copy()
        self.joints = []
        self.arm.set_joint_positions.side_effect = lambda q, **kw: self.joints.append((self.clock.now, np.array(q).copy())) or True
        self.wait = gw.GraspWait(True, .5, False)
        self.target = np.ones(6)

    def step(self, closed=True, cancel=lambda: False):
        gripper = r.GRIPPER_CLOSED_RAW if closed else r.GRIPPER_OPEN_RAW
        with patch.object(r, "guarded_target", return_value=(self.target, gripper, None)):
            return r.execute_single_step(self.arm, None, None, self.feedback.copy(), None, None, None,
                                         .5, 0, should_cancel=cancel, grasp_wait=self.wait)

    def test_close_holds_before_motion_then_continues(self):
        self.assertTrue(self.step())
        self.assertAlmostEqual(self.clock.now, .5)
        for _, joints in self.joints[:-1]:
            np.testing.assert_array_equal(joints, self.feedback[:6])
        self.assertGreaterEqual(self.joints[-1][0], .5)
        np.testing.assert_array_equal(self.joints[-1][1], self.target)
        self.assertFalse(self.wait.replan_requested)

    def test_disabled_keeps_original_timing(self):
        self.wait.enabled = False
        self.assertTrue(self.step())
        self.assertEqual(self.clock.now, 0)
        self.assertEqual(len(self.joints), 1)

    def test_only_open_to_close_retriggers_across_chunks(self):
        self.step()
        self.step()
        self.assertAlmostEqual(self.clock.now, .5)
        self.step(closed=False)
        self.step(closed=True)
        self.assertAlmostEqual(self.clock.now, 1.0)

    def test_already_closed_at_start_does_not_wait(self):
        self.feedback[6] = r.GRIPPER_CLOSED_RAW
        self.step()
        self.assertEqual(self.clock.now, 0)

    def test_replan_closes_without_sending_lifting_target(self):
        self.wait.replan = True
        self.assertFalse(self.step())
        self.assertTrue(self.wait.replan_requested)
        for _, joints in self.joints:
            np.testing.assert_array_equal(joints, self.feedback[:6])
        self.assertTrue(self.step())
        self.assertAlmostEqual(self.clock.now, .5)

    def test_cancel_interrupts_wait_without_sending_motion_target(self):
        self.assertFalse(self.step(cancel=lambda: self.clock.now >= .1))
        self.assertLess(self.clock.now, .5)
        self.assertFalse(self.wait.replan_requested)
        for _, joints in self.joints:
            np.testing.assert_array_equal(joints, self.feedback[:6])

    def test_fault_during_wait_prevents_motion(self):
        self.clock.on_sleep = lambda: setattr(self.arm, "fault", "undervoltage")
        with self.assertRaisesRegex(RuntimeError, "fault"):
            self.step()
        self.assertLess(self.clock.now, .5)
        for _, joints in self.joints:
            np.testing.assert_array_equal(joints, self.feedback[:6])

    def test_resume_after_interrupted_wait_completes_a_new_wait(self):
        self.assertFalse(self.step(cancel=lambda: self.clock.now >= .1))
        interrupted_at = self.clock.now
        self.assertTrue(self.step())
        self.assertAlmostEqual(self.clock.now - interrupted_at, .5)

    def test_hold_reference_never_tracks_encoder_drift(self):
        initial = self.feedback[:6].copy()
        self.clock.on_sleep = lambda: self.feedback.__setitem__(0, self.feedback[0] + .01)
        self.step()
        for _, joints in self.joints[:-1]:
            np.testing.assert_array_equal(joints, initial)

    def test_rejected_ik_does_not_close_or_wait(self):
        with patch.object(r, "guarded_target", side_effect=r.IKUnsolved("bad IK")):
            self.assertFalse(r.execute_single_step(self.arm, None, None, self.feedback, None, None,
                                                  None, .5, 0, grasp_wait=self.wait))
        self.arm.set_gripper_pos.assert_not_called()
        self.assertEqual(self.clock.now, 0)

    def test_wait_command_failure_is_not_ignored(self):
        self.arm.set_gripper_pos.return_value = False
        with self.assertRaisesRegex(RuntimeError, "close command failed"):
            self.step()
        self.assertEqual(self.clock.now, 0)

    def test_bimanual_wait_holds_both_arms_before_target(self):
        other = Mock(fault=None)
        other.get_joint_positions.return_value = self.feedback.copy()
        targets = {side: (self.target, r.GRIPPER_CLOSED_RAW) for side in ("left", "right")}
        arms = {"left": self.arm, "right": other}
        feedback = {side: self.feedback.copy() for side in arms}
        with patch.object(r, "guarded_bimanual_targets", return_value=targets):
            self.assertTrue(r.execute_bimanual_step(arms, None, None, feedback, None, None, None,
                                                   .5, 0, grasp_wait=self.wait))
        self.assertAlmostEqual(self.clock.now, .5)
        for call in other.set_joint_positions.call_args_list[:-1]:
            np.testing.assert_array_equal(call.args[0], feedback["right"][:6])
        np.testing.assert_array_equal(other.set_joint_positions.call_args.args[0], self.target)

    def test_chunk_is_reused_by_default_and_discarded_only_on_request(self):
        for replan, expected_calls in ((False, 1), (True, 2)):
            with self.subTest(replan=replan):
                control = r.BimanualControl()
                arms = {s: Mock(fault=None) for s in ("left", "right")}
                for arm in arms.values():
                    arm.get_joint_positions.return_value = self.feedback.copy()
                args = SimpleNamespace(fps=30, n_action_steps=2, gripper_threshold=.5,
                    prompt="test", start_pose=False, tcp_offset_m=None, max_runtime_seconds=5,
                    max_policy_latency=5, policy_url="unused", left_can="can1", right_can="can3",
                    grasp_wait=True, grasp_wait_seconds=.05, grasp_wait_replan=replan)
                rig = Mock()
                rig.status.return_value = {s: {"online": True} for s in r.CAMERA_SERIALS}
                sdk = Mock()
                sdk.forward_kinematics.return_value = np.zeros(6)
                targets = {s: (self.target, r.GRIPPER_CLOSED_RAW) for s in arms}
                sent = []
                def send(*_):
                    sent.append(True)
                    if len(sent) == 2:
                        control.shutdown = True
                with patch.object(r, "prepare_bimanual", return_value=True), \
                     patch.object(r, "read_bimanual_observation", return_value=({}, {}, {})), \
                     patch.object(r, "infer", return_value=(np.zeros((50, 16)), .01)) as infer, \
                     patch.object(r, "guarded_bimanual_targets", return_value=targets), \
                     patch.object(r, "send_bimanual_targets", side_effect=send):
                    r.run_bimanual(args, sdk, Mock(side_effect=list(arms.values())), Mock(return_value=rig), control)
                self.assertEqual(infer.call_count, expected_calls)

    def test_resume_defaults_and_validation(self):
        config = dict(fps=20, n_action_steps=25, gripper_threshold=.5,
                      tcp_offset_m=[.15, 0, 0], start_pose=False, prompt="test")
        self.assertEqual(r.parse_resume_config("RESUME " + json.dumps(config))[7:10], (False, False, .5))
        config.update(grasp_wait=True, grasp_wait_replan=False, grasp_wait_seconds=.8)
        self.assertEqual(r.parse_resume_config("RESUME " + json.dumps(config))[7:10], (True, False, .8))
        for invalid in (0, -1, 6, float("nan")):
            config["grasp_wait_seconds"] = invalid
            with self.assertRaises(ValueError):
                r.parse_resume_config("RESUME " + json.dumps(config))

    def test_console_resume_serializes_wait_options(self):
        from deployment import control_ui as ui

        manager = ui.ProcessManager()
        if manager._log_file is not None:
            self.addCleanup(manager._log_file.close)
        manager.mode = "holding"
        manager.process = Mock()
        manager.process.poll.return_value = None
        manager.master_fd = 123
        manager.active_arm_mode = "single"
        with patch.object(manager, "_robot_pid", return_value=42), patch.object(ui.os, "write") as write:
            self.assertTrue(manager.resume(fps=20, n_action_steps=25, gripper_threshold=.5,
                tcp_offset_m=(.15, 0, 0), start_pose=False, prompt="test", arm_mode="single",
                grasp_wait=True, grasp_wait_replan=True, grasp_wait_seconds=.8))
        parsed = r.parse_resume_config(write.call_args.args[1].decode().strip())
        self.assertEqual(parsed[7:10], (True, True, .8))

    def test_console_new_session_sets_wait_flags_and_defaults_to_continue(self):
        from deployment import control_ui as ui
        from pathlib import Path

        with patch.object(ui, "authorize"), patch.object(ui, "selected_checkpoint", return_value=Path("/tmp/model")), \
             patch.object(ui, "checkpoint_status", return_value={"ready": True}), \
             patch.object(ui, "POLICY_PYTHON", Mock(is_file=lambda: True)), \
             patch.object(ui, "POLICY_READY_MARKER", Mock(is_file=lambda: True)), \
             patch.object(ui, "manager") as manager:
            manager.policy_snapshot.return_value = {"policy_loaded": True}
            manager.resume.return_value = False
            ui.start(ui.StartRequest(mode="execute", grasp_wait=True, grasp_wait_seconds=.8), "test")
            command = manager.launch.call_args.args[0]
            self.assertIn("--grasp-wait", command)
            self.assertNotIn("--grasp-wait-replan", command)
            self.assertEqual(command[command.index("--grasp-wait-seconds") + 1], "0.8")


if __name__ == "__main__":
    unittest.main()
