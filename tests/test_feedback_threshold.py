import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from deployment import robot_runner as r
from deployment.eef_math import gripper_feedback_state
from deployment.grasp_wait import GraspWait


class FeedbackThresholdTests(unittest.TestCase):
    def test_exporter_float32_boundary_rules(self):
        for threshold in (-1.65, -2.6):
            boundary = np.float32(threshold)
            for raw, gt, gte in ((np.nextafter(boundary, np.float32(-np.inf)), 0, 0),
                                 (boundary, 0, 1),
                                 (np.nextafter(boundary, np.float32(np.inf)), 1, 1)):
                self.assertEqual(gripper_feedback_state(float(raw), threshold, "gt"), gt)
                self.assertEqual(gripper_feedback_state(float(raw), threshold, "gte"), gte)

    def test_single_and_dual_observations_use_selected_feedback_semantics(self):
        arm = Mock()
        arm.get_joint_positions.return_value = np.asarray([0, 0, 0, 0, 0, 0, -2.0])
        sdk = Mock()
        sdk.forward_kinematics.return_value = np.zeros(6)
        with patch.object(r, "read_camera_frames"), patch.object(r, "encode_camera_frames", return_value={}):
            for threshold, expected in ((-2.6, 1), (-1.65, 0)):
                options = dict(gripper_feedback_threshold=threshold, gripper_feedback_comparison="gt")
                single = r.read_observation(arm, Mock(), sdk, np.zeros(3), "test", **options)[0]["state"]
                dual = r.read_bimanual_observation({"left": arm, "right": arm}, Mock(), sdk, np.zeros(3), "test", **options)[0]["state"]
                self.assertEqual(single[15], expected)
                np.testing.assert_array_equal(single[:8], [0, 0, 0, 0, 0, 0, 1, 0])
                self.assertEqual(dual[7], expected)
                self.assertEqual(dual[15], expected)

    def test_grasp_wait_initial_state_uses_same_threshold(self):
        feedback = {"right": np.asarray([0, 0, 0, 0, 0, 0, -2.0])}
        targets = {"right": (np.zeros(6), r.GRIPPER_CLOSED_RAW)}
        for threshold, must_wait in ((-2.6, False), (-1.65, True)):
            wait = GraspWait.from_args(SimpleNamespace(grasp_wait=True, grasp_wait_seconds=.05,
                gripper_feedback_threshold=threshold, gripper_feedback_comparison="gt"))
            with patch.object(wait, "hold") as hold:
                self.assertTrue(wait.before_step({"right": Mock()}, targets, feedback, lambda: False))
                self.assertEqual(hold.called, must_wait)

    def test_resume_preserves_threshold_and_comparison(self):
        config = dict(fps=20, n_action_steps=25, gripper_threshold=.5,
                      tcp_offset_m=[.15, 0, 0], start_pose=False, prompt="test")
        self.assertEqual(r.parse_resume_config("RESUME " + json.dumps(config))[10:], (-2.6, "gte"))
        config.update(gripper_feedback_threshold=-1.65, gripper_feedback_comparison="gt")
        self.assertEqual(r.parse_resume_config("RESUME " + json.dumps(config))[10:], (-1.65, "gt"))
        for value in (float("nan"), float("inf")):
            config["gripper_feedback_threshold"] = value
            with self.assertRaises(ValueError):
                r.parse_resume_config("RESUME " + json.dumps(config))

    def test_console_forwards_feedback_settings(self):
        from deployment import control_ui as ui
        with patch.object(ui, "authorize"), patch.object(ui, "selected_checkpoint", return_value=Path("/tmp/model")), \
             patch.object(ui, "checkpoint_status", return_value={"ready": True}), \
             patch.object(ui, "POLICY_PYTHON", Mock(is_file=lambda: True)), \
             patch.object(ui, "POLICY_READY_MARKER", Mock(is_file=lambda: True)), \
             patch.object(ui, "manager") as manager:
            manager.policy_snapshot.return_value = {"policy_loaded": True}
            manager.resume.return_value = False
            ui.start(ui.StartRequest(mode="execute", gripper_feedback_threshold=-1.65,
                                    gripper_feedback_comparison="gt"), "test")
            command = manager.launch.call_args.args[0]
            self.assertEqual(command[command.index("--gripper-feedback-threshold")+1], "-1.65")
            self.assertEqual(command[command.index("--gripper-feedback-comparison")+1], "gt")
            self.assertEqual(manager.resume.call_args.kwargs["gripper_feedback_threshold"], -1.65)


if __name__ == "__main__":
    unittest.main()
