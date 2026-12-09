"""Inference view selection, without cameras, model loading or robot commands."""
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from deployment import robot_runner as runner
from deployment.serve_policy import decode_observation


class InferenceViewsTests(unittest.TestCase):
    def observation(self, dual=False, head_only=False, missing_wrist=False):
        frame = SimpleNamespace(received_ns=time.monotonic_ns(),
                                bgr=np.full((48, 64, 3), 120, dtype=np.uint8))
        rig = Mock()
        rig.frame.side_effect = lambda role: None if missing_wrist and role != "head" else frame
        arm = Mock()
        arm.get_joint_positions.return_value = np.zeros(7)
        sdk = Mock()
        sdk.forward_kinematics.return_value = np.zeros(6)
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "PREVIEW_DIR", Path(tmp)):
            if dual:
                result = runner.read_bimanual_observation(
                    {"left": arm, "right": arm}, rig, sdk, np.zeros(3), "test", head_only)
            else:
                result = runner.read_observation(arm, rig, sdk, np.zeros(3), "test", head_only)
        return result[0], rig

    def test_head_only_never_reads_wrists_and_policy_receives_black_masked_views(self):
        for dual in (False, True):
            with self.subTest(dual=dual):
                payload, rig = self.observation(dual, head_only=True, missing_wrist=True)
                self.assertEqual(payload["image_mask"], [True, False, False])
                rig.frame.assert_called_once_with("head")
                observation = decode_observation(payload)
                self.assertTrue(observation["images"]["cam_high"].any())
                for role in ("cam_left_wrist", "cam_right_wrist"):
                    self.assertFalse(observation["images"][role].any())
                self.assertEqual(observation["state"].shape, (16,))

    def test_default_preserves_three_real_views(self):
        for dual in (False, True):
            with self.subTest(dual=dual):
                payload, rig = self.observation(dual)
                self.assertEqual(payload["image_mask"], [True, True, True])
                self.assertEqual(rig.frame.call_count, 3)
                for image in decode_observation(payload)["images"].values():
                    self.assertTrue(image.any())

    def test_three_view_mode_still_requires_wrists(self):
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            self.observation(missing_wrist=True)

    def test_head_freshness_watchdog_is_preserved(self):
        rig = Mock()
        rig.frame.return_value = SimpleNamespace(received_ns=time.monotonic_ns() - 300_000_000)
        with self.assertRaisesRegex(RuntimeError, "older than"):
            runner.read_camera_frames(rig, head_only=True)

    def test_resume_can_switch_both_directions_and_accepts_legacy_config(self):
        config = dict(fps=20, n_action_steps=25, gripper_threshold=.5,
                      tcp_offset_m=[.15, 0, 0], start_pose=False, prompt="test")
        self.assertFalse(runner.parse_resume_config("RESUME " + json.dumps(config))[6])
        for value in (True, False):
            config["head_only"] = value
            self.assertEqual(runner.parse_resume_config("RESUME " + json.dumps(config))[6], value)
        config["head_only"] = "false"
        with self.assertRaisesRegex(ValueError, "head_only must be boolean"):
            runner.parse_resume_config("RESUME " + json.dumps(config))

    def test_console_passes_view_selection_to_new_session_and_resume(self):
        from deployment import control_ui as ui

        with patch.object(ui, "authorize"), patch.object(ui, "selected_checkpoint", return_value=Path("/tmp/model")), \
             patch.object(ui, "checkpoint_status", return_value={"ready": True}), \
             patch.object(ui, "POLICY_PYTHON", Mock(is_file=lambda: True)), \
             patch.object(ui, "POLICY_READY_MARKER", Mock(is_file=lambda: True)), \
             patch.object(ui, "manager") as manager:
            manager.policy_snapshot.return_value = {"policy_loaded": True}
            manager.resume.return_value = False
            ui.start(ui.StartRequest(mode="execute", head_only=True), "test")
            self.assertIn("--head-only", manager.launch.call_args.args[0])
            self.assertTrue(manager.resume.call_args.kwargs["head_only"])
            ui.start(ui.StartRequest(mode="execute"), "test")
            self.assertNotIn("--head-only", manager.launch.call_args.args[0])
            self.assertFalse(manager.resume.call_args.kwargs["head_only"])


if __name__ == "__main__":
    unittest.main()
