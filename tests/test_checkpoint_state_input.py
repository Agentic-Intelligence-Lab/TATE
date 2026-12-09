"""Checkpoint contracts and loading configuration; no GPU or robot use."""
import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from deployment.checkpoint_config import resolve_state_input
from deployment.eef_math import CANONICAL_LEFT, model_state


@dataclasses.dataclass
class ModelConfig:
    discrete_state_input: bool = False
    pytorch_compile_mode: str | None = "default"
    max_token_len: int = 200


@dataclasses.dataclass
class TrainConfig:
    model: ModelConfig


class CheckpointStateInputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def save(self, enabled, **extra):
        (self.root / "inference_config.json").write_text(json.dumps(
            dict(discrete_state_input=enabled, **extra)))

    def test_legacy_auto_and_explicit_modes(self):
        self.assertFalse(resolve_state_input(self.root)["discrete_state_input"])
        self.assertTrue(resolve_state_input(self.root, "on")["discrete_state_input"])
        self.assertFalse(resolve_state_input(self.root, "off")["discrete_state_input"])

    def test_saved_state_contract_and_token_length(self):
        for enabled in (True, False):
            self.save(enabled, max_token_len=240)
            result = resolve_state_input(self.root)
            self.assertEqual(result["discrete_state_input"], enabled)
            self.assertEqual(result["max_token_len"], 240)
            with self.assertRaisesRegex(ValueError, "conflicts"):
                resolve_state_input(self.root, "off" if enabled else "on")

    def test_metadata_snapshot_is_recognized(self):
        (self.root / "metadata.pt").touch()
        torch = Mock()
        torch.load.return_value = {"config": {"model": {"pi05": True, "discrete_state_input": True}}}
        with patch.dict("sys.modules", {"torch": torch}):
            self.assertTrue(resolve_state_input(self.root)["discrete_state_input"])

    def test_bad_configuration_does_not_silently_disable_state(self):
        for value in ("true", 1, None):
            self.save(value)
            with self.assertRaises(ValueError):
                resolve_state_input(self.root)
        self.save(True, pi05=False)
        with self.assertRaises(ValueError):
            resolve_state_input(self.root)

    def test_single_arm_remains_16d_with_fixed_left_placeholder(self):
        for right in (np.arange(8), np.arange(8) + .25):
            state = model_state(right)
            self.assertEqual(state.shape, (16,))
            np.testing.assert_array_equal(state[:8], CANONICAL_LEFT)
            np.testing.assert_array_equal(state[8:], right)
        np.testing.assert_array_equal(CANONICAL_LEFT, [0, 0, 0, 0, 0, 0, 1, 0])

    def test_policy_loader_applies_training_contract_before_creation(self):
        from deployment import serve_policy as serve

        self.save(True, max_token_len=240)
        policy_config = Mock()
        normalize = Mock()
        build = Mock(return_value=TrainConfig(ModelConfig()))
        modules = {
            "torch": Mock(),
            "openpi.policies": SimpleNamespace(policy_config=policy_config),
            "openpi.shared": SimpleNamespace(normalize=normalize),
            "training.arx_eef_config": SimpleNamespace(build_config=build),
        }
        with patch.dict("sys.modules", modules), patch.object(serve, "CHECKPOINT_DIR", self.root), \
             patch.object(serve, "verify_checkpoint_files"):
            serve.load_policy("cpu", 10)
        model = policy_config.create_trained_policy.call_args.args[0].model
        self.assertTrue(model.discrete_state_input)
        self.assertEqual(model.max_token_len, 240)
        self.assertIsNone(model.pytorch_compile_mode)

    def test_bimanual_observation_keeps_both_measured_states(self):
        from deployment import robot_runner as runner

        left = np.asarray([.01, .02, .03, 0, 0, 0, -3.4])
        right = np.asarray([.04, .05, .06, 0, 0, 0, .1])
        arms = {"left": Mock(), "right": Mock()}
        arms["left"].get_joint_positions.return_value = left
        arms["right"].get_joint_positions.return_value = right
        sdk = Mock()
        sdk.forward_kinematics.side_effect = lambda joints, type: joints
        offset = np.asarray([.15, 0, 0])
        with patch.object(runner, "read_camera_frames"), patch.object(runner, "encode_camera_frames", return_value={}):
            observation, _, _ = runner.read_bimanual_observation(arms, Mock(), sdk, offset, "test")
        for start, measured in ((0, left), (8, right)):
            expected = runner.flange_to_tcp_state(measured[:6], measured[6], tcp_offset_m=offset)
            np.testing.assert_array_equal(observation["state"][start:start+8], expected)

    def test_policy_cache_distinguishes_modes_and_config_changes(self):
        from deployment.control_ui import model_fingerprint

        (self.root / "model.safetensors").write_bytes(b"fake weights")
        self.assertNotEqual(model_fingerprint(self.root, "on"), model_fingerprint(self.root, "off"))
        old = model_fingerprint(self.root)
        self.save(True)
        self.assertNotEqual(old, model_fingerprint(self.root))

    def test_console_passes_state_mode_to_policy_subprocess(self):
        from deployment import control_ui as ui

        (self.root / "model.safetensors").write_bytes(b"fake weights")
        manager = ui.ProcessManager()
        if manager._log_file is not None:
            self.addCleanup(manager._log_file.close)
        with patch.object(manager, "hold_for_policy_switch"), \
             patch.object(manager, "_stop_policy_locked"), \
             patch.object(ui.subprocess, "Popen") as popen, \
             patch.object(ui.threading, "Thread"):
            manager.ensure_policy(self.root, "on")
        self.assertEqual(popen.call_args.kwargs["env"]["TATE_STATE_INPUT"], "on")
        self.assertTrue(manager.policy_snapshot(self.root, "on")["policy_state"] == "loading")
        self.assertFalse(manager.policy_snapshot(self.root, "off")["policy_loaded"])


if __name__ == "__main__":
    unittest.main()
