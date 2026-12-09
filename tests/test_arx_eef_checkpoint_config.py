import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from training.arx_eef_checkpoint_config import (
    INPUT_CONFIG_NAME, checkpoint_state_input, install_checkpoint_input_config,
)
from deployment.constants import norm_stats_path


class StateInputContractTest(unittest.TestCase):
    def test_task_specific_norm_stats(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            norm = path/'assets/local/cola_1103_e0r20/norm_stats.json'
            norm.parent.mkdir(parents=True)
            norm.write_text('{}')
            self.assertEqual(norm_stats_path(path), norm)
            flat = path/'norm_stats.json'
            flat.write_text('{}')
            self.assertEqual(norm_stats_path(path), flat)

    def test_legacy_default_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.assertFalse(checkpoint_state_input(path))
            self.assertTrue(checkpoint_state_input(path, True))

    def test_saved_state_and_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            file = path / INPUT_CONFIG_NAME
            file.write_text(json.dumps(dict(schema='tate.arx_eef.policy_inputs.v1', discrete_state_input=True)))
            self.assertTrue(checkpoint_state_input(path))
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                checkpoint_state_input(path, False)
            file.write_text(json.dumps(dict(schema='tate.arx_eef.policy_inputs.v1', discrete_state_input='false')))
            with self.assertRaisesRegex(ValueError, 'boolean'):
                checkpoint_state_input(path)

    def test_only_saved_main_rank_checkpoints_get_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            config = SimpleNamespace(checkpoint_dir=Path(directory), save_interval=10, num_train_steps=13,
                                     model=SimpleNamespace(pi05=True, discrete_state_input=True))
            def original(model, optimizer, step, cfg, main, data):
                if main and ((step>0 and step%cfg.save_interval==0) or step==cfg.num_train_steps-1):
                    (cfg.checkpoint_dir/str(step)).mkdir()
                return 'original result'
            trainer = SimpleNamespace(save_checkpoint=original)
            install_checkpoint_input_config(trainer)
            installed = trainer.save_checkpoint
            install_checkpoint_input_config(trainer)
            self.assertIs(trainer.save_checkpoint, installed)
            for step, main in [(1, True), (10, False), (10, True), (12, True)]:
                self.assertEqual(trainer.save_checkpoint(None, None, step, config, main, None), 'original result')
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), ['10', '12'])
            for step in [10, 12]:
                self.assertTrue(checkpoint_state_input(Path(directory)/str(step)))


if __name__=='__main__':
    unittest.main()
