"""Offline state-mode regression tests; no hardware or model weights."""
import dataclasses
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import numpy
from PIL import Image
import policy_server
import server
import checkpoint_config
from checkpoint_config import resolve_state_input

@dataclasses.dataclass(frozen=True)
class Model:
    discrete_state_input: bool=False
    pytorch_compile_mode: str='default'
    max_token_len: int=200
@dataclasses.dataclass(frozen=True)
class Training:
    model: Model=Model()

class StateInputTests(unittest.TestCase):
    def test_both_modes_and_saved_contract(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            self.assertTrue(resolve_state_input(root,'on')['discrete_state_input'])
            self.assertFalse(resolve_state_input(root,'off')['discrete_state_input'])
            (root/'inference_config.json').write_text(json.dumps({'discrete_state_input':True,'max_token_len':240}))
            self.assertEqual(resolve_state_input(root,'on')['max_token_len'],240)
            with self.assertRaises(ValueError):resolve_state_input(root,'off')

    def test_policy_input_json_agrees_with_metadata_and_cannot_override_it(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'metadata.pt').touch()
            p=root/'policy_input_config.json'
            p.write_text(json.dumps({'schema':'tate.arx_eef.policy_inputs.v1','model':'pi05','discrete_state_input':True}))
            model={'pi05':True,'discrete_state_input':True,'max_token_len':200,'action_dim':32,'action_horizon':50}
            with patch.object(checkpoint_config,'load_metadata_model',return_value=model):
                actual=resolve_state_input(root,'on')
                self.assertEqual(actual['max_token_len'],200)
                self.assertIn('policy_input_config.json',actual['source'])
                p.write_text(json.dumps({'schema':'tate.arx_eef.policy_inputs.v1','discrete_state_input':False}))
                with self.assertRaisesRegex(ValueError,'Conflicting'):resolve_state_input(root)

    def test_loader_applies_mode_before_creating_policy(self):
        class Captured(Exception):pass
        for mode in ('on','off'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as d:
                root=Path(d);(root/'asset_manifest.json').write_text('{}');config={'state_input':mode,'asset_id':'local/test','name':'test',
                                     'prompt':'test','policy_port':8021}
                creator=Mock(side_effect=Captured)
                modules={'openpi.policies':SimpleNamespace(policy_config=SimpleNamespace(create_trained_policy=creator)),
                         'openpi.shared':SimpleNamespace(normalize=Mock()),
                         'training.arx_eef_config':SimpleNamespace(build_config=Mock(return_value=Training()))}
                with patch.dict('sys.modules',modules),patch('sys.argv',['policy_server.py','--state-input',mode]), \
                     patch.object(policy_server,'read_config',return_value=config), \
                     patch.object(policy_server,'checkpoint_status',return_value={'ready':True,'full_hash_verified':True}), \
                     patch.object(policy_server,'checkpoint_root',return_value=root), \
                     patch.object(policy_server,'norm_path',return_value=root/'norm_stats.json'):
                    with self.assertRaises(Captured):policy_server.main()
                loaded=creator.call_args.args[0].model
                self.assertEqual(loaded.discrete_state_input,mode=='on')
                self.assertIsNone(loaded.pytorch_compile_mode)

    def test_console_passes_explicit_mode_and_reports_loaded_mode(self):
        for mode in ('on','off'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as d, \
                 patch.object(server,'ROOT',Path(d)),patch.object(server,'read_config',return_value={'model_python':'python','state_input':'on'}):
                m=server.Manager()
                with patch.object(m,'spawn',return_value=Mock()) as spawn:
                    m.action('load',{'state_input':mode})
                self.assertEqual(spawn.call_args.args[0][-2:],['--state-input',mode])
                m.policy_ready=True
                with patch.object(server,'checkpoint_status',return_value={}):
                    self.assertEqual(m.snapshot()['state_input'],mode)

if __name__=='__main__':unittest.main()
