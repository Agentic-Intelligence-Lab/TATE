"""Verify both arm states reach Pi0.5 prompt tokens, without loading weights."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from training.arx_eef_config import build_config
from training.arx_eef_checkpoint_config import checkpoint_state_input
from openpi.transforms import TokenizePrompt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    checks = []
    for enabled in [False, True]:
        config = build_config(discrete_state_input=enabled, low_mem=False)
        data = config.data.create(config.assets_dirs, config.model)
        tokenize = next(t for t in data.model_transforms.inputs if isinstance(t, TokenizePrompt))
        base = dict(prompt='pick two colas and stack them on the brown box', state=np.zeros(16, np.float32))
        tokens = tokenize(dict(base))['tokenized_prompt']
        results = {}
        for name, index in [('left_xyz', 0), ('left_gripper', 7), ('right_xyz', 8), ('right_gripper', 15)]:
            other = dict(base, state=base['state'].copy())
            other['state'][index] = .8
            different = not np.array_equal(tokens, tokenize(other)['tokenized_prompt'])
            assert different == enabled, (enabled, name, different)
            results[name] = different
        checks.append(dict(discrete_state_input=enabled, token_changes=results))
    # Test the real metadata fallback and prevent accidental state-on resume
    # of a legacy state-off model.
    candidates = sorted((ROOT/'outputs/openpi_checkpoints/1103/arx_eef/cola_1103_r50e50').glob('*/metadata.pt'))
    legacy_checked = False
    if candidates:
        legacy = candidates[-1].parent
        assert not checkpoint_state_input(legacy)
        try:
            checkpoint_state_input(legacy, True)
        except ValueError as exc:
            assert 'mismatch' in str(exc)
        else:
            raise AssertionError('legacy checkpoint state mismatch was not rejected')
        legacy_checked = True
    result = dict(status='passed', checks=checks, legacy_metadata_checked=legacy_checked)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__=='__main__':
    main()
