"""Keep the Pi0.5 state-input contract with each portable checkpoint."""
from __future__ import annotations

import functools
import json
from pathlib import Path

INPUT_CONFIG_NAME = 'policy_input_config.json'


def checkpoint_state_input(checkpoint: Path, requested: bool | None = None) -> bool:
    """Resolve a saved setting; legacy checkpoints without metadata use False."""
    checkpoint = Path(checkpoint)
    saved = None
    sidecar = checkpoint / INPUT_CONFIG_NAME
    metadata = checkpoint / 'metadata.pt'
    if sidecar.is_file():
        data = json.loads(sidecar.read_text())
        if data.get('schema') != 'tate.arx_eef.policy_inputs.v1':
            raise ValueError(f'Unrecognized policy input configuration: {sidecar}')
        saved = data['discrete_state_input']
    elif metadata.is_file():
        # metadata.pt is produced by this project's trainer and accompanies
        # the user's own checkpoint. OpenPI config modules must be imported.
        import torch
        model = torch.load(metadata, map_location='cpu', weights_only=False)['config']['model']
        saved = model.get('discrete_state_input')
        if saved is None:
            saved = bool(model.get('pi05', False))
    if saved is not None and type(saved) is not bool:
        raise ValueError(f'discrete_state_input must be boolean in {checkpoint}')
    if requested is not None and saved is not None and requested != saved:
        raise ValueError(f'State-input mismatch: checkpoint uses {saved}, requested {requested}; '
                         'use the same setting as training.')
    return saved if saved is not None else bool(requested)


def install_checkpoint_input_config(trainer) -> None:
    """Add a small JSON contract after OpenPI atomically saves a checkpoint."""
    original = trainer.save_checkpoint
    if getattr(original, '_arx_input_config', False):
        return

    @functools.wraps(original)
    def save(model, optimizer, global_step, config, is_main, data_config):
        result = original(model, optimizer, global_step, config, is_main, data_config)
        should_save = ((global_step > 0 and global_step % config.save_interval == 0)
                       or global_step == config.num_train_steps - 1)
        if is_main and should_save:
            directory = Path(config.checkpoint_dir) / str(global_step)
            payload = dict(schema='tate.arx_eef.policy_inputs.v1',
                           model='pi05' if config.model.pi05 else 'pi0',
                           discrete_state_input=bool(config.model.discrete_state_input))
            target = directory / INPUT_CONFIG_NAME
            temporary = target.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(payload, indent=2)+'\n')
            temporary.replace(target)
        return result

    save._arx_input_config = True
    trainer.save_checkpoint = save
