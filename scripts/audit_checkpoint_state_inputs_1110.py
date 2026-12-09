"""Inventory saved state-input switches without loading model weights."""
import json
import sys
import time
from pathlib import Path

ROOT = Path('/mnt/data/xule/TATE')
sys.path.insert(0, str(ROOT))
import training.arx_eef_config  # Modules required to decode trusted local metadata.
import torch

OUT = ROOT/'outputs/state_input_audit_1110'
OUT.mkdir(parents=True, exist_ok=True)


def save(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def main():
    base = ROOT/'outputs/openpi_checkpoints'
    experiments = sorted(set(base.glob('*/arx_eef/*')) | set(base.glob('arx_eef/*')))
    reports, errors = [], []
    for experiment in experiments:
        if not experiment.is_dir():
            continue
        steps = sorted((p for p in experiment.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p:int(p.name))
        snapshots = []
        for checkpoint in steps:
            path = checkpoint/'metadata.pt'
            if not path.exists():
                errors.append(dict(checkpoint=str(checkpoint), error='metadata.pt missing'))
                continue
            try:
                metadata = torch.load(path, map_location='cpu', weights_only=False)
                config = metadata['config']
                model = config['model']
                pi05 = model.get('pi05')
                discrete = model.get('discrete_state_input')
                snapshots.append(dict(checkpoint=str(checkpoint), step=metadata['global_step'],
                    pi05=pi05, discrete_state_input=discrete,
                    state_input_disabled=pi05 is True and discrete is False,
                    repo_id=config.get('data', {}).get('repo_id'),
                    state_dropout_probability=config.get('data', {}).get('state_dropout_probability')))
            except Exception as exc:
                errors.append(dict(checkpoint=str(checkpoint), error=repr(exc)))
        if snapshots:
            reports.append(dict(experiment=experiment.name, root=str(experiment.parent),
                                 snapshots=snapshots, latest=snapshots[-1],
                                 all_saved_snapshots_state_disabled=all(s['state_input_disabled'] for s in snapshots)))
        if len(reports)%20==0:
            save('checkpoints.json', reports)
            print('AUDITED', len(reports), 'experiments', flush=True)
    save('checkpoints.json', reports)
    save('errors.json', errors)
    groups = {}
    prefixes = ['cube_1103', 'bowl_1103', 'hanging_1103', 'drawer_1103', 'cola_1103',
                'cube_1105', 'cube_1106', 'bowl_1106', 'hanging_1106', 'piper_cube_1106']
    for prefix in prefixes:
        selected = [r for r in reports if r['root'].endswith('/1103/arx_eef') and r['experiment'].startswith(prefix+'_')]
        groups[prefix] = dict(experiments=len(selected), snapshots=sum(len(r['snapshots']) for r in selected),
                             all_state_disabled=bool(selected) and all(r['all_saved_snapshots_state_disabled'] for r in selected),
                             experiment_names=[r['experiment'] for r in selected])
    summary = dict(state='complete', experiments=len(reports), snapshots=sum(len(r['snapshots']) for r in reports),
                   all_latest_state_disabled=all(r['latest']['state_input_disabled'] for r in reports),
                   all_saved_snapshots_state_disabled=all(r['all_saved_snapshots_state_disabled'] for r in reports),
                   errors=len(errors), groups=groups, finished_at=time.time())
    save('summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__=='__main__':
    main()
