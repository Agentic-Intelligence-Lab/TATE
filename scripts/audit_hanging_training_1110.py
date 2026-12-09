"""Extract local checkpoint configuration and normalization provenance (no training)."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path('/mnt/data/xule/TATE')
sys.path.insert(0, str(ROOT))
import training.arx_eef_config  # Register OpenPI modules used by metadata.
import numpy as np
import torch
import yaml
import pyarrow.parquet as pq

OUT = ROOT/'outputs/hanging_1106_diagnosis_1110'
OUT.mkdir(parents=True, exist_ok=True)


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    reports = []
    for directory in sorted((ROOT/'outputs/openpi_checkpoints/1103/arx_eef').iterdir()):
        if not directory.name.startswith(('hanging_1106_', 'hanging_1103_', 'cube_1106_e0r100', 'bowl_1106_e0r100')):
            continue
        steps = sorted(int(p.name) for p in directory.iterdir() if p.is_dir() and p.name.isdigit())
        if not steps:
            continue
        ckpt = directory/str(steps[-1])
        meta = torch.load(ckpt/'metadata.pt', map_location='cpu', weights_only=False)
        config = meta['config']
        report = dict(experiment=directory.name, checkpoint=str(ckpt), steps=steps,
                      global_step=meta['global_step'], timestamp=meta['timestamp'], config=clean(config))
        run_id_file = directory/'wandb_id.txt'
        if run_id_file.exists():
            run_id = run_id_file.read_text().strip()
            candidates = []
            for base in [ROOT/'wandb', ROOT/'wandb/wandb', ROOT/'thirdparty/openpi/wandb']:
                candidates.extend(base.glob(f'run-*-{run_id}/files'))
            report['wandb_id'] = run_id
            report['wandb_paths'] = [str(p) for p in candidates]
            for files in candidates:
                if (files/'wandb-summary.json').exists():
                    report['wandb_summary'] = json.loads((files/'wandb-summary.json').read_text())
                if (files/'wandb-metadata.json').exists():
                    metadata = json.loads((files/'wandb-metadata.json').read_text())
                    report['training_args'] = metadata.get('args')
                    report['training_program'] = metadata.get('program')
                if (files/'output.log').exists():
                    report['log_tail'] = (files/'output.log').read_text(errors='replace').splitlines()[-25:]
        assets = list((ckpt/'assets').rglob('norm_stats.json'))
        report['checkpoint_norm_stats'] = [str(p) for p in assets]
        repo_id = config['data']['repo_id']
        dataset = ROOT/'outputs/lerobot'/repo_id
        if (dataset/'meta/info.json').exists():
            info = json.loads((dataset/'meta/info.json').read_text())
            report['dataset'] = str(dataset)
            report['effective_dataset_passes'] = (meta['global_step']+1)*config['batch_size']/info['total_frames']
            report['action_mask'] = info.get('arx_eef', {}).get('default_action_mask')
            states = np.concatenate([np.asarray(pq.read_table(p, columns=['observation.state'])['observation.state'].to_pylist(), np.float32) for p in sorted((dataset/'data').rglob('*.parquet'))])
            for path in assets:
                data = json.loads(path.read_text())
                stats = data.get('norm_stats', data)
                norm = stats['state']
                report['norm_state_mean_max_error'] = float(np.max(abs(states.mean(axis=0)-norm['mean'])))
                report['norm_state_std_max_error'] = float(np.max(abs(states.std(axis=0)-norm['std'])))
                report['norm_state_mean'] = norm['mean']
                report['norm_action_mean'] = stats['actions']['mean']
                report['norm_action_q01'] = stats['actions']['q01']
                report['norm_action_q99'] = stats['actions']['q99']
                report['norm_stats_sha256'] = sha(path)
                asset_root = Path(config['assets_base_dir'])/config['name']/repo_id/'norm_stats.json'
                report['current_assets_path'] = str(asset_root)
                report['checkpoint_matches_current_assets'] = asset_root.exists() and sha(path)==sha(asset_root)
        reports.append(report)
        (OUT/'training_audit.json').write_text(json.dumps(reports, indent=2, allow_nan=False)+'\n')
        print('CHECKPOINT', directory.name, meta['global_step'], report.get('effective_dataset_passes'), flush=True)
    print('TRAINING_AUDIT_COMPLETE', len(reports), flush=True)


if __name__ == '__main__':
    main()
