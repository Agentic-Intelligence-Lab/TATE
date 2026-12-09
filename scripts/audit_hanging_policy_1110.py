"""Stratified teacher-forced grasp diagnostic; never connects to a robot."""
import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path('/mnt/data/xule/TATE')
sys.path.insert(0, str(ROOT))
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.spatial.transform import Rotation
from training.arx_eef_config import build_config
from openpi.policies import policy_config
from openpi.shared import normalize
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

OUT = ROOT/'outputs/hanging_1106_diagnosis_1110'


def first_true(values):
    result = np.flatnonzero(values)
    return int(result[0]) if len(result) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--episodes', type=int, default=6)
    args = ap.parse_args()
    label = args.dataset
    root = ROOT/'outputs/lerobot/local'/label
    manifest = json.loads((root/'dataset_manifest.json').read_text())
    prompt = json.loads((root/'meta/tasks.jsonl').read_text())['task']
    ckroot = ROOT/'outputs/openpi_checkpoints/1103/arx_eef'/label
    step = max(int(p.name) for p in ckroot.iterdir() if p.is_dir() and p.name.isdigit())
    checkpoint = ckroot/str(step)
    config = build_config(repo_id='local/'+label, exp_name=label, low_mem=False,
                          batch_size=1, num_train_steps=1, num_workers=0,
                          assets_base_dir=str(ROOT/'outputs/openpi_assets/1103'))
    config = dataclasses.replace(config, model=dataclasses.replace(config.model, pytorch_compile_mode=None))
    statpath = checkpoint/'assets/local'/label
    print('LOAD', label, checkpoint, flush=True)
    policy = policy_config.create_trained_policy(config, checkpoint, default_prompt=prompt,
              norm_stats=normalize.load(statpath), sample_kwargs={'num_steps': 10}, pytorch_device='cuda:0')
    dataset = LeRobotDataset(repo_id='local/'+label, root=root, video_backend='pyav')
    counts = np.array([rec['source_frames']-1 for rec in manifest['sources']])
    starts = np.r_[0, np.cumsum(counts)]
    selected = [r for r in manifest['sources'] if r['domain']=='real'][:args.episodes]
    results = []
    predictions, targets = [], []
    for rec in selected:
        i = rec['output_episode']
        table = pq.read_table(root/f'data/chunk-000/file-{i:03d}.parquet')
        states = np.asarray(table['observation.state'].to_pylist(), np.float32)
        actions = np.asarray(table['action'].to_pylist(), np.float32)
        close = int(np.flatnonzero(np.diff(states[:, 15]) > 0)[0]+1)
        source = pq.read_table(rec['source_parquet'])
        source_gripper = np.asarray(source['observation.state'].to_pylist())[:, 13]
        for offset in [-12, -6, 0, 6, 18]:
            frame = close+offset
            row = dataset[int(starts[i]+frame)]
            images = {alias: row[f'observation.images.{camera}'].numpy() for camera, alias in [('head', 'cam_high'), ('left', 'cam_left_wrist'), ('right', 'cam_right_wrist')]}
            obs = dict(images=images, state=states[frame].copy(), image_mask=row['policy.image_mask'].numpy(), prompt=prompt)
            # Fixed Gaussian noise, consistent across model variants.
            noise = np.random.default_rng(1110+rec['episode']*1000+offset).normal(size=(50, 32)).astype(np.float32)
            variants = ['recorded']
            if label.startswith('hanging') and abs(offset)<=6 and bool(source_gripper[frame]>=-2.6) != bool(states[frame, 15]):
                variants.append('deployment_gripper_threshold')
            if rec is selected[0] and offset == -6:
                variants.extend(['pose_shift_100mm', 'all_zero_state'])
            base_prediction = None
            for variant in variants:
                obs['state'] = states[frame].copy()
                if variant == 'deployment_gripper_threshold':
                    obs['state'][15] = float(source_gripper[frame]>=-2.6)
                elif variant == 'pose_shift_100mm':
                    obs['state'][8:11] += .1
                elif variant == 'all_zero_state':
                    obs['state'][:] = 0
                pred = policy.infer(obs, noise=noise)['actions']
                if variant == 'recorded':
                    base_prediction = pred.copy()
                truth = actions[np.minimum(np.arange(frame, frame+50), len(actions)-1)]
                pc = first_true(pred[:, 15]>.5)
                tc = first_true(truth[:, 15]>.5)
                # Height relative to native grasp TCP; avoids using a predicted minimum.
                pl = first_true(pred[:, 10] > states[close, 10]+.01)
                tl = first_true(truth[:, 10] > states[close, 10]+.01)
                position = np.linalg.norm(pred[:, 8:11]-truth[:, 8:11], axis=1)*1000
                rotation = np.rad2deg((Rotation.from_quat(pred[:, 11:15]).inv()*Rotation.from_quat(truth[:, 11:15])).magnitude())
                record = dict(source_episode=rec['episode'], output_episode=i, frame=frame,
                    close_offset=offset, variant=variant, observed_gripper=float(obs['state'][15]),
                    prediction_close_index=pc, target_close_index=tc,
                    close_delay_frames=None if pc is None or tc is None else pc-tc,
                    prediction_lift_10mm_index=pl, target_lift_10mm_index=tl,
                    prediction_lift_before_close=pl is not None and (pc is None or pl<pc),
                    target_lift_before_close=tl is not None and (tc is None or tl<tc),
                    first_action_pos_error_mm=float(position[0]), first_action_z_error_mm=float((pred[0,10]-truth[0,10])*1000),
                    first_action_z_change_from_observation_mm=float((pred[0,10]-states[frame,10])*1000),
                    first_action_rot_error_deg=float(rotation[0]),
                    first_action_gripper=float(pred[0,15]), target_first_gripper=float(truth[0,15]),
                    first_12_action_pos_error_mm=float(position[:12].mean()),
                    first_12_action_rot_error_deg=float(rotation[:12].mean()),
                    gripper_accuracy=float(np.mean((pred[:,15]>.5)==(truth[:,15]>.5))),
                    max_prediction_change_from_recorded=float(np.max(abs(pred-base_prediction))))
                predictions.append(pred); targets.append(truth)
                results.append(record)
                (OUT/(label+'_policy.json')).write_text(json.dumps(dict(checkpoint=str(checkpoint),
                      protocol='Teacher-forced training samples, no robot rollout; fixed Gaussian noise, 10 flow steps',
                      results=results), indent=2)+'\n')
                print('PREDICT', label, rec['episode'], offset, variant,
                      'p_mm', round(record['first_action_pos_error_mm'], 1),
                      'grip', round(record['first_action_gripper'], 3),
                      'close_delay', record['close_delay_frames'],
                      'early_lift', record['prediction_lift_before_close'], flush=True)
    np.savez_compressed(OUT/(label+'_policy.npz'), predictions=np.array(predictions), targets=np.array(targets))
    print('POLICY_AUDIT_COMPLETE', label, len(results), time.time(), flush=True)


if __name__ == '__main__':
    main()
