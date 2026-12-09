"""Verify each task's nine recipes through the actual LeRobot policy loader."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from openpi.models import model
from training.arx_eef_policy import ArxEefInputs

ROOT=Path('/mnt/data/xule/TATE');BASE=ROOT/'outputs/piper_tasks_1112'
PROMPTS={'bowl':'pick the yellow bowl and stack it on the pink bowl','hanging':'hang the cup on the shelf','cola':'pick two colas and stack them on the brown box'}
ap=argparse.ArgumentParser();ap.add_argument('--task',required=True,choices=list(PROMPTS));args=ap.parse_args();work=BASE/args.task
summaries=json.loads((work/'datasets_summary.json').read_text());reports=[];transform=ArxEefInputs(model_type=model.ModelType.PI0)
for summary in summaries:
    root=Path(summary['dataset']);info=json.loads((root/'meta/info.json').read_text());sides=info['arx_eef']['active_sides']
    ds=LeRobotDataset(repo_id=root.name,root=root,video_backend='pyav',delta_timestamps={'action':[0.,1/30,2/30]})
    assert len(ds)==summary['frames'] and ds.meta.total_episodes==summary['episodes']
    episodes=[json.loads(line) for line in (root/'meta/episodes.jsonl').read_text().splitlines()]
    indices={0,len(ds)-1};ego=summary['counts']['ego']['episodes']
    if 0<ego<len(episodes):indices.add(sum(r['length'] for r in episodes[:ego]))
    for ep in [0,len(episodes)-1]:indices.add(sum(r['length'] for r in episodes[:ep])+episodes[ep]['length']//2)
    domains=set();mask=[True]*16 if len(sides)==2 else [False]*8+[True]*8
    for index in sorted(indices):
        row=ds[index];domain=int(row['policy.domain'].item());domains.add(domain)
        image_mask=[True,False,False] if domain==0 else [True,True,True]
        assert row['policy.image_mask'].tolist()==image_mask
        assert row['policy.state_mask'].tolist()==mask and row['policy.action_mask'].tolist()==mask
        assert row['task']==PROMPTS[args.task]
        state=row['observation.state'].numpy();action=row['action'].numpy()
        assert state.shape==(16,) and action.shape==(3,16) and np.isfinite(state).all() and np.isfinite(action).all()
        table=pq.read_table(root/f'data/chunk-000/file-{int(row["episode_index"]):03d}.parquet');frame=int(row['frame_index'])
        np.testing.assert_array_equal(state,np.asarray(table['observation.state'][frame].as_py(),np.float32))
        np.testing.assert_array_equal(action[0],np.asarray(table['action'][frame].as_py(),np.float32))
        images={alias:row[f'observation.images.{camera}'].numpy() for camera,alias in [('head','cam_high'),('left','cam_left_wrist'),('right','cam_right_wrist')]}
        assert all(v.shape==(3,480,640) for v in images.values())
        result=transform(dict(images=images,state=state,actions=action,image_mask=np.asarray(image_mask)))
        assert result['image']['base_0_rgb'].any()
        if domain==0:
            for key in ['left_wrist_0_rgb','right_wrist_0_rgb']:assert not result['image_mask'][key] and not result['image'][key].any()
        if index==len(ds)-1:assert row['action_is_pad'].tolist()==[False,True,True]
    expected={d for d,k in [(0,'ego'),(1,'real')] if summary['counts'][k]['episodes']};assert domains==expected
    report=dict(status='passed',dataset=root.name,episodes=summary['episodes'],frames=len(ds),sample_indices=sorted(indices),sample_domains=sorted(domains),active_sides=sides,action_horizon=3,video_backend='pyav',policy_transform='ArxEefInputs',task=PROMPTS[args.task])
    (root/'loader_validation.json').write_text(json.dumps(report,indent=2)+'\n');reports.append(report)
    (work/'cotrain_loader_validation.json').write_text(json.dumps(dict(status='running',datasets=reports),indent=2)+'\n')
    print('LOADED',root.name,flush=True);del ds
(work/'cotrain_loader_validation.json').write_text(json.dumps(dict(status='passed',datasets=reports),indent=2)+'\n')
status=json.loads((work/'cotrain_status.json').read_text());assert status['state']=='built';status.update(state='complete',loader_validation='passed');(work/'cotrain_status.json').write_text(json.dumps(status,indent=2)+'\n')
