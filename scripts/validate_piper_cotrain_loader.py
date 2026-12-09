"""Smoke-test Piper cotrain datasets through the installed training loader."""
import json
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from openpi.models import model
from training.arx_eef_policy import ArxEefInputs

WORK=Path('/mnt/data/xule/TATE/outputs/piper_cube_1106')
ap=argparse.ArgumentParser();ap.add_argument('--work-dir',type=Path,default=WORK);args=ap.parse_args();WORK=args.work_dir
reports=[]
transform=ArxEefInputs(model_type=model.ModelType.PI0)
for summary in json.loads((WORK/'datasets_summary.json').read_text()):
    root=Path(summary['dataset'])
    ds=LeRobotDataset(repo_id=root.name,root=root,video_backend='pyav',delta_timestamps={'action':[0.,1/30,2/30]})
    assert len(ds)==summary['frames'] and ds.meta.total_episodes==summary['episodes']
    episodes=[json.loads(s) for s in (root/'meta/episodes.jsonl').read_text().splitlines()]
    indices={0,len(ds)-1}
    ego=summary['counts']['ego']['episodes']
    if 0<ego<len(episodes):indices.add(sum(r['length'] for r in episodes[:ego]))
    # Include episode centers and ends to exercise video timestamps away from zero.
    offset=0
    for ep in [0,len(episodes)-1]:
        offset=sum(r['length'] for r in episodes[:ep]);indices.add(offset+episodes[ep]['length']//2)
    domains=set()
    for i in sorted(indices):
        row=ds[i];domain=int(row['policy.domain'].item());domains.add(domain)
        mask=[True,False,False] if domain==0 else [True,True,True]
        assert row['policy.image_mask'].tolist()==mask
        assert row['task']=='pick the cube and stack it on the blue plate'
        s=row['observation.state'].numpy();a=row['action'].numpy()
        assert s.shape==(16,) and a.shape==(3,16) and np.isfinite(a).all()
        table=pq.read_table(root/f'data/chunk-000/file-{int(row["episode_index"]):03d}.parquet');frame=int(row['frame_index'])
        assert np.array_equal(s,np.asarray(table['observation.state'][frame].as_py(),np.float32))
        assert np.array_equal(a[0],np.asarray(table['action'][frame].as_py(),np.float32))
        images={alias:row[f'observation.images.{key}'].numpy() for key,alias in [('head','cam_high'),('left','cam_left_wrist'),('right','cam_right_wrist')]}
        assert all(v.shape==(3,480,640) for v in images.values())
        result=transform(dict(images=images,state=s,actions=a,image_mask=np.asarray(mask)))
        assert result['image']['base_0_rgb'].any()
        if domain==0:
            for key in ['left_wrist_0_rgb','right_wrist_0_rgb']:
                assert not result['image_mask'][key] and not result['image'][key].any()
        if i==len(ds)-1:assert row['action_is_pad'].tolist()==[False,True,True]
    expected={d for d,k in [(0,'ego'),(1,'real')] if summary['counts'][k]['episodes']}
    assert domains==expected
    report=dict(dataset=root.name,status='passed',indices=sorted(indices),domains=sorted(domains),episodes=summary['episodes'],frames=len(ds),loader='LeRobotDataset pyav',policy_transform='ArxEefInputs',next_frame_labels_verified=True)
    (root/'loader_validation.json').write_text(json.dumps(report,indent=2)+'\n');reports.append(report)
    (WORK/'cotrain_loader_validation.json').write_text(json.dumps(dict(status='running',datasets=reports),indent=2))
    print('LOADED',root.name,flush=True)
    del ds
(WORK/'cotrain_loader_validation.json').write_text(json.dumps(dict(status='passed',datasets=reports),indent=2))
status=json.loads((WORK/'cotrain_status.json').read_text());assert status['state']=='built'
status.update(state='complete',loader_validation='passed')
(WORK/'cotrain_status.json').write_text(json.dumps(status,indent=2))
