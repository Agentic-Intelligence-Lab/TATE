"""Read all 14 new recipes with the installed training-time LeRobot loader."""
import json,argparse
from pathlib import Path
import numpy as np
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
ROOT=Path('/mnt/data/xule/TATE');WORK=ROOT/'outputs/cotrain_1103';reports=[]
ap=argparse.ArgumentParser();ap.add_argument('--work-dir',type=Path,default=WORK);args=ap.parse_args();WORK=args.work_dir
for summary in json.loads((WORK/'datasets_summary.json').read_text()):
    root=Path(summary['dataset']);dataset=LeRobotDataset(repo_id=root.name,root=root,video_backend='pyav',delta_timestamps={'action':[0.,1/30,2/30]})
    assert len(dataset)==summary['frames'];assert dataset.meta.total_episodes==100
    episodes=[json.loads(x) for x in (root/'meta/episodes.jsonl').read_text().splitlines()];ego=summary['counts']['ego']['episodes'];indices={0,len(dataset)-1}
    if 0<ego<100:indices.add(sum(e['length'] for e in episodes[:ego]))
    domains=[]
    for i in sorted(indices):
        row=dataset[i];assert tuple(row['observation.state'].shape)==(16,);assert tuple(row['action'].shape)==(3,16);assert np.isfinite(row['observation.state'].numpy()).all();assert np.isfinite(row['action'].numpy()).all()
        for key in ['observation.images.head','observation.images.left','observation.images.right']:assert tuple(row[key].shape)==(3,480,640)
        domain=int(row['policy.domain'].item());assert row['policy.image_mask'].tolist()==([True,False,False] if domain==0 else [True,True,True]);domains.append(domain)
        if i==len(dataset)-1:assert row['action_is_pad'].tolist()==[False,True,True]
        assert row['task']!='.'
    reports.append(dict(dataset=root.name,status='passed',frames=len(dataset),episodes=100,sampled_indices=sorted(indices),sampled_domains=domains,action_horizon=3,video_backend='pyav'))
    print('LOADED',root.name,flush=True)
    del dataset
(WORK/'loader_validation.json').write_text(json.dumps(dict(status='passed',datasets=reports),indent=2))
