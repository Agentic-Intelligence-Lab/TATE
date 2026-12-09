"""Validate 20/50-episode real-only datasets with the installed training loader."""
import argparse,json
from pathlib import Path
import numpy as np,pyarrow.parquet as pq
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

ap=argparse.ArgumentParser();ap.add_argument('--work-dir',type=Path,required=True);args=ap.parse_args();reports=[]
for s in json.loads((args.work_dir/'datasets_summary.json').read_text()):
    root=Path(s['dataset']);info=json.loads((root/'meta/info.json').read_text());m=json.loads((root/'dataset_manifest.json').read_text());count=s['episodes'];assert count in [20,50]
    ds=LeRobotDataset(repo_id=root.name,root=root,video_backend='pyav',delta_timestamps={'action':[0.,1/info['fps'],2/info['fps']]})
    assert len(ds)==s['frames'] and ds.meta.total_episodes==count
    task=json.loads((root/'meta/tasks.jsonl').read_text())['task'];indices=sorted({0,len(ds)//2,len(ds)-1})
    for i in indices:
        r=ds[i];assert int(r['policy.domain'].item())==1 and r['policy.image_mask'].tolist()==[True,True,True]
        assert r['task']==task and r['policy.action_mask'].tolist()==info['arx_eef']['default_action_mask']
        assert tuple(r['observation.state'].shape)==(16,) and tuple(r['action'].shape)==(3,16)
        assert np.isfinite(r['observation.state'].numpy()).all() and np.isfinite(r['action'].numpy()).all()
        ep=int(r['episode_index'].item());frame=int(r['frame_index'].item());tab=pq.read_table(root/f'data/chunk-000/file-{ep:03d}.parquet')
        assert int(r['policy.source_episode_index'].item())==m['selected_real_episode_ids'][ep]
        assert np.array_equal(r['observation.state'].numpy(),np.asarray(tab['observation.state'][frame].as_py(),np.float32))
        assert np.array_equal(r['action'][0].numpy(),np.asarray(tab['action'][frame].as_py(),np.float32))
        for key in ['head','left','right']:
            image=r['observation.images.'+key].numpy();assert image.shape==(3,480,640) and np.any(image)
        if i==len(ds)-1:assert r['action_is_pad'].tolist()==[False,True,True]
    report=dict(dataset=root.name,status='passed',episodes=count,frames=len(ds),sampled_indices=indices,active_sides=info['arx_eef']['active_sides'],image_mask=[True,True,True],task=task)
    (root/'loader_validation.json').write_text(json.dumps(report,indent=2)+'\n');reports.append(report);print('LOADED',root.name,flush=True);del ds
(args.work_dir/'loader_validation.json').write_text(json.dumps(dict(status='passed',datasets=reports),indent=2)+'\n')
