"""Validate persisted camera masks through LeRobot decoding and ArxEefInputs."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from openpi.models import model
from training.arx_eef_policy import ArxEefInputs


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work-dir',type=Path,required=True)
    args=ap.parse_args()
    summaries=json.loads((args.work_dir/'datasets_summary.json').read_text())
    reports=[]
    transform=ArxEefInputs(model_type=model.ModelType.PI0)
    for summary in summaries:
        root=Path(summary['dataset'])
        info=json.loads((root/'meta/info.json').read_text())
        fps=info['fps']
        ds=LeRobotDataset(repo_id=root.name,root=root,video_backend='pyav',delta_timestamps={'action':[0.,1/fps,2/fps]})
        assert len(ds)==summary['frames'] and ds.meta.total_episodes==summary['episodes']
        episodes=[json.loads(x) for x in (root/'meta/episodes.jsonl').read_text().splitlines()]
        expected_task=json.loads((root/'meta/tasks.jsonl').read_text())['task']
        ego=summary['counts']['ego']['episodes']
        indices={0,len(ds)-1}
        if 0<ego<len(episodes):
            indices.add(sum(e['length'] for e in episodes[:ego]))
        domains=set()
        for index in sorted(indices):
            row=ds[index]
            assert row['policy.image_mask'].tolist()==[True,False,False]
            assert row['task']==expected_task
            assert tuple(row['observation.state'].shape)==(16,) and tuple(row['action'].shape)==(3,16)
            images={}
            for camera,alias in [('head','cam_high'),('left','cam_left_wrist'),('right','cam_right_wrist')]:
                value=row[f'observation.images.{camera}'].numpy()
                assert value.shape==(3,480,640)
                images[alias]=value
            state=row['observation.state'].numpy();actions=row['action'].numpy()
            assert np.isfinite(state).all() and np.isfinite(actions).all()
            episode=int(row['episode_index'].item());frame=int(row['frame_index'].item())
            table=pq.read_table(root/f'data/chunk-000/file-{episode:03d}.parquet')
            assert np.array_equal(state,np.asarray(table['observation.state'][frame].as_py(),np.float32))
            assert np.array_equal(actions[0],np.asarray(table['action'][frame].as_py(),np.float32))
            result=transform(dict(images=images,state=state,actions=actions,image_mask=row['policy.image_mask'].numpy(),prompt=row['task']))
            assert bool(result['image_mask']['base_0_rgb'])
            assert np.any(result['image']['base_0_rgb'])
            for key in ['left_wrist_0_rgb','right_wrist_0_rgb']:
                assert not bool(result['image_mask'][key])
                assert not np.any(result['image'][key])
            assert np.array_equal(result['state'],state) and np.array_equal(result['actions'],actions)
            if index==len(ds)-1:
                assert row['action_is_pad'].tolist()==[False,True,True]
            domains.add(int(row['policy.domain'].item()))
        expected_domains={d for d,name in [(0,'ego'),(1,'real')] if summary['counts'][name]['episodes']}
        assert domains==expected_domains
        report=dict(dataset=root.name,status='passed',frames=len(ds),episodes=ds.meta.total_episodes,sampled_indices=sorted(indices),sampled_domains=sorted(domains),image_mask=[True,False,False],decoded_videos=3,head_tensor_nonzero=True,wrist_model_tensors_zero=True,wrist_model_masks_false=True,state_action_match_persisted_labels=True,task=expected_task)
        (root/'head_only_loader_validation.json').write_text(json.dumps(report,indent=2)+'\n')
        reports.append(report)
        (args.work_dir/'loader_validation.json').write_text(json.dumps(dict(status='running',datasets=reports),indent=2)+'\n')
        print('LOADED',root.name,flush=True)
        del ds
    (args.work_dir/'loader_validation.json').write_text(json.dumps(dict(status='passed',datasets=reports),indent=2)+'\n')


if __name__=='__main__':
    main()
