"""Validate all matched 1111 recipes with real 50-step LeRobot decoding."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
for p in [ROOT,ROOT/'thirdparty/openpi/src']:
    sys.path.insert(0,str(p))
import numpy as np
import pyarrow.parquet as pq
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from openpi.models import model
from training.arx_eef_policy import ArxEefInputs


def read(p):return json.loads(p.read_text())
def write(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir',type=Path,default=ROOT/'outputs/cotrain_1111')
    parser.add_argument('--batch-label',default='1111')
    args=parser.parse_args()
    work=args.work_dir; summaries=read(work/'datasets_summary.json');reports=[]
    transform=ArxEefInputs(model_type=model.ModelType.PI05)
    for s in summaries:
        root=Path(s['dataset']); info=read(root/'meta/info.json'); manifest=read(root/'dataset_manifest.json')
        ds=LeRobotDataset(repo_id='local/'+root.name,root=root,video_backend='pyav',
                         delta_timestamps={'action':[i/info['fps'] for i in range(50)]})
        assert len(ds)==s['frames'] and ds.meta.total_episodes==s['episodes']
        eps=[json.loads(x) for x in (root/'meta/episodes.jsonl').read_text().splitlines()]
        ne=s['counts']['ego']['episodes']; boundary=sum(x['length'] for x in eps[:ne])
        indices={0,eps[0]['length']-1,len(ds)-1}
        if 0<ne<len(eps):indices.update([boundary-1,boundary])
        task=read(root/'meta/tasks.jsonl')['task'];domains=set()
        for index in sorted(indices):
            row=ds[index]; ep=int(row['episode_index'].item()); f=int(row['frame_index'].item())
            domain=int(row['policy.domain'].item());domains.add(domain)
            assert row['task']==task
            mask=[True,True,True] if domain else [True,False,False]
            assert row['policy.image_mask'].tolist()==mask
            assert row['policy.action_mask'].tolist()==info['arx_eef']['default_action_mask']
            assert tuple(row['action'].shape)==(50,16)
            table=pq.read_table(root/f'data/chunk-000/file-{ep:03d}.parquet')
            expected=np.asarray(table['action'].to_pylist(),np.float32)
            offsets=np.minimum(np.arange(f,f+50),len(expected)-1)
            assert np.array_equal(row['action'].numpy(),expected[offsets])
            assert np.array_equal(row['observation.state'].numpy(),np.asarray(table['observation.state'][f].as_py(),np.float32))
            assert row['action_is_pad'].tolist()==(np.arange(f,f+50)>=len(expected)).tolist()
            assert int(row['policy.source_episode_index'].item())==manifest['sources'][ep]['episode']
            images={alias:row['observation.images.'+cam].numpy() for cam,alias in [('head','cam_high'),('left','cam_left_wrist'),('right','cam_right_wrist')]}
            for img in images.values():assert img.shape==(3,480,640)
            mapped=transform(dict(images=images,state=row['observation.state'].numpy(),actions=row['action'].numpy(),image_mask=np.asarray(mask),prompt=task))
            assert np.any(mapped['image']['base_0_rgb'])
            for key in ['left_wrist_0_rgb','right_wrist_0_rgb']:
                assert bool(mapped['image_mask'][key])==bool(domain)
                if not domain:assert not np.any(mapped['image'][key])
        assert domains=={i for i,d in [(0,'ego'),(1,'real')] if s['counts'][d]['episodes']}
        report=dict(dataset=root.name,status='passed',frames=len(ds),episodes=s['episodes'],
                    sampled_indices=sorted(indices),action_horizon=50,episode_boundary_padding=True,
                    actual_model_camera_mask=True,task=task)
        write(root/'loader_validation.json',report);reports.append(report)
        write(work/'loader_validation.json',dict(status='running',datasets=reports))
        print('LOADED',root.name,flush=True);del ds
    relationships=[]
    for task in sorted({read(Path(s['dataset'])/'dataset_manifest.json')['task'] for s in summaries}):
        out=ROOT/'outputs/lerobot/local';label=task+'_'+args.batch_label
        def prov(suffix):return read(out/(label+'_'+suffix)/'cotrain_provenance.json')
        p20,p50,p100=map(prov,['e0r20','e0r50','e0r100'])
        assert set(p20['real_selected_episode_ids'])<set(p50['real_selected_episode_ids'])<set(p100['real_selected_episode_ids'])
        assert prov('e80r20')['real_selected_episode_ids']==p20['real_selected_episode_ids']
        assert prov('e50r50')['real_selected_episode_ids']==p50['real_selected_episode_ids']
        assert prov('e50r50')['ego_selected_episode_ids']==prov('e80r20')['ego_selected_episode_ids'][:50]
        assert prov('e80r20')['ego_selected_episode_ids']==prov('e100r0')['ego_selected_episode_ids'][:80]
        # Check every persisted sample against the canonical pure-domain member.
        real_parent=out/(label+'_e0r100'); real_lookup={ep:i for i,ep in enumerate(p100['real_selected_episode_ids'])}
        for s in [s for s in summaries if Path(s['dataset']).name.startswith(label+'_')]:
            root=Path(s['dataset']); man=read(root/'dataset_manifest.json')
            for i,rec in enumerate(man['sources']):
                current=pq.read_table(root/f'data/chunk-000/file-{i:03d}.parquet')
                if rec['domain']=='real':
                    reference=pq.read_table(real_parent/f'data/chunk-000/file-{real_lookup[rec["episode"]]:03d}.parquet')
                else:
                    parent=out/(label+'_e100r0'+('_none' if man['variant']=='none' else ''))
                    reference=pq.read_table(parent/f'data/chunk-000/file-{i:03d}.parquet')
                for column in current.column_names:
                    if column not in ['index','episode_index']:
                        assert current[column].equals(reference[column]),(root.name,i,column)
            if root.name.endswith('_none'):
                correct=out/root.name.removesuffix('_none')
                assert prov(root.name[len(label)+1:])['ego_selected_episode_ids']==read(correct/'cotrain_provenance.json')['ego_selected_episode_ids']
                for i,rec in enumerate(man['sources']):
                    a=pq.read_table(root/f'data/chunk-000/file-{i:03d}.parquet')
                    b=pq.read_table(correct/f'data/chunk-000/file-{i:03d}.parquet')
                    for col in a.column_names:
                        if rec['domain']=='real' or col not in ['observation.state','action']:
                            assert a[col].equals(b[col]),(root.name,i,col)
        relationships.append(dict(task=task,status='passed',r20_subset_r50_subset_r100=True,
                                  e50_prefix_e80_prefix_e100=True,identical_real_labels_all_recipes=True,
                                  corrected_none_identical_ids_and_nonpose_columns=True))
        print('MATCHED',task,flush=True)
    write(work/'loader_validation.json',dict(status='passed',datasets=reports,relationships=relationships))


if __name__=='__main__':main()
