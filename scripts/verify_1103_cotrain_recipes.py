"""Validate all persisted 1103 recipes against source EEF/FK and metadata."""
from pathlib import Path
import csv,json,hashlib,os,sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as R
from training import build_arx_cotrain_datasets as b
from evaluation.loaders.eef_json import load_eef_json
ROOT=b.REPO_ROOT;WORK=ROOT/'outputs/cotrain_1103'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--work-dir',type=Path,default=WORK);ap.add_argument('--calibration-base',type=Path,default=ROOT/'outputs/scenebridge_1103');ap.add_argument('--expected-datasets',type=int,default=14);args=ap.parse_args();work=args.work_dir
    summaries=read(work/'datasets_summary.json');assert summaries and (args.expected_datasets==0 or len(summaries)==args.expected_datasets);reports=[];source_cache={};video_hashes={}
    for summary in summaries:
        ds=Path(summary['dataset']);man=read(ds/'dataset_manifest.json');info=read(ds/'meta/info.json');stats=read(ds/'meta/stats.json');cp=read(ds/'cotrain_provenance.json');task=man['task'];nr=man['recipe']['real'];ne=man['recipe']['ego'];bad=set(man['selection']['excluded_ego_ids']);records=man['sources'];assert len(records)==info['total_episodes']==100;assert info['total_videos']==300 and info['splits']=={'train':'0:100'};assert info['features']['observation.state']['shape']==info['features']['action']['shape']==[16];assert not cp['camera_dropout'];assert cp['mode']=='nodropout'
        episodes=[json.loads(l) for l in (ds/'meta/episodes.jsonl').read_text().splitlines()];assert len(episodes)==100
        es=[json.loads(l) for l in (ds/'meta/episodes_stats.jsonl').read_text().splitlines()];assert len(es)==100
        states=[];actions=[];counts={'ego':0,'real':0};offset=0;ids={'ego':[],'real':[]};rot_max=0.;pos_max=0.
        for i,rec in enumerate(records):
            domain=rec['domain'];ep=rec['episode'];ids[domain].append(ep);counts[domain]+=1;key=(task,domain,ep)
            if key not in source_cache:
                source=Path(rec['source_parquet']);assert sha(source)==rec['source_sha256'];rawtab=pq.read_table(source);joints=np.asarray(rawtab['observation.state'].to_pylist(),np.float32)
                if domain=='ego':
                    assert ep not in bad;path=Path(rec['eef_path']);assert '/r50/corrected_eef/' in str(path);assert sha(path)==rec['eef_sha256'];tr=load_eef_json(path);a=tr.sides['right'];assert a.valid.all();original=Path(rec['original_eef_path']);assert sha(original)==rec['original_eef_sha256'];old=load_eef_json(original);assert old.sides['right'].valid.all();assert np.array_equal(a.gripper_binary,old.sides['right'].gripper_binary);p=a.position;r=R.from_quat(a.quaternion_xyzw).as_matrix();g=a.gripper_binary
                else:
                    cached=np.load(args.calibration_base/f'{task}/real_native/episode_{ep:06d}.npz');v=cached['values'];p=v[:,8:11];r=R.from_quat(v[:,11:15]).as_matrix();g=(joints[:,13]>(-2.6 if task=='cube' else -1.65)).astype(int)
                source_cache[key]=(p,r,g)
            p,r,g=source_cache[key];tab=pq.read_table(ds/f'data/chunk-000/file-{i:03d}.parquet');s=np.asarray(tab['observation.state'].to_pylist(),np.float32);a=np.asarray(tab['action'].to_pylist(),np.float32);n=len(s);assert n==len(p)-1==episodes[i]['length'];full=np.vstack([s,a[-1]])
            assert np.array_equal(a[:-1],s[1:]);assert np.isfinite(full).all();assert np.all(full[:,:8]==b.CANONICAL_ARM);assert np.max(abs(np.linalg.norm(full[:,11:15],axis=1)-1))<1e-6;assert np.all(np.sum(full[1:,11:15]*full[:-1,11:15],axis=1)>=-1e-7);assert np.array_equal(full[:,15],g)
            pos=float(np.max(abs(full[:,8:11]-p)));rot=float(np.max((R.from_quat(full[:,11:15]).inv()*R.from_matrix(r)).magnitude()));pos_max=max(pos_max,pos);rot_max=max(rot_max,rot);assert pos<1e-6 and rot<1e-6
            assert np.all(np.asarray(tab['policy.image_mask'].to_pylist())==([1,0,0] if domain=='ego' else [1,1,1]));assert np.all(np.asarray(tab['policy.state_mask'].to_pylist())==np.r_[np.zeros(8,bool),np.ones(8,bool)]);assert tab['policy.state_mask'].to_pylist()==tab['policy.action_mask'].to_pylist()
            assert set(tab['policy.domain'].to_pylist())=={0 if domain=='ego' else 1};assert set(tab['policy.source_episode_index'].to_pylist())=={ep};assert np.array_equal(tab['policy.source_frame_index'].to_pylist(),np.arange(n));assert np.array_equal(tab['frame_index'].to_pylist(),np.arange(n));assert np.array_equal(tab['index'].to_pylist(),np.arange(offset,offset+n));assert set(tab['episode_index'].to_pylist())=={i};assert np.allclose(tab['timestamp'].to_pylist(),np.arange(n)/30,atol=1e-6);offset+=n
            for col,v in [('observation.state',s),('action',a)]:
                assert es[i]['episode_index']==i
                for metric in ['min','max','mean','std']:assert np.allclose(getattr(v,metric)(axis=0),es[i]['stats'][col][metric],atol=1e-6)
            for video in b.VIDEO_KEYS:
                dst=ds/'videos'/video/'chunk-000'/f'file-{i:03d}.mp4';src=Path(rec['source_root'])/'videos'/video/'chunk-000'/f'file-{ep:03d}.mp4';assert dst.is_file() and dst.stat().st_size>0
                if not os.path.samefile(dst,src):
                    if str(src) not in video_hashes:video_hashes[str(src)]=sha(src)
                    assert sha(dst)==video_hashes[str(src)]
            states.append(s);actions.append(a)
        assert counts=={'real':nr,'ego':ne};assert len(set(ids['real']))==nr and len(set(ids['ego']))==ne;assert ids['real']==cp['real_selected_episode_ids']==man['selection']['real_order'][:nr];assert ids['ego']==cp['ego_selected_episode_ids']==man['selection']['ego_order'][:ne]
        assert offset==summary['frames']==info['total_frames'];assert len(list((ds/'videos').rglob('*.mp4')))==300;assert len(list((ds/'data').rglob('*.parquet')))==100
        for col,arrays in [('observation.state',states),('action',actions)]:
            v=np.concatenate(arrays);assert stats[col]['count']==[offset]
            for metric in ['min','max','mean','std']:assert np.allclose(getattr(v,metric)(axis=0),stats[col][metric],atol=1e-6)
        if ne:assert sha(Path(cp['correction']))==cp['correction_sha256']==man['selection']['ego_model_sha256'];assert len(cp['calibration_real_ids'])==50
        report=dict(dataset=ds.name,status='passed',real=nr,ego=ne,episodes=100,frames=offset,videos=300,max_position_export_error_m=pos_max,max_rotation_export_error_rad=rot_max,missing_detection_samples=0,split='train',camera_dropout=False,ego_correction_real_count=50 if ne else None)
        b.write_json(ds/'validation.json',report);man['status']='validated';b.write_json(ds/'dataset_manifest.json',man);reports.append(report);print('VERIFIED',ds.name,offset,flush=True)
    b.write_json(work/'validation.json',dict(status='passed',datasets=reports,source_episodes_verified=len(source_cache),checks=['exact real/ego recipe and nested sample IDs','no repaired or missing-detection ego','r50 model and sealed source EEF hashes','all native positions and orientations preserved to float32 tolerance','next-frame actions including terminal target','unit sign-continuous quaternions','domain/arm/image masks','frame and episode indices','300 source-identical videos per dataset','global and per-episode statistics']))
    with (work/'datasets_summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(reports[0]));w.writeheader();w.writerows(reports)
if __name__=='__main__':main()
