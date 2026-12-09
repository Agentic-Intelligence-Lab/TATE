"""Build the seven requested 1103 recipes from sealed r50 SceneBridge EEF.

Uses the existing DatasetWriter, full healthy episodes only, single train split,
no camera dropout, direct corrected ego poses and measured-joint real FK.
"""
from pathlib import Path
import argparse, hashlib, json, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from training import build_arx_cotrain_datasets as b
from evaluation.loaders.eef_json import load_eef_json
from evaluation.events import extract_events,event_health
from scripts.paired_batch import load_pairs
RECIPES=[(100,0),(80,20),(60,40),(50,50),(40,60),(20,80),(0,100)]
PROMPTS={'cube':'pick the cube and stack it on the blue plate','bowl':'pick the yellow bowl and stack it on the pink bowl','hanging':'hang the cup on the shelf'}
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(x):return {k:getattr(x,k)(axis=0).tolist() for k in ['min','max','mean','std']}|{'count':[len(x)]}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--tasks',nargs='+',choices=['cube','bowl','hanging'],default=['cube','bowl']);ap.add_argument('--root',type=Path,default=b.REPO_ROOT)
    ap.add_argument('--batch-label',default='1103');ap.add_argument('--source',type=Path);ap.add_argument('--calibration-base',type=Path);ap.add_argument('--work-dir',type=Path);ap.add_argument('--pairs',type=int,default=120);ap.add_argument('--allow-partial',action='store_true');ap.add_argument('--resume',action='store_true')
    ap.add_argument('--output-root',type=Path);ap.add_argument('--naming-order',choices=['re','er'],default='re');args=ap.parse_args()
    assert args.source is None or len(args.tasks)==1
    root=args.root;out=args.output_root or root/'outputs/lerobot';work=args.work_dir or root/'outputs/cotrain_1103';work.mkdir(exist_ok=True);out.mkdir(exist_ok=True)
    def dataset_name(task,nr,ne):return f'{task}_{args.batch_label}_'+(f'e{ne}r{nr}' if args.naming_order=='er' else f'r{nr}e{ne}')
    planned=[out/dataset_name(task,nr,ne) for task in args.tasks for nr,ne in RECIPES]
    # Never replace an existing dataset or incomplete staging tree implicitly.
    for dest in planned:
        if (dest.exists() and not args.resume) or dest.with_name(dest.name+'.building').exists():raise FileExistsError(dest)
    fk=b.ArxForwardKinematics(b.DEFAULT_SCENE,b.DEFAULT_CALIBRATION);mask=b.eef_mask(('right',));all_summaries=[];blocked=[]
    for task in args.tasks:
        source=args.source or root.parent/'Data_TATE_1103'/f'{task}1103';cal=(args.calibration_base or root/'outputs/scenebridge_1103')/task;info=read(source/'meta/info.json');assert info['total_episodes']==2*args.pairs
        model=cal/'r50/model.json';seal=read(cal/'prediction_seals.json')['50'];assert sha(model)==seal['model_sha256'];model_data=read(model);assert len(model_data['provenance']['real_episode_ids'])==50
        fingerprints=read(cal/'source_fingerprints.json');assert sha(b.DEFAULT_CALIBRATION)==fingerprints[str(b.DEFAULT_CALIBRATION)]
        repairs={r['episode'] for r in read(cal/'grasp_event_repairs.json')};audit={r['episode']:r for r in read(cal/'ego_audit.json')};raudit={r['episode']:r for r in read(cal/'real_audit.json')}
        healthy={ep for ep,r in audit.items() if ep not in repairs and r['event_health']['valid'] and r['valid_frames']==r['total_frames'] and f'episode_{ep:06d}.json' in seal['native_eef_sha256']}
        pairs=load_pairs(cal,args.pairs);split=read(cal/'split.json');order=split['permutation_pair_ids'];seed=split['seed'];assert set(order)==set(range(args.pairs));real_order=[pairs[i]['real_episode'] for i in order if raudit[pairs[i]['real_episode']]['phase_ok']];ego_order=[pairs[i]['ego_episode'] for i in order if pairs[i]['ego_episode'] in healthy]
        available=[(nr,ne) for nr,ne in RECIPES if nr<=len(real_order) and ne<=len(ego_order)]
        blocked.extend(dict(task=task,recipe=f'r{nr}e{ne}',required_real=nr,required_ego=ne,available_real=len(real_order),available_ego=len(ego_order)) for nr,ne in RECIPES if (nr,ne) not in available)
        if not args.allow_partial:assert len(available)==len(RECIPES),(len(real_order),len(ego_order))
        assert available
        selection=dict(task=task,seed=seed,selection=f'nested prefixes of existing seed-{seed} pair permutation, independently filtered by domain health',healthy_real=len(real_order),healthy_ego=len(ego_order),excluded_ego_ids=sorted(set(audit)-healthy),excluded_event_repair_ids=sorted(repairs),real_order=real_order,ego_order=ego_order,ego_model=str(model),ego_model_sha256=sha(model),calibration_real_ids=model_data['provenance']['real_episode_ids'],recipes={f'r{nr}e{ne}':dict(real_ids=real_order[:nr],ego_ids=ego_order[:ne]) for nr,ne in available})
        b.write_json(work/f'{task}_selection.json',selection)
        cache={};video_audit=[];threshold=-2.6 if task=='cube' else -1.65
        for domain,ids in [('real',real_order[:100]),('ego',ego_order[:100])]:
            for ep in ids:
                path=source/f'data/chunk-000/file-{ep:03d}.parquet';tab=pq.read_table(path);n=len(tab);assert b.source_episode_index(tab,path)==ep;frames=np.asarray(tab['frame_index'].to_pylist());assert np.array_equal(frames,np.arange(n));assert np.isfinite(np.asarray(tab['timestamp'].to_pylist())).all()
                record=dict(domain=domain,episode=ep,source_root=str(source),source_parquet=str(path),source_sha256=sha(path),source_frames=n)
                if domain=='real':
                    assert record['source_sha256']==raudit[ep]['sha256'];joints=np.asarray(tab['observation.state'].to_pylist(),dtype=np.float32);v=b.apply_arm_mask(b.joints_to_eef(joints,fk,gripper_threshold=threshold),mask);v[:,15]=(joints[:,13]>threshold)
                    cached=np.load(cal/f'real_native/episode_{ep:06d}.npz')['values'];assert np.allclose(v[:,8:],cached[:,8:],atol=1e-6)
                else:
                    assert ep not in repairs;original=Path(audit[ep]['path']);assert sha(original)==audit[ep]['sha256'];eef=cal/f'r50/corrected_eef/episode_{ep:06d}.json';digest=sha(eef);assert digest==seal['native_eef_sha256'][eef.name]
                    tr=load_eef_json(eef,ep);a=tr.sides['right'];assert tr.n==n and a.valid.all();assert event_health(extract_events(tr,'right'),['open','close','open'])['valid'];raw=load_eef_json(original,ep);assert np.array_equal(a.gripper_binary,raw.sides['right'].gripper_binary)
                    v=np.tile(np.r_[b.CANONICAL_ARM,b.CANONICAL_ARM],(n,1));v[:,8:15]=a.pose_xyzw;v[:,15]=a.gripper_binary;v[:,11:15]=b.continuous_quaternions(v[:,11:15]);record.update(eef_path=str(eef),eef_sha256=digest,original_eef_path=str(original),original_eef_sha256=sha(original))
                assert np.isfinite(v).all();assert np.max(abs(np.linalg.norm(v[:,11:15],axis=1)-1))<1e-6
                for key in b.VIDEO_KEYS:
                    video=b.source_video(source,key,ep);cap=cv2.VideoCapture(str(video));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=float(cap.get(cv2.CAP_PROP_FPS));width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));ok,_=cap.read();cap.release();assert ok and count>=n and abs(fps-info['fps'])<.01,(video,count,n,fps);assert [height,width,3]==info['features'][key]['shape'];video_audit.append(dict(episode=ep,domain=domain,key=key,frames=count,required_frames=n))
                cache[(domain,ep)]=(v,frames,record)
        b.write_json(work/f'{task}_video_audit.json',video_audit);print(task,'PREFLIGHT',len(cache),'healthy source episodes',flush=True)
        for nr,ne in available:
            name=dataset_name(task,nr,ne);dest=out/name;staging=dest.with_name(dest.name+'.building');real_ids=real_order[:nr];ego_ids=ego_order[:ne]
            if dest.exists() and args.resume:
                previous=read(dest/'dataset_manifest.json');assert previous['recipe']==dict(real=nr,ego=ne) and previous['selection']==selection and previous['task_prompt']==PROMPTS[task]
                all_summaries.append(previous['summary']);b.write_json(work/'datasets_summary.json',all_summaries);continue
            spec=b.TaskSpec(name,f'scenebridge_{args.batch_label}','r50',PROMPTS[task],('right',),source,cal/'r50/corrected_eef')
            writer=b.DatasetWriter(staging,info,spec,'train','nodropout','head',ego_ids,real_ids,mask,f'all selected healthy episodes in train; seed{seed} nested selection',False,real_gripper_threshold=threshold)
            records=[];episode_stats=[]
            for domain,ids in [('ego',ego_ids),('real',real_ids)]:
                for ep in ids:
                    v,frames,record=cache[(domain,ep)];selected=np.arange(len(v)-1);image_mask=np.tile([1,0,0] if domain=='ego' else [1,1,1],(len(selected),1)).astype(bool)
                    writer.add(source=domain,source_root=source,source_episode=ep,selected=selected,source_length=len(v),state=v[:-1],action=v[1:],source_frame_index=frames[:-1],image_mask=image_mask)
                    records.append(dict(output_episode=len(records),**record));episode_stats.append(dict(episode_index=len(episode_stats),stats={'observation.state':stats(v[:-1]),'action':stats(v[1:])}))
            summary=writer.finish();summary['dataset']=str(dest);assert summary['episodes']==100 and summary['counts']['real']['episodes']==nr and summary['counts']['ego']['episodes']==ne
            meta=read(staging/'meta/info.json');meta['total_videos']=300;meta['arx_eef']['gripper']=f'binary: 0=open, 1=closed; real raw > {threshold:g} is closed';b.write_json(staging/'meta/info.json',meta);b.write_jsonl(staging/'meta/episodes_stats.jsonl',episode_stats)
            prov=read(staging/'cotrain_provenance.json');prov.update(correction=str(model) if ne else None,correction_sha256=sha(model) if ne else None,ego_label_source='native r50 SceneBridge position+orientation EEF; no IK/FK roundtrip',gripper_binary_comparison='>',ego_gripper_binary_threshold_raw=None,ego_gripper_source='original healthy hand grasp_state',selection_file=str(work/f'{task}_selection.json'),excluded_ego_ids=selection['excluded_ego_ids'],calibration_real_ids=model_data['provenance']['real_episode_ids'] if ne else [],camera_dropout=False);b.write_json(staging/'cotrain_provenance.json',prov)
            for i,rec in enumerate(records):
                tab=pq.read_table(staging/f'data/chunk-000/file-{i:03d}.parquet');s=np.asarray(tab['observation.state'].to_pylist(),np.float32);a=np.asarray(tab['action'].to_pylist(),np.float32);v=cache[(rec['domain'],rec['episode'])][0];assert np.array_equal(s,v[:-1]) and np.array_equal(a,v[1:]);assert np.array_equal(a[:-1],s[1:])
            b.write_json(staging/'dataset_manifest.json',dict(status='built',task=task,recipe=dict(real=nr,ego=ne),summary=summary,selection=selection,sources=records,ego_correction_real_count=50 if ne else None,original_task_text='.',task_prompt=PROMPTS[task],builder=str(Path(__file__).resolve()),builder_sha256=sha(Path(__file__).resolve())))
            staging.rename(dest);all_summaries.append(summary);b.write_json(work/'datasets_summary.json',all_summaries);print('BUILT',name,summary['frames'],flush=True)
    b.write_json(work/'status.json',dict(state='needs_attention' if blocked else 'complete',datasets=len(all_summaries),blocked_recipes=blocked))
    print('COMPLETE',len(all_summaries),'datasets; blocked',blocked,flush=True)
if __name__=='__main__':main()
