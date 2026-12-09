"""Build the nine cube-matched recipes for calibrated Piper bowl/hanging/cola."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from evaluation.events import event_health,extract_events
from evaluation.loaders.eef_json import load_eef_json
from correction.piper_tcp import flange_to_tcp
from scripts.run_piper_tasks_1122 import BASE,ROOT,TASKS,read,write,sha,scene_tool_config
from scripts.audit_piper_three_tasks import video
from training import build_arx_cotrain_datasets as b
from training.build_piper_cube_cotrain import normalize_video,video_check,stat

OUT=ROOT/'outputs/lerobot/local'
RECIPES=[(100,0,False),(50,50,False),(20,80,False),(0,100,False),(50,50,True),(20,80,True),(0,100,True),(50,0,False),(20,0,False)]
PROMPTS={'drawer':'open the drawer and put the object inside','bowl_1118':'pick the yellow bowl and stack it on the pink bowl'}
ORIGINAL_SOURCE_VIDEO=b.source_video


def name(task,nr,ne,none):return f'piper_{task}_1122_e{ne}r{nr}'+('_none' if none else '')


def values(arms,sides):
    n=len(next(iter(arms.values()))[0]);out=np.tile(np.r_[b.CANONICAL_ARM,b.CANONICAL_ARM],(n,1))
    for side in sides:
        pose,g=arms[side];off=0 if side=='left' else 8
        assert len(pose)==n and len(g)==n
        out[:,off:off+7]=pose;out[:,off+7]=g
        out[:,off+3:off+7]=b.continuous_quaternions(out[:,off+3:off+7])
    out=out.astype(np.float32);assert np.isfinite(out).all()
    for off in [3,11]:np.testing.assert_allclose(np.linalg.norm(out[:,off:off+4],axis=1),1,atol=1e-6)
    return out



def import_extra_real(task,item,records):
    from scipy.spatial.transform import Rotation as R
    work=BASE/task;table=pq.read_table(item['parquet']);state=np.asarray(table['observation.state'].to_pylist(),float);eef=np.asarray(table['observation.ee_pose'].to_pylist(),float)
    t=np.asarray(table['real_observation_timestamp_s'].to_pylist(),float);t-=t[0];arms={}
    assert np.isfinite(eef).all() and np.all(np.diff(t)>0)
    for side in TASKS[task]['sides']:
        j=0 if side=='left' else 6;col=6 if side=='left' else 13
        flange=np.c_[eef[:,j:j+3],R.from_euler('xyz',eef[:,j+3:j+6]).as_quat()];pose=flange_to_tcp(flange)
        path=work/f'policy_only_real/{side}/episode_{item["episode"]:06d}.npz';path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,times=t,pose_xyzw=pose,flange_pose_xyzw=flange,gripper_width_m=state[:,col],gripper_binary=(state[:,col]<TASKS[task]['threshold']).astype(np.int8),valid=np.ones(len(t),bool))
        arms[side]=dict(native=str(path),sha256=sha(path))
    records[item['episode']]=dict(domain='real',episode=item['episode'],source=item['parquet'],source_sha256=sha(item['parquet']),arms=arms,policy_only=True,reason='Complete recorded demonstration with extra manipulation events; not used for fixed-phase calibration')


def build(task):
    work=BASE/task;spec=TASKS[task];sides=spec['sides'];mask=b.eef_mask(tuple(sides))
    lock=(work/'cotrain.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(work/'cotrain_status.json',dict(state='running',stage='preflight',task=task,pid=os.getpid()))
    assert read(work/'independent_validation.json')['status']=='passed'
    if task=='cola':assert read(work/'phase_refinement_validation.json')['status']=='passed'
    audit=read(BASE/'audit'/f'{task}_audit.json');geo=read(work/'geometry.json');split=read(work/'split.json')
    piper=Path(audit['piper_root']);ego=Path(audit['ego_root']);info=read(ego/'meta/info.json')
    records={d:{r['episode']:r for r in geo['records'] if r['domain']==d} for d in ['real','ego']}
    ro=split['calibration']['50']['train']+split['calibration']['50']['holdout']
    ro += [r['episode'] for r in audit['episodes'] if r['episode'] not in ro]
    for item in audit['episodes']:
        if item['episode'] not in records['real']:
            import_extra_real(task,item,records['real'])
    assert len(set(ro))==len(ro)==100
    models={};seals={}
    for side in sides:
        root=work/side/'normalized/r50';artifact=read(root/'model.json');seal=read(root/'prediction_seals.json')
        assert sha(root/'model.json')==seal['model_sha256'] and artifact['train_real_ids']==ro[:50]
        assert artifact['tool_transform']==scene_tool_config(side) and artifact['reference_point']=='grasp_center_tcp'
        models[side]=dict(path=str(root/'model.json'),sha256=sha(root/'model.json'));seals[side]=seal
    # Uncorrected controls must have the same healthy, unmodified gripper labels.
    eligible=[];excluded=[];raw_cache={}
    for ep,rec in records['ego'].items():
        original=Path(rec['arms'][sides[0]]['original_eef']);assert sha(original)==rec['arms'][sides[0]]['original_sha256']
        assert original.name=='eef_raw.json'
        tr=load_eef_json(original,ep);arms={};good=True
        for side in sides:
            a=tr.sides[side];health=event_health(extract_events(tr,side),spec['events'])
            calibrated=np.load(work/side/f'normalized/r50/corrected_native/episode_{ep:06d}.npz')
            if not a.valid.all() or not health['valid'] or not np.array_equal(a.gripper_binary,calibrated['gripper_binary']):good=False
            arms[side]=(a.pose_xyzw,a.gripper_binary)
        if not good:
            excluded.append(dict(episode=ep,reason='raw pose/event health or raw gripper differs from calibrated preprocessing'));continue
        eligible.append(ep);raw_cache[ep]=(values(arms,sides),tr.timestamps_s,dict(original_eef=str(original),original_eef_sha256=sha(original),frames={s:tr.sides[s].frame_name for s in sides}))
    eo=np.random.default_rng(1112).permutation(eligible).tolist();assert len(eo)>=100
    selection=dict(task=task,seed=1112,real_order=ro,ego_order=eo,eligible_raw_ego=len(eo),excluded_ego=excluded,calibration_real_ids=ro[:50],real_order_policy='r50 calibration IDs first, then holdout; nested prefixes',ego_order_policy='nested random prefixes of complete unmodified raw ego',models=models,tool_transforms={s:scene_tool_config(s) for s in sides},active_sides=sides,prompt=PROMPTS[task])
    write(work/'cotrain_selection.json',selection);cache={};jobs=[]
    for domain,ids in [('real',ro),('ego',eo[:100])]:
        for ep in ids:
            rec=records[domain][ep];arms={};times=None;paths={}
            for side in sides:
                if domain=='real':
                    path=Path(rec['arms'][side]['native']);assert sha(path)==rec['arms'][side]['sha256']
                    z=np.load(path);t=z['times'];assert z['valid'].all()
                    np.testing.assert_allclose(z['pose_xyzw'],flange_to_tcp(z['flange_pose_xyzw']),atol=1e-13)
                    np.testing.assert_array_equal(z['gripper_binary'],(z['gripper_width_m']<spec['threshold']).astype(np.int8))
                else:
                    path=work/side/f'normalized/r50/corrected_native/episode_{ep:06d}.npz'
                    assert sha(path)==seals[side]['native_sha256'][path.name];z=np.load(path);t=z['timestamps_s'];assert z['valid'].all()
                    assert str(z['target_frame'])==f'piper_{side}_base'
                if times is not None:np.testing.assert_array_equal(times,t)
                times=t;arms[side]=(z['pose_xyzw'],z['gripper_binary']);paths[side]=dict(path=str(path),sha256=sha(path))
            v=values(arms,sides);tabpath=Path(rec['source']) if domain=='real' else ego/f'data/chunk-000/file-{ep:03d}.parquet'
            tab=pq.read_table(tabpath);assert len(tab)==len(v)
            record=dict(domain=domain,episode=ep,source_parquet=str(tabpath),source_sha256=sha(tabpath),source_frames=len(v),eef_sources=paths,coordinate_frames={s:f'piper_{s}_base' for s in sides})
            if domain=='real':
                assert sha(tabpath)==rec['source_sha256']
                q=np.asarray(tab['observation.state'].to_pylist(),float)
                for side in sides:
                    col=6 if side=='left' else 13;off=0 if side=='left' else 8
                    np.testing.assert_array_equal(v[:,off+7],(q[:,col]<spec['threshold']).astype(np.float32))
            else:
                raw,t,rawrec=raw_cache[ep];np.testing.assert_allclose(times,t,atol=1e-8)
                for side in sides:
                    off=0 if side=='left' else 8;np.testing.assert_array_equal(raw[:,off+7],v[:,off+7])
                cache['raw',ep]=(raw,t,dict(record,**rawrec,coordinate_frames=rawrec['frames']))
            cache[domain,ep]=(v,times,record)
            for key in b.VIDEO_KEYS:
                if domain=='real':
                    alias={'observation.images.left':'observation.images.left_wrist','observation.images.right':'observation.images.right_wrist'}.get(key,key)
                    src=video(piper,audit['info'],alias,ep);video_check(src,len(v));dst=work/f'cotrain_video_cache/{key}/episode_{ep:06d}.mp4';jobs.append((src,dst,len(v)))
                else:assert abs(video_check(ORIGINAL_SOURCE_VIDEO(ego,key,ep),len(v))-30)<1e-4
    print('PREFLIGHT',task,len(ro),len(eo),'excluded raw',excluded,flush=True)
    write(work/'cotrain_status.json',dict(state='running',stage='video_timebase',task=task,total_jobs=len(jobs)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i,_ in enumerate(pool.map(normalize_video,jobs)):
            if i%30==0:
                write(work/'cotrain_status.json',dict(state='running',stage='video_timebase',task=task,completed_video_jobs=i,total_jobs=len(jobs)))
                print('VIDEOS',task,i,len(jobs),flush=True)
    def resolve(root,key,ep):return work/f'cotrain_video_cache/{key}/episode_{ep:06d}.mp4' if root==piper else ORIGINAL_SOURCE_VIDEO(root,key,ep)
    b.source_video=resolve;summaries=[]
    for nr,ne,none in RECIPES:
        label=name(task,nr,ne,none);dest=OUT/label;stage=dest.with_name(label+'.building')
        if dest.exists():
            manifest=read(dest/'dataset_manifest.json');assert manifest['status']=='validated' and manifest['selection']==selection;summaries.append(manifest['summary']);continue
        assert not stage.exists(),f'Inspect incomplete staging: {stage}'
        write(work/'cotrain_status.json',dict(state='running',stage='build',dataset=label,completed=len(summaries)))
        ts=b.TaskSpec(label,'piper_tasks_1112','none' if none else 'normalized_r50',PROMPTS[task],tuple(sides),piper,work)
        writer=b.DatasetWriter(stage,info,ts,'train','nodropout','head',eo[:ne],ro[:nr],mask,'all train; nested domain prefixes',False,real_gripper_threshold=spec['threshold'])
        output=[];epstats=[]
        for domain,ids in [('ego',eo[:ne]),('real',ro[:nr])]:
            for ep in ids:
                v,t,rec=cache['raw' if none and domain=='ego' else domain,ep];n=len(v)
                writer.add(source=domain,source_root=piper if domain=='real' else ego,source_episode=ep,selected=np.arange(n-1),source_length=n,state=v[:-1],action=v[1:],source_frame_index=np.arange(n-1),image_mask=np.tile([1,0,0] if domain=='ego' else [1,1,1],(n-1,1)).astype(bool))
                i=len(output);path=stage/f'data/chunk-000/file-{i:03d}.parquet';table=pq.read_table(path);table=table.append_column('policy.source_timestamp_s',pa.array(t[:-1],type=pa.float64()));pq.write_table(table,path,compression='zstd')
                output.append(dict(output_episode=i,**rec));epstats.append(dict(episode_index=i,stats={'observation.state':stat(v[:-1]),'action':stat(v[1:])}))
        summary=writer.finish();summary['dataset']=str(dest);meta=read(stage/'meta/info.json');meta['robot_type']='piper_bimanual_eef_arx_ego_cotrain' if len(sides)==2 else 'piper_right_eef_arx_ego_cotrain';meta['total_videos']=3*(nr+ne)
        meta['features']['policy.source_timestamp_s']={'dtype':'float64','shape':[1],'names':None}
        frames={d:{s:(raw_cache[eo[0]][2]['frames'][s] if none and d=='ego' else f'piper_{s}_base') for s in sides} for d in ['real','ego']}
        meta['arx_eef'].update(coordinate_frame='per-arm; see cross_embodiment.frames',reference_point='grasp_center_tcp',gripper=f'binary 0=open,1=closed; Piper width < {spec["threshold"]} m closed; ego original healthy grasp state')
        meta['cross_embodiment']=dict(ego_correction='none' if none else 'normalized_r50',reference_point='grasp_center_tcp',tool_transforms={s:scene_tool_config(s) for s in sides},frames=frames,none_retains_raw_ego_frame=none,active_sides=sides,video_timing='30 fps by original frame index; native observation times retained separately',camera_dropout=False)
        write(stage/'meta/info.json',meta);b.write_jsonl(stage/'meta/episodes_stats.jsonl',epstats)
        provenance=read(stage/'cotrain_provenance.json');provenance.update(schema='tate.cross_embodiment_eef_cotrain',correction=None,correction_models={} if none or not ne else models,ego_correction='none' if none else 'normalized_r50',coordinate_frames=frames,reference_point='grasp_center_tcp',tool_transforms=selection['tool_transforms'],gripper_binary_comparison='<',ego_gripper_binary_threshold_raw=None,task_prompt=PROMPTS[task],selection=selection)
        write(stage/'cotrain_provenance.json',provenance)
        offset=0;arrays=[[],[]]
        for i,rec in enumerate(output):
            domain,ep=rec['domain'],rec['episode'];v,t,_=cache['raw' if none and domain=='ego' else domain,ep]
            table=pq.read_table(stage/f'data/chunk-000/file-{i:03d}.parquet');s=np.asarray(table['observation.state'].to_pylist(),np.float32);a=np.asarray(table['action'].to_pylist(),np.float32)
            assert np.array_equal(s,v[:-1]) and np.array_equal(a,v[1:]) and np.array_equal(a[:-1],s[1:])
            np.testing.assert_array_equal(table['policy.source_timestamp_s'].to_pylist(),t[:-1])
            assert np.all(np.asarray(table['policy.state_mask'].to_pylist())==mask) and table['policy.state_mask'].equals(table['policy.action_mask'])
            assert np.all(np.asarray(table['policy.image_mask'].to_pylist())==([1,0,0] if domain=='ego' else [1,1,1]))
            assert set(table['policy.domain'].to_pylist())=={0 if domain=='ego' else 1}
            np.testing.assert_array_equal(table['index'].to_pylist(),np.arange(offset,offset+len(s)));offset+=len(s)
            if len(sides)==1:assert np.all(s[:,:8]==b.CANONICAL_ARM)
            for key in b.VIDEO_KEYS:
                dst=stage/f'videos/{key}/chunk-000/file-{i:03d}.mp4';src=resolve(piper if domain=='real' else ego,key,ep)
                assert dst.exists() and (os.path.samefile(src,dst) or sha(src)==sha(dst))
            arrays[0].append(s);arrays[1].append(a)
        assert len(output)==nr+ne and offset==summary['frames']
        aggregate=read(stage/'meta/stats.json')
        for key,data in zip(['observation.state','action'],arrays):
            x=np.concatenate(data)
            for field in ['min','max','mean','std']:assert np.allclose(getattr(x,field)(axis=0),aggregate[key][field],atol=1e-6)
        validation=dict(status='passed',episodes=nr+ne,frames=offset,real=nr,ego=ne,active_sides=sides,source_labels_exact=True,next_frame_actions_exact=True,tool_offset_m=.145,videos=3*(nr+ne))
        write(stage/'validation.json',validation);write(stage/'dataset_manifest.json',dict(status='validated',task=task,recipe=dict(real=nr,ego=ne),variant='none' if none else 'normalized_r50',selection=selection,sources=output,summary=summary,validation=validation))
        stage.rename(dest);summaries.append(summary);write(work/'datasets_summary.json',summaries);print('BUILT',label,offset,flush=True)
    verify_relationships(task,selection)
    write(work/'cotrain_status.json',dict(state='built',task=task,datasets=len(summaries),recipe_relationship_validation='passed'))
    return summaries


def verify_relationships(task,selection):
    ro,eo=selection['real_order'],selection['ego_order'];assert set(ro[:20])<set(ro[:50])<set(ro[:100]);assert set(eo[:50])<set(eo[:80])<set(eo[:100])
    shared={};manifests={};count=0
    for nr,ne,none in RECIPES:
        root=OUT/name(task,nr,ne,none);m=read(root/'dataset_manifest.json');manifests[nr,ne,none]=m
        assert [r['episode'] for r in m['sources'] if r['domain']=='real']==ro[:nr]
        assert [r['episode'] for r in m['sources'] if r['domain']=='ego']==eo[:ne]
        for i,rec in enumerate(m['sources']):
            table=pq.read_table(root/f'data/chunk-000/file-{i:03d}.parquet');payload=[np.asarray(table[key].to_pylist(),np.float32).tobytes() for key in ['observation.state','action']]
            key=(rec['domain'],rec['episode'],'raw' if none and rec['domain']=='ego' else 'calibrated');digest=hashlib.sha256(b''.join(payload)).hexdigest()
            if key in shared:assert shared[key]==digest
            else:shared[key]=digest
            count+=1
    for nr,ne,none in RECIPES:
        if not none:continue
        a=manifests[nr,ne,False];z=manifests[nr,ne,True]
        assert [(r['domain'],r['episode']) for r in a['sources']]==[(r['domain'],r['episode']) for r in z['sources']]
        for i,rec in enumerate(a['sources']):
            old=pq.read_table(OUT/name(task,nr,ne,False)/f'data/chunk-000/file-{i:03d}.parquet');raw=pq.read_table(OUT/name(task,nr,ne,True)/f'data/chunk-000/file-{i:03d}.parquet')
            for col in old.column_names:
                if rec['domain']=='real' or col not in ['observation.state','action']:assert old[col].equals(raw[col])
            if rec['domain']=='ego':
                for col in ['observation.state','action']:
                    aa=np.asarray(old[col].to_pylist());bb=np.asarray(raw[col].to_pylist())
                    for side in selection['active_sides']:
                        off=7 if side=='left' else 15;np.testing.assert_array_equal(aa[:,off],bb[:,off])
                assert not old['observation.state'].equals(raw['observation.state'])
    report=dict(status='passed',task=task,datasets=9,episode_payloads_checked=count,real20_subset_real50_subset_real100=True,ego50_subset_ego80_subset_ego100=True,mixed_and_real_only_same_real_ids=True,none_and_corrected_same_ids=True,real_labels_identical_across_recipes=True,none_changes_only_ego_pose=True)
    write(BASE/task/'recipe_relationship_validation.json',report)
    for nr,ne,none in RECIPES:write(OUT/name(task,nr,ne,none)/'recipe_relationship_validation.json',report)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tasks',nargs='+',default=list(TASKS));args=ap.parse_args();signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(BASE/'cotrain_pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);all_summaries=[]
    try:
        for task in args.tasks:
            write(BASE/'cotrain_pipeline_status.json',dict(state='running',task=task,stage='build',completed_datasets=len(all_summaries)))
            summaries=build(task);all_summaries.extend(summaries);write(BASE/'datasets_summary.json',all_summaries)
            command=[str(ROOT/'thirdparty/openpi/.venv/bin/python'),'-u','scripts/validate_piper_cotrain_1122_loader.py','--task',task]
            with (BASE/task/'cotrain_loader.log').open('a') as log:subprocess.run(command,cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,check=True)
        write(BASE/'cotrain_pipeline_status.json',dict(state='complete',tasks=args.tasks,datasets=len(all_summaries)))
        print('COTRAIN COMPLETE',len(all_summaries),flush=True)
    except Exception:
        write(BASE/'cotrain_pipeline_status.json',dict(state='failed',task=task,traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
