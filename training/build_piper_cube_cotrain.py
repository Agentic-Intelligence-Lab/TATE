"""Build Piper-real / ARX-ego LeRobot EEF recipes with explicit frame provenance."""
import concurrent.futures
import copy
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import imageio_ffmpeg
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from evaluation.loaders.eef_json import load_eef_json
from training import build_arx_cotrain_datasets as b
from scripts.piper_cube_bridge import sha, read, write

ROOT=Path('/mnt/data/xule/TATE')
WORK=ROOT/'outputs/piper_cube_1106'
OUT=ROOT/'outputs/lerobot'
EGO=Path('/mnt/data/xule/Data_TATE_1103/cube_1106')
PROMPT='pick the cube and stack it on the blue plate'
RECIPES=[(100,0,False),(80,20,False),(60,40,False),(50,50,False),(40,60,False),(20,80,False),(50,50,True)]
MASK=b.eef_mask(('right',))
BASE_SOURCE_VIDEO=b.source_video
MAX_EGO=80
DATASET_LABEL='piper_cube_1106'
EGO_FIRST_NAMING=False
VIDEO_WORK=WORK
EXPECTED_TOOL_CONFIG=None


def dataset_name(nr,ne,none):
    recipe=f'e{ne}r{nr}' if EGO_FIRST_NAMING else f'r{nr}e{ne}'
    return DATASET_LABEL+'_'+recipe+('_none' if none else '')


def stat(x):
    return {k:getattr(x,k)(axis=0).tolist() for k in ['min','max','mean','std']}|{'count':[len(x)]}


def video_check(path,frames):
    cap=cv2.VideoCapture(str(path));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS);ok,im=cap.read();cap.release()
    assert ok and im.shape==(480,640,3) and n==frames,(str(path),n,frames)
    return fps


def normalize_video(job):
    src,dst,frames=job
    if not dst.exists():
        dst.parent.mkdir(parents=True,exist_ok=True)
        tmp=dst.with_name(dst.stem+'.building.mp4')
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-hide_banner','-loglevel','error','-y','-threads','1','-i',str(src),'-map','0:v:0','-an','-vf','setpts=N/(30*TB)','-r','30','-fps_mode','cfr','-c:v','libx264','-threads','1','-preset','veryfast','-crf','18',str(tmp)],check=True)
        assert abs(video_check(tmp,frames)-30)<1e-6
        tmp.replace(dst)
    assert abs(video_check(dst,frames)-30)<1e-6
    return str(dst)


def vectors(pose,g):
    x=np.tile(np.r_[b.CANONICAL_ARM,b.CANONICAL_ARM],(len(pose),1))
    x[:,8:15]=pose;x[:,15]=g
    x[:,11:15]=b.continuous_quaternions(x[:,11:15])
    x=x.astype(np.float32)
    assert np.isfinite(x).all() and np.max(abs(np.linalg.norm(x[:,11:15],axis=1)-1))<1e-6
    return x


def run():
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(WORK/'cotrain.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        main()
    except Exception:
        write(WORK/'cotrain_status.json',dict(state='failed',traceback=traceback.format_exc()));raise


def main():
    write(WORK/'cotrain_status.json',dict(state='running',stage='preflight',pid=os.getpid()))
    piper=Path(read(WORK/'source_audit.json')['piper_root'])
    split=read(WORK/'split.json');rr=split['target']['50'];ro=rr['train_episodes']+rr['holdout_episodes']
    healthy=[r for r in read(WORK/'ego_health.json') if r['frames']==r['valid_frames']]
    eo=np.random.default_rng(1107).permutation([r['episode'] for r in healthy]).tolist()
    assert len(ro)==100 and len(set(ro))==100 and len(eo)>=MAX_EGO
    model=WORK/'tray_normalized/r50/model.json';seals=read(model.parent/'prediction_seals.json')
    assert sha(model)==seals['model_sha256']
    if EXPECTED_TOOL_CONFIG is not None:
        provenance=read(model)['provenance']
        assert provenance['target_reference_point']=='grasp_center_tcp'
        assert provenance['tool_transform']==EXPECTED_TOOL_CONFIG
        assert read(WORK/'tool_transform.json')==EXPECTED_TOOL_CONFIG
    selection=dict(seed=1107,real_order=ro,ego_order=eo,healthy_ego=len(eo),real_order_policy='r50 calibration IDs first, then heldout IDs; nested recipe prefixes',calibration_episodes=rr['train_episodes'],ego_sampling='nested random prefixes',model=str(model),model_sha256=sha(model),task=PROMPT)
    selection.update(maximum_ego_used=MAX_EGO,tool_transform=EXPECTED_TOOL_CONFIG,dataset_label=DATASET_LABEL)
    write(WORK/'cotrain_selection.json',selection)
    health={r['episode']:r for r in healthy};cache={};video_jobs=[]
    for domain,ids in [('real',ro),('ego',eo[:MAX_EGO])]:
        for ep in ids:
            if domain=='real':
                z=np.load(WORK/f'piper_native/episode_{ep:06d}.npz')
                tabpath=piper/f'data/chunk-000/episode_{ep:06d}.parquet';tab=pq.read_table(tabpath)
                pose=z['pose_xyzw'];g=z['gripper_binary'];t=z['times'];assert z['valid'].all() and len(pose)==len(tab)
                assert np.array_equal(g,(np.asarray(tab['observation.state'].to_pylist())[:,13]<.08).astype(int))
                if EXPECTED_TOOL_CONFIG is not None:
                    from correction.piper_tcp import flange_to_tcp
                    assert str(z['reference_point'])=='grasp_center_tcp'
                    np.testing.assert_allclose(pose,flange_to_tcp(z['flange_pose_xyzw']),atol=1e-13)
                frame='piper_right_base';path=WORK/f'piper_native/episode_{ep:06d}.npz'
            else:
                path=model.parent/f'corrected_native/episode_{ep:06d}.npz';assert sha(path)==seals['native_sha256'][path.name]
                z=np.load(path);pose=z['pose_xyzw'];g=z['gripper_binary'];t=z['timestamps_s'];assert z['valid'].all()
                raw=Path(health[ep]['source_path']);assert sha(raw)==health[ep]['source_sha256'] and raw.name=='eef_raw.json'
                tr=load_eef_json(raw,ep);arm=tr.sides['right'];assert arm.valid.all() and np.array_equal(g,arm.gripper_binary)
                assert np.allclose(t,tr.timestamps_s,atol=1e-8)
                tabpath=EGO/f'data/chunk-000/file-{ep:03d}.parquet';tab=pq.read_table(tabpath)
                assert len(tab)==len(pose)
                frame='piper_right_base'
                cache['raw',ep]=(vectors(arm.pose_xyzw,arm.gripper_binary),t,dict(domain='ego',episode=ep,eef_path=str(raw),eef_sha256=sha(raw),coordinate_frame=arm.frame_name,source_parquet=str(tabpath),source_sha256=sha(tabpath),source_frames=len(pose)))
            v=vectors(pose,g);record=dict(domain=domain,episode=ep,eef_path=str(path),eef_sha256=sha(path),coordinate_frame=frame,source_parquet=str(tabpath),source_sha256=sha(tabpath),source_frames=len(v))
            cache[domain,ep]=(v,t,record)
            for key in b.VIDEO_KEYS:
                if domain=='real':
                    alias={'observation.images.left':'observation.images.left_wrist','observation.images.right':'observation.images.right_wrist'}.get(key,key)
                    src=piper/f'videos/chunk-000/{alias}/episode_{ep:06d}.mp4';video_check(src,len(v))
                    dst=VIDEO_WORK/f'cotrain_video_cache/{key}/episode_{ep:06d}.mp4';video_jobs.append((src,dst,len(v)))
                else:
                    assert abs(video_check(BASE_SOURCE_VIDEO(EGO,key,ep),len(v))-30)<1e-4
    print('PREFLIGHT',len(ro),len(eo),'video jobs',len(video_jobs),flush=True)
    write(WORK/'cotrain_status.json',dict(state='running',stage='video_timebase',jobs=len(video_jobs)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i,_ in enumerate(pool.map(normalize_video,video_jobs)):
            if i%30==0:print('VIDEOS',i,len(video_jobs),flush=True)
    def resolve_video(root,key,ep):
        return VIDEO_WORK/f'cotrain_video_cache/{key}/episode_{ep:06d}.mp4' if root==piper else BASE_SOURCE_VIDEO(root,key,ep)
    b.source_video=resolve_video
    info=read(EGO/'meta/info.json');summaries=[]
    for nr,ne,none in RECIPES:
        name=dataset_name(nr,ne,none)
        dest=OUT/name;stage=dest.with_name(name+'.building')
        if dest.exists():
            m=read(dest/'dataset_manifest.json');assert m['status']=='validated' and m['selection']==selection;summaries.append(m['summary']);continue
        assert not stage.exists(),f'Inspect incomplete staging directory: {stage}'
        write(WORK/'cotrain_status.json',dict(state='running',stage='build',dataset=name,completed=len(summaries)))
        spec=b.TaskSpec(name,'piper_cube_1106','none' if none else 'tray_normalized_r50',PROMPT,('right',),piper,model.parent)
        writer=b.DatasetWriter(stage,info,spec,'train','nodropout','head',eo[:ne],ro[:nr],MASK,'all train; nested source IDs',False)
        records=[];epstats=[]
        for domain,ids in [('ego',eo[:ne]),('real',ro[:nr])]:
            for ep in ids:
                v,t,rec=cache['raw' if domain=='ego' and none else domain,ep];n=len(v)
                writer.add(source=domain,source_root=piper if domain=='real' else EGO,source_episode=ep,selected=np.arange(n-1),source_length=n,state=v[:-1],action=v[1:],source_frame_index=np.arange(n-1),image_mask=np.tile([1,0,0] if domain=='ego' else [1,1,1],(n-1,1)).astype(bool))
                i=len(records);path=stage/f'data/chunk-000/file-{i:03d}.parquet';table=pq.read_table(path)
                table=table.append_column('policy.source_timestamp_s',pa.array(t[:-1],type=pa.float64()));pq.write_table(table,path,compression='zstd')
                records.append(dict(output_episode=i,**rec));epstats.append(dict(episode_index=i,stats={'observation.state':stat(v[:-1]),'action':stat(v[1:])}))
        summary=writer.finish();summary['dataset']=str(dest)
        meta=read(stage/'meta/info.json');meta['robot_type']='piper_right_eef_arx_ego_cotrain';meta['total_videos']=3*(nr+ne)
        meta['features']['policy.source_timestamp_s']={'dtype':'float64','shape':[1],'names':None}
        contract=meta['arx_eef'];contract.update(coordinate_frame='domain dependent; real=piper_right_base, ego=right_flange_zero' if none else 'piper_right_base',gripper='binary: 0=open,1=closed; Piper width <0.08 m closed; ego original grasp state',layout_compatibility='16D existing EEF loader; active right arm only')
        meta['cross_embodiment']=dict(ego_correction='none' if none else 'tray_normalized_r50',none_retains_raw_ego_frame=none,frames={d:('right_flange_zero' if none and d=='ego' else 'piper_right_base') for d in ['real','ego']},video_timing='30 fps by source frame index; Piper re-encoded with setpts=N/(30*TB), no frame dropping; native observation times retained in policy.source_timestamp_s')
        if EXPECTED_TOOL_CONFIG is not None:
            meta['cross_embodiment'].update(reference_point='grasp_center_tcp',tool_transform=EXPECTED_TOOL_CONFIG,ego_raw_is_already_grasp_center=True)
            contract['reference_point']='grasp_center_tcp'
        write(stage/'meta/info.json',meta);b.write_jsonl(stage/'meta/episodes_stats.jsonl',epstats)
        prov=read(stage/'cotrain_provenance.json');prov.update(schema='tate.cross_embodiment_eef_cotrain',correction=None if none or not ne else str(model),correction_sha256=None if none or not ne else sha(model),ego_correction='none' if none else 'tray_normalized_r50',gripper_binary_threshold_raw=.08,gripper_binary_comparison='<',ego_gripper_binary_threshold_raw=None,camera_dropout=False,task_prompt=PROMPT,selection=selection,coordinate_frames=meta['cross_embodiment']['frames'],tool_transform=EXPECTED_TOOL_CONFIG,reference_point='grasp_center_tcp' if EXPECTED_TOOL_CONFIG else 'recorded_flange');write(stage/'cotrain_provenance.json',prov)
        offset=0;values=[]
        for i,rec in enumerate(records):
            domain=rec['domain'];ep=rec['episode'];v,t,_=cache['raw' if domain=='ego' and none else domain,ep]
            tab=pq.read_table(stage/f'data/chunk-000/file-{i:03d}.parquet');s=np.asarray(tab['observation.state'].to_pylist(),np.float32);a=np.asarray(tab['action'].to_pylist(),np.float32)
            assert np.array_equal(s,v[:-1]) and np.array_equal(a,v[1:]) and np.array_equal(a[:-1],s[1:])
            assert np.array_equal(tab['policy.source_timestamp_s'].to_pylist(),t[:-1])
            assert np.all(np.asarray(tab['policy.state_mask'].to_pylist())==MASK) and tab['policy.state_mask'].equals(tab['policy.action_mask'])
            assert np.all(np.asarray(tab['policy.image_mask'].to_pylist())==([1,0,0] if domain=='ego' else [1,1,1]))
            assert set(tab['policy.domain'].to_pylist())=={0 if domain=='ego' else 1}
            assert np.array_equal(tab['index'].to_pylist(),np.arange(offset,offset+len(s)));offset+=len(s)
            assert np.all(s[:,:8]==b.CANONICAL_ARM)
            for key in b.VIDEO_KEYS:
                dst=stage/f'videos/{key}/chunk-000/file-{i:03d}.mp4';src=resolve_video(piper if domain=='real' else EGO,key,ep)
                assert dst.exists() and (os.path.samefile(src,dst) or sha(src)==sha(dst))
            values.append((s,a))
        assert len(records)==nr+ne and offset==summary['frames']
        aggregate=read(stage/'meta/stats.json')
        for k,key in enumerate(['observation.state','action']):
            x=np.concatenate([v[k] for v in values])
            for field in ['min','max','mean','std']:assert np.allclose(getattr(x,field)(axis=0),aggregate[key][field],atol=1e-6)
        validation=dict(status='passed',episodes=nr+ne,frames=offset,real=nr,ego=ne,source_labels_exact=True,action_alignment='next source frame',complete_valid_ego_only=True,videos=3*(nr+ne))
        write(stage/'validation.json',validation);write(stage/'dataset_manifest.json',dict(status='validated',recipe=dict(real=nr,ego=ne),variant='none' if none else 'tray_normalized_r50',selection=selection,sources=records,summary=summary,validation=validation))
        stage.rename(dest);summaries.append(summary);write(WORK/'datasets_summary.json',summaries);print('BUILT',name,offset,flush=True)
    controls=[]
    for nr,ne,none in RECIPES:
        if not none:continue
        regular=OUT/dataset_name(nr,ne,False);control=OUT/dataset_name(nr,ne,True)
        rm=read(regular/'dataset_manifest.json');cm=read(control/'dataset_manifest.json')
        assert [(r['domain'],r['episode']) for r in rm['sources']]==[(r['domain'],r['episode']) for r in cm['sources']]
        for i,rec in enumerate(rm['sources']):
            a=pq.read_table(regular/f'data/chunk-000/file-{i:03d}.parquet');z=pq.read_table(control/f'data/chunk-000/file-{i:03d}.parquet')
            for col in a.column_names:
                if rec['domain']=='real' or col not in ['observation.state','action']:assert a[col].equals(z[col])
            if rec['domain']=='ego':assert not a['observation.state'].equals(z['observation.state'])
        controls.append(dict(real=nr,ego=ne,status='passed'))
    write(WORK/'none_control_validation.json',dict(status='passed',controls=controls))
    write(WORK/'cotrain_status.json',dict(state='built',datasets=len(summaries),none_control_same_source_ids_and_real_labels=True))


if __name__=='__main__':run()
