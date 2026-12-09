"""Build e0r50 from exact r50 reference IDs, and e0r20 sampled within them."""
import fcntl,hashlib,json,os,signal,subprocess,sys,time,traceback
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np,pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from training import build_arx_cotrain_datasets as b

ROOT=Path('/mnt/data/xule/TATE');OUT=ROOT/'outputs/lerobot/local'
WORK=ROOT/'outputs/calibration_real_subsets_1109';SEED=1109
TASKS=[('cube_1106','cube','1106'),('bowl_1106','bowl','1106'),('hanging_1106','hanging','1106'),('drawer_1103','drawer','1103'),('cola_1103','cola','1103')]


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');q.replace(p)
def stats(x):return {k:getattr(x,k)(axis=0).tolist() for k in ['min','max','mean','std']}|{'count':[len(x)]}


def reference(label,batch):
    suffix='_e0r100' if batch=='1106' else '_r100e0'
    found=[p/(label+suffix) for p in [OUT,ROOT/'outputs/lerobot'] if (p/(label+suffix)/'dataset_manifest.json').exists()]
    assert len(found)==1,(label,found)
    return found[0]


def build_task(label,task,batch,fk):
    cal=ROOT/f'outputs/scenebridge_{batch}'/task;parent=reference(label,batch)
    pi=read(parent/'meta/info.json');pm=read(parent/'dataset_manifest.json')
    assert pm['status']=='validated'
    source=Path(pm['sources'][0]['source_root']);info=read(source/'meta/info.json')
    sides=pi['arx_eef']['active_sides'];mask=b.eef_mask(tuple(sides))
    prompt=json.loads((parent/'meta/tasks.jsonl').read_text())['task']
    threshold=-2.6 if task in ['cube','drawer','cola'] else -1.65
    models=sorted((cal/'r50').glob('model*.json'));seals=read(cal/'prediction_seals.json')['50'];refs=[];ids50=None
    for path in models:
        model=read(path);ids=model['provenance']['real_episode_ids'];assert len(ids)==len(set(ids))==50
        if ids50 is None:ids50=ids
        else:assert ids50==ids
        digest=sha(path)
        if 'models' in seals:assert digest==seals['models'][model['provenance']['side']]['sha256']
        else:assert digest==seals['model_sha256']
        refs.append(dict(path=str(path),sha256=digest,side=model['provenance'].get('side','right')))
    assert len(models)==(2 if len(sides)==2 else 1)
    assert ids50==read(cal/'split.json')['calibration']['50']['real_episode_ids']
    indices=sorted(np.random.default_rng(SEED).choice(50,size=20,replace=False).tolist())
    ids20=[ids50[i] for i in indices];assert len(set(ids20))==20 and set(ids20)<set(ids50)
    selection=dict(task=label,calibration_models=refs,r50_episode_ids=ids50,r20_episode_ids=ids20,r20_indices_in_r50=indices,r20_sampling_seed=SEED,r20_sampling='uniform without replacement from the exact 50 model reference episodes; stored in reference order',active_sides=sides,task_prompt=prompt,source_root=str(source),label_source='saved real_native calibration FK and recorded gripper preprocessing',reference_dataset=str(parent))
    write(WORK/(label+'_selection.json'),selection)
    audit={r['episode']:r for r in read(cal/'real_audit.json')};cache={};exceptions=[]
    for ep in ids50:
        path=source/f'data/chunk-000/file-{ep:03d}.parquet';native=cal/f'real_native/episode_{ep:06d}.npz'
        tab=pq.read_table(path);j=np.asarray(tab['observation.state'].to_pylist(),np.float32);n=len(tab)
        assert sha(path)==audit[ep]['sha256'] and b.source_episode_index(tab,path)==ep
        assert np.array_equal(tab['frame_index'].to_pylist(),np.arange(n))
        z=np.load(native);values=b.apply_arm_mask(z['values'],mask).astype(np.float32)
        direct=b.apply_arm_mask(b.joints_to_eef(j,fk,gripper_threshold=threshold),mask)
        assert len(values)==n and np.isfinite(values).all()
        debounce={}
        for side in sides:
            off=0 if side=='left' else 8;col=6 if side=='left' else 13
            assert np.max(abs(values[:,off:off+3]-direct[:,off:off+3]))<1e-6
            assert np.max((Rotation.from_quat(values[:,off+3:off+7]).inv()*Rotation.from_quat(direct[:,off+3:off+7])).magnitude())<1e-6
            raw=(j[:,col]>threshold).astype(np.int8);changed=int(np.sum(values[:,off+7]!=raw))
            expected=audit[ep].get('gripper_debounce',{}).get(side,{}).get('debounced_frames',0)
            assert changed==expected,(label,ep,side,changed,expected)
            assert audit[ep].get('phase_ok',audit[ep].get('arms',{}).get(side,{}).get('phase_ok',False))
            debounce[side]=changed
            if changed:exceptions.append(dict(episode=ep,side=side,debounced_frames=changed,in_r20=ep in ids20))
        for off in [3,11]:values[:,off:off+4]=b.continuous_quaternions(values[:,off:off+4])
        for key in b.VIDEO_KEYS:
            video=b.source_video(source,key,ep);cap=cv2.VideoCapture(str(video));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));ok,_=cap.read();cap.release();assert ok and count>=n,(video,count,n)
        record=dict(domain='real',episode=ep,source_root=str(source),source_parquet=str(path),source_sha256=sha(path),source_frames=n,calibration_native_path=str(native),calibration_native_sha256=sha(native),gripper_debounce_frames=debounce)
        cache[ep]=(values,record)
    selection['calibration_gripper_exceptions']=exceptions;write(WORK/(label+'_selection.json'),selection)
    summaries=[]
    for count,selected in [(20,ids20),(50,ids50)]:
        name=label+f'_e0r{count}';dest=OUT/name;staging=dest.with_name(dest.name+'.building')
        if dest.exists():
            man=read(dest/'dataset_manifest.json');assert man['status']=='validated' and man['selection']==selection and man['selected_real_episode_ids']==selected
            summaries.append(man['summary']);continue
        if staging.exists():raise FileExistsError(staging)
        spec=b.TaskSpec(name,'calibration_real_subsets','real',prompt,tuple(sides),source,source)
        writer=b.DatasetWriter(staging,info,spec,'train','nodropout','head',[],selected,mask,'exact r50 calibration reference IDs; e0r20 uniform seed1109 subset; all train',False,real_gripper_threshold=threshold)
        records=[];es=[]
        for ep in selected:
            v,record=cache[ep];n=len(v);writer.add(source='real',source_root=source,source_episode=ep,selected=np.arange(n-1),source_length=n,state=v[:-1],action=v[1:],source_frame_index=np.arange(n-1),image_mask=np.ones((n-1,3),bool))
            records.append(dict(output_episode=len(records),**record));es.append(dict(episode_index=len(es),stats={'observation.state':stats(v[:-1]),'action':stats(v[1:])}))
        summary=writer.finish();summary['dataset']=str(dest)
        meta=read(staging/'meta/info.json');meta['total_videos']=3*count;meta['arx_eef']['gripper']=f'binary, raw > {threshold:g} closed, with recorded calibration-native debounce exceptions';write(staging/'meta/info.json',meta)
        b.write_jsonl(staging/'meta/episodes_stats.jsonl',es)
        prov=read(staging/'cotrain_provenance.json');prov.update(correction=None,correction_models={},ego_correction_real_count=None,calibration_reference_models=refs,calibration_real_ids=ids50,real_selected_episode_ids=selected,real_label_source=selection['label_source'],gripper_binary_comparison='>',calibration_gripper_exceptions=[r for r in exceptions if r['episode'] in selected],camera_dropout=False,selection_file=str(WORK/(label+'_selection.json')));write(staging/'cotrain_provenance.json',prov)
        arrays={'observation.state':[],'action':[]};offset=0;largest_pos=largest_rot=0.
        for i,ep in enumerate(selected):
            tab=pq.read_table(staging/f'data/chunk-000/file-{i:03d}.parquet');v=cache[ep][0]
            s=np.asarray(tab['observation.state'].to_pylist(),np.float32);a=np.asarray(tab['action'].to_pylist(),np.float32)
            assert np.array_equal(s,v[:-1]) and np.array_equal(a,v[1:]) and np.array_equal(a[:-1],s[1:])
            assert np.isfinite(s).all() and np.isfinite(a).all()
            assert set(tab['policy.domain'].to_pylist())=={1} and set(tab['policy.source_episode_index'].to_pylist())=={ep}
            assert np.all(np.asarray(tab['policy.image_mask'].to_pylist())==[True,True,True])
            assert np.all(np.asarray(tab['policy.state_mask'].to_pylist())==mask) and tab['policy.state_mask'].equals(tab['policy.action_mask'])
            assert np.array_equal(tab['policy.source_frame_index'].to_pylist(),np.arange(len(s)))
            assert np.array_equal(tab['index'].to_pylist(),np.arange(offset,offset+len(s)));offset+=len(s)
            native=np.load(cache[ep][1]['calibration_native_path'])['values'];full=np.vstack([s,a[-1]])
            for side in sides:
                off=0 if side=='left' else 8
                dp=float(np.max(abs(full[:,off:off+3]-native[:,off:off+3])));dr=float(np.max((Rotation.from_quat(full[:,off+3:off+7]).inv()*Rotation.from_quat(native[:,off+3:off+7])).magnitude()))
                assert dp<1e-6 and dr<1e-6;largest_pos=max(largest_pos,dp);largest_rot=max(largest_rot,dr)
                assert np.array_equal(full[:,off+7],native[:,off+7])
            for off in [3,11]:assert np.max(abs(np.linalg.norm(full[:,off:off+4],axis=1)-1))<1e-6
            for key in b.VIDEO_KEYS:
                dst=staging/'videos'/key/'chunk-000'/f'file-{i:03d}.mp4';src=b.source_video(source,key,ep)
                assert os.path.samefile(dst,src) or sha(dst)==sha(src)
            for key,x in [('observation.state',s),('action',a)]:
                arrays[key].append(x)
                for metric in ['min','max','mean','std']:assert np.allclose(getattr(x,metric)(axis=0),es[i]['stats'][key][metric],atol=1e-6)
        assert summary['episodes']==count and summary['frames']==offset and summary['counts']['ego']['episodes']==0
        assert len(list((staging/'data').rglob('*.parquet')))==count and len(list((staging/'videos').rglob('*.mp4')))==count*3
        assert meta['splits']=={'train':f'0:{count}'}
        ss=read(staging/'meta/stats.json')
        for key,aa in arrays.items():
            x=np.concatenate(aa);assert ss[key]['count']==[offset]
            for metric in ['min','max','mean','std']:assert np.allclose(getattr(x,metric)(axis=0),ss[key][metric],atol=1e-6)
        validation=dict(status='passed',episodes=count,real=count,ego=0,frames=offset,videos=count*3,all_real_ids_from_calibration50=True,r50_exact_calibration_ids=(count==50),r20_uniform_subset=(count==20),max_position_export_error_m=largest_pos,max_rotation_export_error_rad=largest_rot,calibration_gripper_labels_preserved=True,image_mask=[True,True,True],active_sides=sides)
        write(staging/'validation.json',validation)
        write(staging/'dataset_manifest.json',dict(status='validated',task=label,recipe=dict(real=count,ego=0),selected_real_episode_ids=selected,selection=selection,sources=records,summary=summary,validation=validation,builder=str(Path(__file__).resolve()),builder_sha256=sha(Path(__file__).resolve())))
        staging.rename(dest);summaries.append(summary);print('BUILT',name,offset,flush=True)
    return summaries


if __name__=='__main__':
    WORK.mkdir(parents=True,exist_ok=True);OUT.mkdir(exist_ok=True);signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(WORK/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        fk=b.ArxForwardKinematics(b.DEFAULT_SCENE,b.DEFAULT_CALIBRATION);summaries=[]
        for label,task,batch in TASKS:
            write(WORK/'status.json',dict(state='running',stage='build_validate',task=label,completed_datasets=len(summaries),pid=os.getpid()))
            summaries.extend(build_task(label,task,batch,fk));write(WORK/'datasets_summary.json',summaries)
        write(WORK/'status.json',dict(state='running',stage='loader_validation',datasets=len(summaries),pid=os.getpid()))
        env=dict(os.environ,HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        subprocess.run([str(ROOT/'thirdparty/openpi/.venv/bin/python'),'-u','scripts/validate_real_subsets_loader.py','--work-dir',str(WORK)],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,check=True)
        loader=read(WORK/'loader_validation.json');assert loader['status']=='passed' and len(loader['datasets'])==10
        lines=['# 五任务纯真机校正样本子集','',f'服务器输出：`{OUT}`。每任务 e0r50 精确使用 r50 模型记录的 50 条真机 episode；e0r20 使用随机种子 {SEED} 从该 50 条中不放回选择 20 条，并按参考集合的顺序导出。无样本替换、全部 train split、三路相机输入、无 camera dropout。','',
               '使用校正阶段缓存的原生真机 FK 和夹爪标签。cola 原始 episode 196 的左夹爪在校正阶段做过 8 帧去抖；本次保留相同标签，未将其替换为其他样本。','',
               '| 数据集 | 真机 | ego | 帧数 |','|---|---:|---:|---:|']
        for s in summaries:lines.append(f"| {Path(s['dataset']).name} | {s['episodes']} | 0 | {s['frames']} |")
        lines+=['','## 样本 ID','']
        for label,_,_ in TASKS:
            selection=read(WORK/(label+'_selection.json'));lines += [f'### {label}','',f"r50: `{selection['r50_episode_ids']}`",'',f"r20: `{selection['r20_episode_ids']}`",'']
        lines+=['已验证模型校验值与左右臂参考一致性、源 parquet 校验值、原始关节 FK、缓存校正参考标签、逐帧状态与下一帧动作、索引/掩码/视频、逐 episode 和全局统计，以及实际 LeRobotDataset 解码加载。','']
        (WORK/'report.md').write_text('\n'.join(lines));write(WORK/'status.json',dict(state='complete',datasets=10,loader_validation='passed',finished_at=time.time()));print('COMPLETE 10 datasets',flush=True)
    except Exception:
        write(WORK/'status.json',dict(state='failed',traceback=traceback.format_exc(),finished_at=time.time()));raise
