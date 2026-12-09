"""Audit the new front-facing single-arm batch and supervise one GPU lane."""
import fcntl,json,os,signal,subprocess,time,traceback,hashlib
from pathlib import Path
import cv2,numpy as np,pyarrow.parquet as pq,yaml

ROOT=Path('/mnt/data/xule/TATE');BASE=ROOT/'outputs/scenebridge_1106'
SOURCE=ROOT.parent/'Data_TATE_1103';PY='/mnt/data/envs/lifego/bin/python'
TASKS=['cube','bowl','hanging']


def write(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)


def prepare(task):
    work=BASE/task;work.mkdir(parents=True,exist_ok=True);src=SOURCE/(task+'_1106')
    info=json.loads((src/'meta/info.json').read_text());assert info['total_episodes']==240
    audit=[]
    for ep in range(240):
        tab=pq.read_table(src/f'data/chunk-000/file-{ep:03d}.parquet');s=np.asarray(tab['observation.state'].to_pylist())
        assert s.shape==(len(tab),14) and np.isfinite(s).all()
        assert set(tab['episode_index'].to_pylist())=={ep}
        assert np.array_equal(tab['frame_index'].to_pylist(),np.arange(len(tab)))
        assert np.all(np.diff(np.asarray(tab['timestamp'].to_pylist()))>0)
        span=float(np.linalg.norm(np.ptp(s[:,7:13],axis=0)));grip=float(np.ptp(s[:,13]))
        domain='real' if span>.1 and grip>1 else 'ego'
        for key in ['head','left','right']:
            assert (src/f'videos/observation.images.{key}/chunk-000/file-{ep:03d}.mp4').is_file()
        audit.append(dict(episode=ep,domain=domain,frames=len(tab),right_joint_span=span,gripper_span=grip,left_initial_joints=s[0,:7].tolist(),left_joint_span=float(np.linalg.norm(np.ptp(s[:,:6],axis=0)))))
    pairs=[]
    for i in range(120):
        adjacent=audit[2*i:2*i+2];assert {r['domain'] for r in adjacent}=={'real','ego'},(task,i,adjacent)
        pairs.append(dict(pair_id=i,real_episode=next(r['episode'] for r in adjacent if r['domain']=='real'),ego_episode=next(r['episode'] for r in adjacent if r['domain']=='ego')))
    write(work/'pairing.json',dict(pairs=pairs,audit=audit,reversed_pair_ids=[r['pair_id'] for r in pairs if r['real_episode']%2]))
    ims=[]
    for ep in [0,1,60,61,120,121,238,239]:
        cap=cv2.VideoCapture(str(src/f'videos/observation.images.head/chunk-000/file-{ep:03d}.mp4'));ok,im=cap.read();cap.release();assert ok
        cv2.putText(im,f'{task}_1106 {ep}',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2);ims.append(im)
    cv2.imwrite(str(work/'initial_audit.jpg'),np.vstack([np.hstack(ims[i:i+2]) for i in range(0,8,2)]))
    for worker in range(4):
        cfg=yaml.safe_load((ROOT/'outputs/cube_1027/expanded_w0.yaml').read_text())
        cfg['experiment_id']=f'w{worker}';cfg['source']['ego_dataset']=str(src)
        cfg['outputs']=dict(cache_root=str(work/'wilor_cache'),experiment_root=str(work/'preprocess'))
        cfg['trajectory'].update(active_sides=['right'],arm_mode='single_arm')
        (work/f'w{worker}.yaml').write_text(yaml.safe_dump(cfg))
    write(work/'preprocess_config.json',dict(active_sides=['right'],camera_calibration=str(ROOT/'cfg/preprocess/base/RealSenseD405.yaml'),camera_calibration_sha256=hashlib.sha256((ROOT/'cfg/preprocess/base/RealSenseD405.yaml').read_bytes()).hexdigest(),gpu=0,workers=4))
    print(task,'AUDITED 120 real + 120 ego',flush=True)


def run(task):
    work=BASE/task;state=work/'preprocess_status.json'
    pairs=json.loads((work/'pairing.json').read_text())['pairs']
    if state.exists() and json.loads(state.read_text())['state']=='complete':return
    try:
        for attempt in range(1,3):
            jobs=[]
            for worker in range(4):
                cmd=[PY,'-u','-m','preprocess.batch_preprocess','--config',str(work/f'w{worker}.yaml'),'--episodes',','.join(str(pairs[i]['ego_episode']) for i in range(worker,120,4)),'--stages','wilor,eef']
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
                with (work/f'w{worker}.log').open('a') as log:
                    p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                jobs.append(p)
            while any(p.poll() is None for p in jobs):
                ready=len(list((work/'preprocess').glob('*/artifacts/eef/*/episode_*/eef_raw.json')))
                write(state,dict(state='running',attempt=attempt,ready=ready,expected=120,workers=[p.pid for p in jobs],supervisor_pid=os.getpid(),updated_at=time.time()))
                time.sleep(15)
            codes=[p.returncode for p in jobs];ready=len(list((work/'preprocess').glob('*/artifacts/eef/*/episode_*/eef_raw.json')))
            if codes==[0]*4 and ready==120:
                write(state,dict(state='complete',ready=ready,expected=120,finished_at=time.time()));print(task,'PREPROCESS_COMPLETE',flush=True);return
        raise RuntimeError((task,codes,ready))
    except Exception:
        write(state,dict(state='failed',traceback=traceback.format_exc()));raise


if __name__=='__main__':
    BASE.mkdir(parents=True,exist_ok=True);signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(BASE/'preprocess.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for task in TASKS:prepare(task)
    for task in TASKS:run(task)
