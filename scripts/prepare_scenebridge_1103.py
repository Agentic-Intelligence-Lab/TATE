"""Audit alternating real/ego episodes and launch isolated WiLoR extraction."""
import json, os, subprocess
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import yaml, cv2
ROOT=Path('/mnt/data/xule/TATE'); OUT=ROOT/'outputs/scenebridge_1103'
OUT.mkdir(exist_ok=True)
jobs=[]
for gpu,task in enumerate(['cube','bowl']):
    src=Path('/mnt/data/xule/Data_TATE_1103')/(task+'1103'); work=OUT/task; work.mkdir(exist_ok=True)
    assert json.loads((src/'meta/info.json').read_text())['total_episodes']==240
    audit=[]
    for ep in range(240):
        tab=pq.read_table(src/f'data/chunk-000/file-{ep:03d}.parquet'); s=np.array(tab['observation.state'].to_pylist())
        span=float(np.linalg.norm(np.ptp(s[:,7:13],axis=0))); grip=float(np.ptp(s[:,13])); kind='real' if span>.1 and grip>1 else 'ego'
        assert kind==('real' if ep%2==0 else 'ego'),(task,ep,span,grip)
        audit.append(dict(episode=ep,domain=kind,frames=len(tab),joint_span=span,gripper_span=grip))
    (work/'pairing.json').write_text(json.dumps(dict(pairs=[dict(pair_id=i,real_episode=2*i,ego_episode=2*i+1) for i in range(120)],audit=audit),indent=2))
    ims=[]
    for ep in [0,1,60,61,120,121,238,239]:
        cap=cv2.VideoCapture(str(src/f'videos/observation.images.head/chunk-000/file-{ep:03d}.mp4'));ok,im=cap.read();cap.release();assert ok
        cv2.putText(im,f'{task} {ep} {audit[ep]["domain"]}',(12,24),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2);ims.append(im)
    cv2.imwrite(str(work/'initial_audit.jpg'),np.vstack([np.hstack(ims[j:j+2]) for j in range(0,8,2)]))
    for worker in range(4):
        config=yaml.safe_load((ROOT/'outputs/cube_1027/expanded_w0.yaml').read_text())
        config['experiment_id']=f'w{worker}'; config['source']['ego_dataset']=str(src)
        config['outputs']=dict(cache_root=str(work/'wilor_cache'),experiment_root=str(work/'preprocess'))
        path=work/f'w{worker}.yaml'; path.write_text(yaml.safe_dump(config))
        command=['/mnt/data/envs/lifego/bin/python','-m','preprocess.batch_preprocess','--config',str(path),'--episodes',','.join(str(2*i+1) for i in range(worker,120,4)),'--stages','wilor,eef']
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with (work/f'w{worker}.log').open('w') as log:
            p=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        jobs.append(dict(task=task,worker=worker,pid=p.pid,command=command))
(OUT/'jobs.json').write_text(json.dumps(jobs,indent=2));print(json.dumps(jobs,indent=2))
