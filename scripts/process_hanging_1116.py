"""Detached hanging_1116 audit, native SceneBridge evaluation and matched recipes."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path('/mnt/data/xule/TATE')
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
import pyarrow.parquet as pq
import yaml
from preprocess.batch.dataset import discover_episodes
from evaluation.loaders.eef_json import load_eef_json
from evaluation.events import extract_events,event_health
from training import build_arx_cotrain_datasets as b
from training.build_cotrain_1111 import build_recipe,RECIPES,read,write,sha

SOURCE=ROOT.parent/'Data_TATE_1103/hanging_1116'
BASE=ROOT/'outputs/scenebridge_1116'
WORK=BASE/'hanging'
COTRAIN=ROOT/'outputs/cotrain_1116'
OUT=ROOT/'outputs/lerobot/local'
PY='/mnt/data/envs/lifego/bin/python'
TRAIN=str(ROOT/'thirdparty/openpi/.venv/bin/python')


def status(stage,**kwargs):
    write(WORK/'pipeline_status.json',dict(state='running',stage=stage,pid=os.getpid(),updated_at=time.time(),**kwargs))


def stage(name,cmd):
    marker=WORK/(name+'_complete.json')
    if marker.exists():return
    status(name)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',JAX_PLATFORMS='cpu')
    with (WORK/(name+'.log')).open('a') as log:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        status(name,child_pid=proc.pid)
        code=proc.wait()
    if code:raise RuntimeError(f'{name}: exit {code}; see {name}.log')
    write(marker,dict(command=cmd,finished_at=time.time()))


def audit():
    info=read(SOURCE/'meta/info.json');assert info['total_episodes']==240 and info['fps']==30
    metadata=discover_episodes(SOURCE,'observation.images.head')
    assert [r.episode_index for r in metadata]==list(range(240))
    rows=[]
    for r in metadata:
        ep=r.episode_index
        assert r.data_path==SOURCE/f'data/chunk-000/file-{ep:03d}.parquet'
        assert r.video_path==SOURCE/f'videos/observation.images.head/chunk-000/file-{ep:03d}.mp4'
        assert abs(r.video_from_timestamp)<1e-9
        tab=pq.read_table(r.data_path);s=np.asarray(tab['observation.state'].to_pylist(),np.float32)
        action=np.asarray(tab['action'].to_pylist(),np.float32)
        assert len(s)==r.length and s.shape==(len(tab),14) and np.isfinite(s).all() and np.isfinite(action).all()
        assert set(tab['episode_index'].to_pylist())=={ep}
        assert np.array_equal(tab['frame_index'].to_pylist(),np.arange(len(tab)))
        t=np.asarray(tab['timestamp'].to_pylist());assert np.all(np.diff(t)>0)
        assert np.allclose(t-t[0],np.arange(len(tab))/30,atol=1e-5)
        span=float(np.linalg.norm(np.ptp(s[:,7:13],axis=0)));grip=float(np.ptp(s[:,13]))
        domain='real' if span>.1 and grip>1 else 'ego'
        for key in b.VIDEO_KEYS:
            video=b.source_video(SOURCE,key,ep);cap=cv2.VideoCapture(str(video))
            count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS);ok,_=cap.read();cap.release()
            assert ok and count==len(tab) and abs(fps-30)<.01,(ep,key,count,len(tab),fps)
        rows.append(dict(episode=ep,domain=domain,frames=len(tab),right_joint_span=span,gripper_span=grip,
                         source_sha256=sha(r.data_path),action_next_state_max_abs=float(np.max(abs(action[:-1]-s[1:])))))
    assert sum(r['frames'] for r in rows)==info['total_frames']
    pairs=[]
    for i in range(120):
        pair=rows[2*i:2*i+2];assert {x['domain'] for x in pair}=={'real','ego'},(i,pair)
        pairs.append(dict(pair_id=i,real_episode=next(x['episode'] for x in pair if x['domain']=='real'),
                          ego_episode=next(x['episode'] for x in pair if x['domain']=='ego')))
    write(WORK/'pairing.json',dict(pairs=pairs,audit=rows,reversed_pair_ids=[p['pair_id'] for p in pairs if p['real_episode']%2]))
    cfg=yaml.safe_load((ROOT/'outputs/scenebridge_1106/hanging/w0.yaml').read_text())
    for worker in range(4):
        cfg['experiment_id']=f'w{worker}';cfg['source']['ego_dataset']=str(SOURCE)
        cfg['outputs']=dict(cache_root=str(WORK/'wilor_cache'),experiment_root=str(WORK/'preprocess'))
        cfg['trajectory'].update(active_sides=['right'],arm_mode='single_arm')
        (WORK/f'w{worker}.yaml').write_text(yaml.safe_dump(cfg))
    write(WORK/'audit_complete.json',dict(status='passed',episodes=240,real=120,ego=120,frames=info['total_frames'],
                                        original_info_sha256=sha(SOURCE/'meta/info.json')))
    print('AUDITED 120 real + 120 ego',flush=True)


def preprocess():
    import scripts.prepare_single_arm_1106 as prep
    prep.BASE=BASE
    prep.run('hanging')


def make_datasets():
    model=WORK/'r50/model.json';seal=read(WORK/'prediction_seals.json')['50']
    assert sha(model)==seal['model_sha256']
    split=read(WORK/'split.json');pairs={r['pair_id']:r for r in read(WORK/'pairing.json')['pairs']}
    repairs={r['episode'] for r in read(WORK/'grasp_event_repairs.json')}
    audits={r['episode']:r for r in read(WORK/'ego_audit.json')}
    raudits={r['episode']:r for r in read(WORK/'real_audit.json')}
    healthy={ep for ep,a in audits.items() if ep not in repairs and a['event_health']['valid'] and a['valid_frames']==a['total_frames'] and f'episode_{ep:06d}.json' in seal['native_eef_sha256']}
    order=split['permutation_pair_ids'];real_order=[pairs[i]['real_episode'] for i in order if raudits[pairs[i]['real_episode']]['phase_ok']]
    ego_order=[pairs[i]['ego_episode'] for i in order if pairs[i]['ego_episode'] in healthy]
    r50=read(model)['provenance']['real_episode_ids'];assert r50==real_order[:50]
    r20=[r50[i] for i in sorted(np.random.default_rng(1109).choice(50,20,replace=False).tolist())]
    plan=dict(task='hanging',source_label='hanging_1116',output_label='hanging_1116',source_root=str(SOURCE),
              active_sides=['right'],task_prompt='hang the cup on the shelf',r100=real_order[:100],r50=r50,r20=r20,
              e100=ego_order[:100],e80=ego_order[:80],e50=ego_order[:50],r20_sampling_seed=1109,calibration_sampling_seed=1116,
              calibration_models=[dict(path=str(model),sha256=sha(model),side='right')],calibration_gripper_exceptions=[],
              parents={'ego100':str(WORK/'r50/corrected_eef')},healthy_ego=len(ego_order),healthy_real=len(real_order),
              excluded_ego_ids=sorted(set(audits)-healthy),excluded_event_repair_ids=sorted(repairs))
    write(COTRAIN/'hanging_selection.json',plan)
    assert len(plan['r100'])==100 and len(plan['e100'])==100,(len(real_order),len(ego_order))
    assert set(r20)<set(r50)<set(plan['r100'])
    cache={};mask=b.eef_mask(('right',))
    for ep in plan['r100']+plan['e100']:
        domain='real' if ep in plan['r100'] else 'ego';path=SOURCE/f'data/chunk-000/file-{ep:03d}.parquet'
        tab=pq.read_table(path);n=len(tab)
        rec=dict(domain=domain,episode=ep,source_root=str(SOURCE),source_parquet=str(path),source_sha256=sha(path),source_frames=n)
        if domain=='real':
            assert rec['source_sha256']==raudits[ep]['sha256']
            values=b.apply_arm_mask(np.load(WORK/f'real_native/episode_{ep:06d}.npz')['values'],mask).astype(np.float32)
            cache['real',ep]=(values,rec)
        else:
            original=Path(audits[ep]['path']);assert sha(original)==audits[ep]['sha256'] and original.name=='eef_raw.json'
            corrected=WORK/f'r50/corrected_eef/episode_{ep:06d}.json';assert sha(corrected)==seal['native_eef_sha256'][corrected.name]
            rec.update(original_eef_path=str(original),original_eef_sha256=sha(original),eef_path=str(corrected),eef_sha256=sha(corrected))
            for variant,eef in [('corrected',corrected),('none',original)]:
                tr=load_eef_json(eef,ep);a=tr.sides['right'];assert tr.n==n and a.valid.all()
                assert event_health(extract_events(tr,'right'),['open','close','open'])['valid']
                values=np.tile(np.r_[b.CANONICAL_ARM,b.CANONICAL_ARM],(n,1)).astype(np.float32)
                values[:,8:15]=a.pose_xyzw;values[:,15]=a.gripper_binary
                values[:,11:15]=b.continuous_quaternions(values[:,11:15])
                savedrec=dict(rec)
                if variant=='none':savedrec.update(eef_path=str(original),eef_sha256=sha(original),ego_correction='none')
                cache[variant,ep]=(values,savedrec)
            assert np.array_equal(cache['corrected',ep][0][:,15],cache['none',ep][0][:,15])
        if domain=='real':
            values[:,11:15]=b.continuous_quaternions(values[:,11:15])
    summaries=[]
    for ne,nr,none in RECIPES:
        status('datasets',completed=len(summaries),recipe=[ne,nr,none])
        summaries.append(build_recipe(plan,cache,OUT,COTRAIN,ne,nr,none))
        write(COTRAIN/'datasets_summary.json',summaries)
    assert len(summaries)==9


def main():
    WORK.mkdir(parents=True,exist_ok=True);COTRAIN.mkdir(parents=True,exist_ok=True)
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(WORK/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        if not (WORK/'audit_complete.json').exists():status('audit');audit()
        status('preprocess');preprocess()
        stage('geometry',[PY,'-u','scripts/extract_hanging_scene_1116.py','--tasks','hanging','--source',str(SOURCE),'--output-base',str(BASE),
                          '--hanging-target-roi','.15','.10','.55','.70'])
        assert all(r['healthy'] for r in read(WORK/'scene_audit.json'))
        assert all(r['phase_ok'] for r in read(WORK/'real_audit.json'))
        stage('calibration',[PY,'-u','scripts/run_scenebridge_1103.py','--task','hanging','--output-base',str(BASE),'--seed','1116'])
        stage('independent_validation',[PY,'-u','scripts/validate_scenebridge_1103.py','--tasks','hanging','--output-base',str(BASE)])
        stage('grasp_release',[PY,'-u','scripts/evaluate_hanging_events_1116.py','--tasks','hanging','--root',str(BASE),
                               '--output-dir',str(WORK/'grasp_release_r50'),'--include-release'])
        make_datasets()
        stage('loader_validation',[TRAIN,'-u','scripts/validate_cotrain_1116.py','--work-dir',str(COTRAIN),'--batch-label','1116'])
        write(COTRAIN/'status.json',dict(state='complete',datasets=9,finished_at=time.time()))
        write(WORK/'pipeline_status.json',dict(state='complete',datasets=9,finished_at=time.time()))
        print('COMPLETE hanging_1116: calibration + grasp/release + 9 datasets',flush=True)
    except Exception:
        write(WORK/'pipeline_status.json',dict(state='failed',traceback=traceback.format_exc(),updated_at=time.time()))
        raise


if __name__=='__main__':main()
