"""Frozen-split rank ablation; only evaluate first grasp-to-release phase."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R, RotationSpline, Slerp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from correction.unpaired_scene_bridge import SceneBridge
from evaluation.align import align_pair
from evaluation.events import extract_events, event_health
from evaluation.loaders.eef_json import load_eef_json
from evaluation.metrics import evaluate_pair_side
from evaluation.types import ArmTrajectory, DualArmTrajectory
from scripts.evaluate_five_task_corrections import compile_dtw
from scripts.paired_batch import load_pairs

RANKS=[1,2,4,6,8,12,16,32,47]
VARIANTS=['raw','mean_only']+[f'rank_{k}' for k in RANKS]
TASKS=[('cube','1106',['right']),('bowl','1106',['right']),('hanging','1106',['right']),
       ('cola','1103',['left','right']),('drawer','1103',['left','right'])]
CONFIG=dict(method='position_dtw',sample_count=200,max_invalid_gap_s=.25,
            segment=dict(start_event=1,end_event=2),dtw_window_ratio=None)
_DTW_READY=False


def read(path):return json.loads(path.read_text())


def write(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def packed(tr,side,expected):
    arm=tr.sides[side];ev=extract_events(tr,side)
    assert event_health(ev,expected)['valid']
    t=tr.timestamps_s;valid=np.flatnonzero(arm.valid)
    knots=t[[valid[0],*[e.frame_index for e in ev],valid[-1]]]
    assert np.all(np.diff(knots)>0)
    anchors=np.arange(len(knots));grid=np.linspace(0,len(knots)-1,20*(len(knots)-1)+1)
    phase=np.interp(t,knots,anchors);gridt=np.interp(grid,anchors,knots)
    pose=arm.pose_xyzw
    p=np.column_stack([np.interp(gridt,t[valid],pose[valid,k]) for k in range(3)])
    r=Slerp(t[valid],R.from_quat(pose[valid,3:]))(gridt).as_matrix()
    return dict(trajectory=tr,grid=grid,gridt=gridt,phase=phase,p=p,r=r)


def arm_run(repo_text,out_text,task,batch,side):
    global _DTW_READY
    repo,out=Path(repo_text),Path(out_text)
    dest=out/f'{task}_{batch}_{side}';dest.mkdir(exist_ok=True)
    if (dest/'complete.json').exists():return read(dest/'complete.json')
    work=repo/f'outputs/scenebridge_{batch}'/task
    result=read(work/'results.json');pairs=load_pairs(work,result['ego_total'])
    split=read(work/'split.json')['calibration']['50'];train=split['pair_ids'];heldout=set(split['holdout_pair_ids'])
    assert len(train)==50 and len(heldout)==70 and not set(train)&heldout
    audit={r['episode']:r for r in read(work/'ego_audit.json')}
    scene={r['episode']:r for r in read(work/'scene_audit.json')}
    phasepath=work/'r50'/('phase_predictions.npz' if (work/'r50/phase_predictions.npz').exists() else f'phase_predictions_{side}.npz')
    modelpath=work/'r50'/('model.json' if (work/'r50/model.json').exists() else f'model_{side}.json')
    original=read(modelpath);seals=read(work/'prediction_seals.json')['50']
    assert sha(modelpath)==(seals['model_sha256'] if 'model_sha256' in seals else seals['models'][side]['sha256'])
    if 'predictions_sha256' in seals:assert sha(phasepath)==seals['predictions_sha256']
    params=original['parameters'];assert params==dict(rank=6,outside_scale=.25,shrinkage=.3)
    assert original['provenance']['real_episode_ids']==[pairs[i]['real_episode'] for i in train]
    saved=np.load(phasepath);ids=[int(i) for i in saved['pair_ids']]
    with (work/'per_episode.csv').open() as f:
        eligible={int(r['pair_id']) for r in csv.DictReader(f) if r['variant']=='r50' and r.get('side','right')==side}
    assert set(ids)==eligible
    expected=['open','close','open','close'] if task in ['cola','drawer'] else ['open','close','open']
    def feature(ep):return np.array(scene[ep]['scene'] if 'scene' in scene[ep] else scene[ep]['scenes'][side])
    sources=[];source_hashes=[]
    for i in ids:
        ep=pairs[i]['ego_episode'];path=Path(audit[ep]['path']);tr=load_eef_json(path,ep)
        assert tr.source['fingerprint']==audit[ep]['sha256']
        sources.append(packed(tr,side,expected));source_hashes.append(dict(pair_id=i,ego_episode=ep,path=str(path),sha256=tr.source['fingerprint']))
    p=np.array([x['p'] for x in sources]);rot=np.array([x['r'] for x in sources]);features=np.array([feature(pairs[i]['ego_episode']) for i in ids])
    assert np.allclose(p,saved['raw_p'],atol=1e-12,rtol=0)
    assert np.allclose(rot,saved['raw_r'],atol=1e-12,rtol=0)
    # Reuse persisted fit inputs exactly; recreated native phases are for export/evaluation.
    p,rot=saved['raw_p'],saved['raw_r']
    reals={};real_hashes={}
    def real(i):
        if i not in reals:
            ep=pairs[i]['real_episode'];path=work/'real_native'/f'episode_{ep:06d}.npz'
            z=np.load(path);v,t=z['values'],z['times'];off=0 if side=='left' else 8
            valid=z['valid'] if 'valid' in z else np.ones(len(t),bool)
            tr=DualArmTrajectory(ep,t,{side:ArmTrajectory(v[:,off:off+7],valid,v[:,off+7].astype(np.int8),f'{side}_flange_zero')})
            reals[i]=packed(tr,side,expected);real_hashes[i]=dict(episode=ep,path=str(path),sha256=sha(path))
        return reals[i]
    refs=[real(i) for i in train]
    tp=np.array([x['p'] for x in refs]);tr=np.array([x['r'] for x in refs]);tf=np.array([feature(pairs[i]['real_episode']) for i in train])
    predictions={};model_checks=[];max_rank6_phase_delta=0.
    # Only calibration real references have been read at this point.
    for rank in RANKS:
        m=SceneBridge(rank=rank,outside_scale=params['outside_scale'],shrinkage=params['shrinkage']).fit(p,rot,features,tp,tr,tf)
        cp,cr=m.predict(p,rot,features)
        assert m.position['basis'].shape[1]==m.orientation['basis'].shape[1]==rank
        artifact=m.artifact();artifact['provenance']=dict(task=task,batch=batch,side=side,real_count=50,real_episode_ids=[pairs[i]['real_episode'] for i in train],ego_episode_ids=[pairs[i]['ego_episode'] for i in ids],paired_correspondence_used_for_fit=False,scope='full phase fitting; evaluate first grasp-to-release only')
        mp=dest/f'rank_{rank}_model.json';write(mp,artifact)
        rebuilt=SceneBridge.from_artifact(read(mp)).predict(p,rot,features)
        assert max(float(np.max(abs(a-b))) for a,b in zip((cp,cr),rebuilt))<1e-9
        predpath=dest/f'rank_{rank}_predictions.npz'
        np.savez_compressed(predpath,pair_ids=np.array(ids),corrected_p=cp,corrected_r=cr)
        predictions[f'rank_{rank}']=(cp,cr)
        model_checks.append(dict(rank=rank,model_sha256=sha(mp),prediction_sha256=sha(predpath)))
        if rank==6:
            max_rank6_phase_delta=max(float(np.max(abs(a-b))) for a,b in zip((cp,cr),(saved['corrected_p'],saved['corrected_r'])))
            assert max_rank6_phase_delta<1e-8,max_rank6_phase_delta
            predictions['mean_only']=m.predict(p,rot,features,mode='mean')
            np.savez_compressed(dest/'mean_only_predictions.npz',pair_ids=np.array(ids),corrected_p=predictions['mean_only'][0],corrected_r=predictions['mean_only'][1])
    write(dest/'prediction_seal.json',dict(models=model_checks,mean_only_sha256=sha(dest/'mean_only_predictions.npz'),source_phase_sha256=sha(phasepath),source_model_sha256=sha(modelpath),all_predictions_sealed_before_heldout_real_loading=True,calibration_pair_ids=train,heldout_pair_ids=sorted(heldout),source_hashes=source_hashes))
    print(task,side,'SEALED',len(predictions),'variants',flush=True)
    if not _DTW_READY:
        compile_dtw()
        _DTW_READY=True
    details=[];max_pos=max_angle=0.
    with (repo/'outputs/mixed_batch_r50_evaluation_1116/per_pair.csv').open() as f:
        baseline={(int(r['pair_id']),variant):r for r in csv.DictReader(f) if r['task']==task and r['side']==side and r['scope']=='grasp_to_release' for variant in ['raw','rank_6']}
    baseline_delta=0.
    for j,i in enumerate(ids):
        source=sources[j];raw=source['trajectory'];arm=raw.sides[side];target=real(i)['trajectory']
        for variant in VARIANTS:
            if variant=='raw':pred=raw
            else:
                pp,rr=predictions[variant]
                pos=CubicSpline(source['grid'],pp[j],bc_type='natural')(source['phase'])
                quat=RotationSpline(source['gridt'],R.from_matrix(rr[j]))(raw.timestamps_s).as_quat()
                pred=DualArmTrajectory(raw.episode_id,raw.timestamps_s,{side:ArmTrajectory(np.c_[pos,quat],arm.valid,arm.gripper_binary,arm.frame_name)})
            al=align_pair(pred,target,side,CONFIG);metric=evaluate_pair_side(pred,target,side,al,CONFIG)
            a=al.ego.pose_xyzw[al.ego_indices];b=al.real.pose_xyzw[al.real_indices]
            checkpos=np.linalg.norm(a[:,:3]-b[:,:3],axis=1).sum()/((al.ego.valid.sum()+al.real.valid.sum())/2)*1000
            q1=a[:,3:]/np.linalg.norm(a[:,3:],axis=1)[:,None];q2=b[:,3:]/np.linalg.norm(b[:,3:],axis=1)[:,None]
            q2=np.where((q1*q2).sum(1)[:,None]<0,-q2,q2)
            checkangle=np.degrees(4*np.arctan2(np.linalg.norm(q1-q2,axis=1),np.linalg.norm(q1+q2,axis=1))).mean()
            dp=abs(checkpos-metric['D_pos_m']*1000);dr=abs(checkangle-metric['D_rot_deg'])
            assert dp<1e-7 and dr<1e-7
            max_pos=max(max_pos,float(dp));max_angle=max(max_angle,float(dr))
            record=dict(task=task,batch=batch,side=side,pair_id=i,ego_episode=pairs[i]['ego_episode'],real_episode=pairs[i]['real_episode'],heldout=i in heldout,variant=variant,rank=int(variant[5:]) if variant.startswith('rank_') else '',pos_mm=metric['D_pos_m']*1000,rot_deg=metric['D_rot_deg'])
            details.append(record)
            if variant in ['raw','rank_6']:
                row=baseline[i,variant];label='before' if variant=='raw' else 'after'
                delta=max(abs(record['pos_mm']-float(row[label+'_pos_mm'])),abs(record['rot_deg']-float(row[label+'_rot_deg'])))
                baseline_delta=max(baseline_delta,delta);assert delta<1e-7,(task,side,i,variant,delta)
        if j%20==0:print(task,side,'EVALUATED',j,'/',len(ids),flush=True)
    save_csv(dest/'per_pair.csv',details)
    write(dest/'real_input_hashes.json',list(real_hashes.values()))
    validation=dict(task=task,batch=batch,side=side,status='passed',n=len(ids),heldout_n=sum(i in heldout for i in ids),rank6_phase_max_difference=max_rank6_phase_delta,raw_rank6_metric_max_difference=baseline_delta,metric_recompute_pos_max_difference=max_pos,metric_recompute_rot_max_difference=max_angle,detail_rows=len(details))
    write(dest/'complete.json',validation);print(task,side,'COMPLETE',flush=True)
    return validation


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path('/mnt/data/xule/TATE'))
    ap.add_argument('--workers',type=int,default=2)
    args=ap.parse_args();out=args.repo/'outputs/scenebridge_rank_ablation_1116';out.mkdir(exist_ok=True)
    write(out/'protocol.json',dict(tasks=TASKS,ranks=RANKS,variants=VARIANTS,real_calibration_count=50,config=CONFIG,fit_scope='full phase trajectory, unchanged',vary='rank only; same position/orientation rank',fixed=dict(outside_scale=.25,shrinkage=.3),cohorts=['all_pairs','heldout_real'],selection='exploratory frozen-heldout comparison; no independent final rank selection test',script_sha256=sha(Path(__file__)),method_sha256=sha(args.repo/'correction/unpaired_scene_bridge.py')))
    write(out/'status.json',dict(state='running',pid=os.getpid(),started_at=time.time()))
    validations=[]
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs=[pool.submit(arm_run,str(args.repo),str(out),task,batch,side) for task,batch,sides in TASKS for side in sides]
            for job in as_completed(jobs):
                validations.append(job.result())
                write(out/'status.json',dict(state='running',pid=os.getpid(),completed_arms=len(validations),validations=validations,updated_at=time.time()))
        details=[]
        for task,batch,sides in TASKS:
            for side in sides:
                with (out/f'{task}_{batch}_{side}'/'per_pair.csv').open() as f:
                    for r in csv.DictReader(f):
                        r.update(pair_id=int(r['pair_id']),heldout=r['heldout']=='True',pos_mm=float(r['pos_mm']),rot_deg=float(r['rot_deg']))
                        details.append(r)
        summaries=[]
        for task,batch,sides in TASKS:
            for side in sides:
                for variant in VARIANTS:
                    for cohort in ['all_pairs','heldout_real']:
                        selected=[r for r in details if r['task']==task and r['side']==side and r['variant']==variant and (cohort=='all_pairs' or r['heldout'])]
                        summaries.append(dict(task=task,batch=batch,side=side,variant=variant,cohort=cohort,n=len(selected),pos_mm=float(np.mean([r['pos_mm'] for r in selected])),rot_deg=float(np.mean([r['rot_deg'] for r in selected]))))
        averages=[]
        for variant in VARIANTS:
            for cohort in ['all_pairs','heldout_real']:
                arms=[r for r in summaries if r['variant']==variant and r['cohort']==cohort]
                values={key:float(np.mean([np.mean([r[key] for r in arms if r['task']==task]) for task,batch,sides in TASKS])) for key in ['pos_mm','rot_deg']}
                averages.append(dict(variant=variant,cohort=cohort,aggregation='equal_five_tasks; arms first averaged within task',**values))
        save_csv(out/'per_pair.csv',details);save_csv(out/'per_arm_summary.csv',summaries);save_csv(out/'task_macro_averages.csv',averages)
        write(out/'results.json',dict(protocol=read(out/'protocol.json'),validation=validations,per_arm=summaries,averages=averages))
        write(out/'status.json',dict(state='complete',pid=os.getpid(),completed_arms=len(validations),detail_rows=len(details),finished_at=time.time()))
        print('ALL COMPLETE',out,flush=True)
    except Exception:
        write(out/'status.json',dict(state='failed',pid=os.getpid(),completed_arms=len(validations),traceback=traceback.format_exc(),updated_at=time.time()))
        raise


if __name__=='__main__':main()
