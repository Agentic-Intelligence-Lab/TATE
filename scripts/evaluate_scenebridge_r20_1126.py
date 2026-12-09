"""Refit latest ARX tasks using exactly 20 real references, then evaluate on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline
from correction.unpaired_scene_bridge import SceneBridge
from evaluation.events import extract_events, event_health
from evaluation.loaders.eef_json import load_eef_json
from evaluation.types import ArmTrajectory, DualArmTrajectory
from scripts.evaluate_five_task_corrections import compile_dtw
from scripts.paired_batch import load_pairs
from scripts.evaluate_scenebridge_modes_1124 import TASKS, MODES, packed, measure, read, write, sha, save_csv

COHORTS=['all_pairs','heldout_real','matched_r50_holdout','common_holdout']
SCOPES=['original_event_segment','grasp_to_release','whole_recording','first_grasp','first_release']
_DTW_READY=False


def selected(row,cohort):
    return cohort=='all_pairs' or bool(row[cohort])


def run_arm(repo_text,out_text,task,batch,side):
    global _DTW_READY
    repo,out=Path(repo_text),Path(out_text)
    dest=out/f'{task}_{batch}_{side}';dest.mkdir(exist_ok=True)
    if (dest/'complete.json').exists():
        done=read(dest/'complete.json')
        for path,digest in done['input_hashes'].items():
            assert sha(Path(path))==digest
        return done
    work=repo/f'outputs/scenebridge_{batch}'/task
    result=read(work/'results.json');pairs=load_pairs(work,result['ego_total'])
    split=read(work/'split.json');order=split['permutation_pair_ids']
    train=order[:20];heldout=set(order[20:]);matched=set(split['calibration']['50']['holdout_pair_ids'])
    common=set(split['common_holdout_pair_ids'])
    assert len(train)==20 and len(set(train))==20 and len(heldout)==100
    assert train==split['calibration']['25']['pair_ids'][:20]==split['calibration']['50']['pair_ids'][:20]
    assert not set(train)&heldout and matched<=heldout and common<=matched
    audits={r['episode']:r for r in read(work/'ego_audit.json')}
    scenes={r['episode']:r for r in read(work/'scene_audit.json')}
    inputs={str(work/p):sha(work/p) for p in ['results.json','split.json','ego_audit.json','scene_audit.json','eval_config.json']}
    pp=work/'r50'/('phase_predictions.npz' if (work/'r50/phase_predictions.npz').exists() else f'phase_predictions_{side}.npz')
    mp=work/'r50'/('model.json' if (work/'r50/model.json').exists() else f'model_{side}.json')
    original=read(mp);seal=read(work/'prediction_seals.json')['50']
    assert sha(mp)==(seal['model_sha256'] if 'model_sha256' in seal else seal['models'][side]['sha256'])
    if 'predictions_sha256' in seal:
        assert sha(pp)==seal['predictions_sha256']
    inputs[str(mp)],inputs[str(pp)]=sha(mp),sha(pp)
    saved=np.load(pp);ids=list(map(int,saved['pair_ids']))
    expected=['open','close','open','close'] if task in ['cola','drawer'] else ['open','close','open']
    def feature(ep):
        row=scenes[ep]
        return row['scene'] if 'scene' in row else row['scenes'][side]
    sources=[]
    for i in ids:
        ep=pairs[i]['ego_episode'];path=Path(audits[ep]['path'])
        tr=load_eef_json(path,ep);assert tr.source['fingerprint']==audits[ep]['sha256']
        inputs[str(path)]=tr.source['fingerprint']
        sources.append(packed(tr,side,expected))
    p,r,scene=saved['raw_p'],saved['raw_r'],np.array([feature(pairs[i]['ego_episode']) for i in ids])
    assert np.allclose(p,np.array([s['p'] for s in sources]),atol=1e-12,rtol=0)
    assert np.allclose(r,np.array([s['r'] for s in sources]),atol=1e-12,rtol=0)
    targets={}
    def target(i):
        if i not in targets:
            ep=pairs[i]['real_episode'];path=work/f'real_native/episode_{ep:06d}.npz'
            z=np.load(path);off=0 if side=='left' else 8;v,t=z['values'],z['times']
            a=ArmTrajectory(v[:,off:off+7],z['valid'] if 'valid' in z else np.ones(len(t),bool),v[:,off+7].astype(np.int8),f'{side}_flange_zero')
            tr=DualArmTrajectory(ep,t,{side:a})
            targets[i]=packed(tr,side,expected);inputs[str(path)]=sha(path)
        return targets[i]
    refs=[target(i) for i in train]
    assert set(targets)==set(train), 'Only 20 calibration targets may be read before fitting'
    tp,tr,ts=np.array([x['p'] for x in refs]),np.array([x['r'] for x in refs]),np.array([feature(pairs[i]['real_episode']) for i in train])
    np.savez_compressed(dest/'training_inputs.npz',source_p=p,source_r=r,source_scene=scene,target_p=tp,target_r=tr,target_scene=ts)
    params=original['parameters'];assert params==dict(rank=6,outside_scale=.25,shrinkage=.3)
    model=SceneBridge(**params).fit(p,r,scene,tp,tr,ts)
    artifact=model.artifact();artifact['provenance']=dict(task=task,batch=batch,side=side,real_count=20,
        seed=split['seed'],real_episode_ids=[pairs[i]['real_episode'] for i in train],
        ego_episode_ids=[pairs[i]['ego_episode'] for i in ids],paired_correspondence_used_for_fit=False,
        selection='first 20 of original pre-existing permutation; nested within original 25/50/75',
        source_domain='transductive original healthy ego arm cohort')
    write(dest/'model_r20.json',artifact)
    reloaded=SceneBridge.from_artifact(read(dest/'model_r20.json'))
    rng=np.random.default_rng(1126);a,b=rng.permutation(len(p)),rng.permutation(20)
    shuffled=SceneBridge(**params).fit(p[a],r[a],scene[a],tp[b],tr[b],ts[b])
    permutation_error=0.
    predictions={}
    for mode,method in MODES.items():
        pred=model.predict(p,r,scene,mode=method)
        restored=reloaded.predict(p,r,scene,mode=method)
        alternative=shuffled.predict(p,r,scene,mode=method)
        assert max(float(np.max(abs(x-y))) for x,y in zip(pred,restored))<1e-10
        delta=max(float(np.max(abs(x-y))) for x,y in zip(pred,alternative))
        permutation_error=max(permutation_error,delta);assert delta<1e-8
        predictions[mode]=pred
        np.savez_compressed(dest/f'{mode}_phase.npz',pair_ids=ids,p=pred[0],r=pred[1])
    # Check the 50-reference frozen control without refitting or reading its GTs.
    oldmodel=SceneBridge.from_artifact(original);oldpred=oldmodel.predict(p,r,scene)
    assert max(float(np.max(abs(x-y))) for x,y in zip(oldpred,(saved['corrected_p'],saved['corrected_r'])))<1e-9
    write(dest/'split.json',dict(seed=split['seed'],train_pair_ids=train,
        calibration_real_ids=[pairs[i]['real_episode'] for i in train],heldout_pair_ids=sorted(heldout),
        matched_r50_holdout_pair_ids=sorted(matched),common_holdout_pair_ids=sorted(common)))
    write(dest/'prediction_seal.json',dict(model_sha256=sha(dest/'model_r20.json'),
        training_inputs_sha256=sha(dest/'training_inputs.npz'),predictions={f'{mode}_phase.npz':sha(dest/f'{mode}_phase.npz') for mode in MODES},
        target_records_read_before_prediction_seal=[pairs[i]['real_episode'] for i in targets],
        exactly_20_target_trajectories_used=True,heldout_real_not_loaded_before_seal=True,
        independent_permutation_max_error=permutation_error,input_hashes=inputs))
    print(task,batch,side,'FIT_AND_SEALED_R20',len(ids),flush=True)
    if not _DTW_READY:
        write(dest/'dtw_validation.json',compile_dtw());_DTW_READY=True
    cfg=read(work/'eval_config.json')
    configs=dict(original_event_segment=cfg,
        grasp_to_release=dict(cfg,segment=dict(start_event=1,end_event=2)),
        whole_recording=dict(cfg,segment=dict(start_event=None,end_event=None)))
    details=[];native={};maxpos=maxrot=0.;raw_baseline_delta=0.
    with (work/'per_episode.csv').open() as f:
        baseline={int(row['pair_id']):row for row in csv.DictReader(f) if row['variant']=='raw' and row.get('side','right')==side}
    assert set(ids)==set(baseline)
    for j,i in enumerate(ids):
        source=sources[j];raw=source['trajectory'];arm=raw.sides[side];ref=target(i)['trajectory']
        for mode in ['raw',*MODES]:
            if mode=='raw':
                pred=raw
            else:
                pp,rr=predictions[mode]
                pos=CubicSpline(source['grid'],pp[j],bc_type='natural')(source['phase'])
                quat=RotationSpline(source['gridt'],Rotation.from_matrix(rr[j]))(raw.timestamps_s).as_quat()
                pose=np.c_[pos,quat]
                assert np.isfinite(pose).all() and np.max(abs(np.linalg.norm(quat,axis=1)-1))<1e-10
                native[f'{mode}_pair_{i:03d}_pose_xyzw']=pose
                pred=DualArmTrajectory(raw.episode_id,raw.timestamps_s,{side:ArmTrajectory(pose,arm.valid,arm.gripper_binary,arm.frame_name)})
            metrics,dp,dr=measure(pred,ref,side,configs);maxpos=max(maxpos,dp);maxrot=max(maxrot,dr)
            if mode=='raw':
                bp,br=metrics['original_event_segment'];old=baseline[i]
                delta=max(abs(bp-float(old['D_pos_mm'])),abs(br-float(old['D_rot_deg'])))
                assert delta<1e-6;raw_baseline_delta=max(raw_baseline_delta,delta)
            for scope,(pos,rot) in metrics.items():
                details.append(dict(task=task,batch=batch,side=side,pair_id=i,ego_episode=pairs[i]['ego_episode'],real_episode=pairs[i]['real_episode'],
                    real_count=20,mode=mode,scope=scope,heldout_real=i in heldout,matched_r50_holdout=i in matched,common_holdout=i in common,
                    pos_mm=float(pos),rot_deg=float(rot)))
        native[f'pair_{i:03d}_timestamps_s']=raw.timestamps_s
        native[f'pair_{i:03d}_valid']=arm.valid;native[f'pair_{i:03d}_gripper']=arm.gripper_binary
        if j%30==0:print(task,batch,side,'EVALUATED',j,'/',len(ids),flush=True)
    np.savez_compressed(dest/'native_predictions.npz',**native)
    save_csv(dest/'per_pair.csv',details)
    summary=[]
    for scope in SCOPES:
        for cohort in COHORTS:
            chosen={mode:[row for row in details if row['mode']==mode and row['scope']==scope and selected(row,cohort)] for mode in ['raw',*MODES]}
            assert all({r['pair_id'] for r in values}=={r['pair_id'] for r in chosen['raw']} for values in chosen.values())
            for mode,rows in chosen.items():
                item=dict(task=task,batch=batch,side=side,real_count=20,mode=mode,scope=scope,cohort=cohort,n=len(rows))
                for metric in ['pos_mm','rot_deg']:
                    v=np.array([r[metric] for r in rows]);item.update({metric:float(v.mean()),metric+'_median':float(np.median(v)),metric+'_p90':float(np.percentile(v,90))})
                summary.append(item)
    save_csv(dest/'summary.csv',summary)
    validation=dict(status='passed',task=task,batch=batch,side=side,real_count=20,source_ego_pairs=len(ids),
        heldout_n=sum(i in heldout for i in ids),matched_r50_n=sum(i in matched for i in ids),
        independent_permutation_max_error=permutation_error,raw_baseline_max_error=raw_baseline_delta,
        independent_metric_pos_max_error_mm=maxpos,independent_metric_rot_max_error_deg=maxrot,
        exactly20_target_trajectories_used_for_fit=True,paired_correspondence_not_used_for_fit=True,input_hashes=inputs)
    write(dest/'complete.json',validation);print(task,batch,side,'COMPLETE',flush=True)
    return validation


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path('/mnt/data/xule/TATE'))
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args();out=args.repo/'outputs/scenebridge_r20_evaluation_1126';out.mkdir(parents=True,exist_ok=True)
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(out/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=dict(tasks=TASKS,real_calibration_count=20,modes=MODES,
        selection='first20 of original seed permutation; nested within existing25/50/75',
        params=dict(rank=6,outside_scale=.25,shrinkage=.3),source_domain='transductive; same original healthy ego arm cohort',
        primary_cohort='heldout_real; eligible corresponding targets among 100 never used for 20-real fit',
        comparison_cohort='matched_r50_holdout; identical eligible pairs to prior 50-real heldout evaluation',
        scopes=SCOPES,cohorts=COHORTS,cpu_only=True,script_sha256=sha(Path(__file__)),
        helper_sha256=sha(args.repo/'scripts/evaluate_scenebridge_modes_1124.py'),method_sha256=sha(args.repo/'correction/unpaired_scene_bridge.py'))
    if (out/'protocol.json').exists():assert read(out/'protocol.json')==protocol
    write(out/'protocol.json',protocol);write(out/'status.json',dict(state='running',pid=os.getpid(),completed_arms=0,started_at=time.time()))
    done=[]
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs=[pool.submit(run_arm,str(args.repo),str(out),task,batch,side) for task,batch,sides in TASKS for side in sides]
            for job in as_completed(jobs):
                done.append(job.result());write(out/'status.json',dict(state='running',pid=os.getpid(),completed_arms=len(done),updated_at=time.time()))
        details=[];summary=[]
        for task,batch,sides in TASKS:
            for side in sides:
                dest=out/f'{task}_{batch}_{side}'
                for path,rows in [(dest/'per_pair.csv',details),(dest/'summary.csv',summary)]:
                    with path.open() as f:rows.extend(csv.DictReader(f))
        save_csv(out/'per_pair.csv',details);save_csv(out/'summary.csv',summary)
        write(out/'validation.json',dict(status='passed',arms=done,existing_data_and_models_untouched=True))
        write(out/'status.json',dict(state='evaluation_complete',pid=os.getpid(),completed_arms=len(done),detail_rows=len(details),summary_rows=len(summary)))
        subprocess.run([sys.executable,'-u','scripts/report_scenebridge_r20_1126.py','--output',str(out)],cwd=args.repo,stdin=subprocess.DEVNULL,check=True)
        print('ALL_COMPLETE',out,flush=True)
    except Exception:
        write(out/'status.json',dict(state='failed',pid=os.getpid(),completed_arms=len(done),traceback=traceback.format_exc(),updated_at=time.time()))
        raise


if __name__=='__main__':
    main()
