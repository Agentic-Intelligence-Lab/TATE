"""CPU-only frozen-model ablation of scene means and residual operators."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline, Slerp
from correction.phase_grid import packed
from correction.unpaired_scene_bridge import SceneBridge
from evaluation.align import align_pair
from evaluation.events import extract_events, event_health
from evaluation.loaders.eef_json import load_eef_json
from evaluation.metrics import evaluate_pair_side
from evaluation.types import ArmTrajectory, DualArmTrajectory
from scripts.evaluate_five_task_corrections import compile_dtw
from scripts.paired_batch import load_pairs

TASKS = [('cube', '1106', ['right']), ('bowl', '1106', ['right']),
         ('hanging', '1116', ['right']), ('cola', '1103', ['left', 'right']),
         ('drawer', '1103', ['left', 'right'])]
MODES = {'mean_only': 'mean', 'mean_plus_raw_residual': 'residual',
         'scene_bridge': 'transport'}
_DTW_READY = False


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(path, rows):
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def in_cohort(row, cohort):
    if cohort=='all_pairs':
        return True
    if cohort=='common_holdout':
        return row['common_holdout']
    if cohort=='heldout_real':
        return row['heldout']
    if cohort=='unrepaired_heldout_real':
        return row['heldout'] and not row['repaired_ego_event']
    raise ValueError(cohort)


def event_error(pose, ref):
    pose, ref = np.asarray(pose, np.float64), np.asarray(ref, np.float64)
    q1, q2 = pose[3:]/np.linalg.norm(pose[3:]), ref[3:]/np.linalg.norm(ref[3:])
    if q1@q2<0:
        q2 = -q2
    angle = float(np.degrees(4*np.arctan2(np.linalg.norm(q1-q2), np.linalg.norm(q1+q2))))
    check = float(np.degrees((Rotation.from_quat(q1).inv()*Rotation.from_quat(q2)).magnitude()))
    assert abs(angle-check)<1e-8
    return float(np.linalg.norm(pose[:3]-ref[:3])*1000), angle


def measure(source, target, side, configs):
    result = {}
    max_pos = max_rot = 0.
    for scope, config in configs.items():
        al = align_pair(source, target, side, config)
        m = evaluate_pair_side(source, target, side, al, config)
        a = al.ego.pose_xyzw[al.ego_indices].astype(np.float64)
        b = al.real.pose_xyzw[al.real_indices].astype(np.float64)
        pos = np.linalg.norm(a[:,:3]-b[:,:3], axis=1).sum()/((al.ego.valid.sum()+al.real.valid.sum())/2)*1000
        q1, q2 = a[:,3:]/np.linalg.norm(a[:,3:],axis=1)[:,None], b[:,3:]/np.linalg.norm(b[:,3:],axis=1)[:,None]
        q2 = np.where(np.sum(q1*q2,axis=1)[:,None]<0, -q2, q2)
        rot = np.degrees(4*np.arctan2(np.linalg.norm(q1-q2,axis=1),np.linalg.norm(q1+q2,axis=1))).mean()
        dp, dr = abs(pos-m['D_pos_m']*1000), abs(rot-m['D_rot_deg'])
        assert dp<1e-7 and dr<1e-7
        max_pos, max_rot = max(max_pos,float(dp)), max(max_rot,float(dr))
        result[scope] = (m['D_pos_m']*1000, m['D_rot_deg'])
    ee, re = extract_events(source, side), extract_events(target, side)
    for label, ordinal in [('first_grasp',1), ('first_release',2)]:
        ei, ri = ee[ordinal].frame_index, re[ordinal].frame_index
        assert source.sides[side].valid[ei] and target.sides[side].valid[ri]
        result[label] = event_error(source.sides[side].pose_xyzw[ei], target.sides[side].pose_xyzw[ri])
    return result, max_pos, max_rot


def run_arm(repo_text, out_text, task, batch, side, counts):
    global _DTW_READY
    repo, out = Path(repo_text), Path(out_text)
    dest = out/f'{task}_{batch}_{side}'
    dest.mkdir(exist_ok=True)
    work = repo/f'outputs/scenebridge_{batch}'/task
    source_result = read(work/'results.json')
    pairs = load_pairs(work, source_result['ego_total'])
    split = read(work/'split.json')
    audits = {r['episode']:r for r in read(work/'ego_audit.json')}
    scenes = {r['episode']:r for r in read(work/'scene_audit.json')}
    repairs = {r['episode'] for r in read(work/'grasp_event_repairs.json')}
    seals = read(work/'prediction_seals.json')
    with (work/'per_episode.csv').open() as f:
        old = {(int(r['pair_id']),r['variant']):r for r in csv.DictReader(f) if r.get('side','right')==side}
    config = read(work/'eval_config.json')
    configs = {'original_event_segment':config,
               'grasp_to_release':dict(config, segment=dict(start_event=1,end_event=2)),
               'whole_recording':dict(config, segment=dict(start_event=None,end_event=None))}
    if (dest/'complete.json').exists():
        done = read(dest/'complete.json')
        for path, digest in done['input_hashes'].items():
            assert sha(Path(path))==digest
        assert done['counts']==counts
        return done
    expected = ['open','close','open','close'] if task in ['cola','drawer'] else ['open','close','open']
    inputs = {str(work/p):sha(work/p) for p in ['results.json','split.json','ego_audit.json','scene_audit.json','prediction_seals.json','eval_config.json','per_episode.csv']}
    predictions, models, ids = {}, {}, None
    for n in counts:
        target = work/f'r{n}'
        pp = target/('phase_predictions.npz' if (target/'phase_predictions.npz').exists() else f'phase_predictions_{side}.npz')
        mp = target/('model.json' if (target/'model.json').exists() else f'model_{side}.json')
        model_data = read(mp)
        seal = seals[str(n)]
        assert sha(mp)==(seal['model_sha256'] if 'model_sha256' in seal else seal['models'][side]['sha256'])
        if 'predictions_sha256' in seal:
            assert sha(pp)==seal['predictions_sha256']
        train = split['calibration'][str(n)]['pair_ids']
        assert model_data['provenance']['real_episode_ids']==[pairs[i]['real_episode'] for i in train]
        assert not set(train)&set(split['common_holdout_pair_ids'])
        z = np.load(pp)
        current_ids = list(map(int,z['pair_ids']))
        if ids is None:
            ids = current_ids
        assert ids==current_ids
        assert set(ids)=={i for i,v in old if v==f'r{n}'}
        inputs[str(mp)], inputs[str(pp)] = sha(mp), sha(pp)
        predictions[n] = {k:z[k] for k in z.files}
        models[n] = SceneBridge.from_artifact(model_data)
    def feature(ep):
        row = scenes[ep]
        return row['scene'] if 'scene' in row else row['scenes'][side]
    sources = []
    for i in ids:
        ep = pairs[i]['ego_episode']
        path = Path(audits[ep]['path'])
        tr = load_eef_json(path,ep)
        assert tr.source['fingerprint']==audits[ep]['sha256']
        inputs[str(path)] = tr.source['fingerprint']
        sources.append(packed(tr,side,expected))
    features = np.asarray([feature(pairs[i]['ego_episode']) for i in ids])
    phase_p, phase_r = predictions[counts[0]]['raw_p'], predictions[counts[0]]['raw_r']
    assert np.allclose(np.asarray([s['p'] for s in sources]),phase_p,atol=1e-12,rtol=0)
    assert np.allclose(np.asarray([s['r'] for s in sources]),phase_r,atol=1e-12,rtol=0)
    checks = dict(phase_transport_max_error=0., baseline_metrics_max_error=0.,
                  native_transport_max_position_error_m=0., native_transport_max_rotation_error_rad=0.,
                  independent_metric_position_max_error_mm=0., independent_metric_rotation_max_error_deg=0.)
    # Freeze all three modes before opening any heldout real trajectories.
    for n in counts:
        for mode, method in MODES.items():
            pp, rr = models[n].predict(phase_p,phase_r,features,mode=method)
            if mode=='scene_bridge':
                error = max(float(np.max(abs(pp-predictions[n]['corrected_p']))),float(np.max(abs(rr-predictions[n]['corrected_r']))))
                assert error<1e-9
                checks['phase_transport_max_error']=max(checks['phase_transport_max_error'],error)
            if mode=='mean_only':
                pp_check = models[n].mean(models[n].position['target'],features).reshape(pp.shape)
                assert np.allclose(pp,pp_check,atol=1e-12,rtol=0)
            if mode=='mean_plus_raw_residual':
                pp_check = (models[n].mean(models[n].position['target'],features)+phase_p.reshape(len(ids),-1)-models[n].mean(models[n].position['source'],features)).reshape(pp.shape)
                assert np.allclose(pp,pp_check,atol=1e-12,rtol=0)
            np.savez_compressed(dest/f'r{n}_{mode}_phase.npz',pair_ids=ids,p=pp,r=rr)
    write(dest/'prediction_seal.json',dict(model_inputs=inputs,
          predictions={p.name:sha(p) for p in sorted(dest.glob('*_phase.npz'))},
          heldout_targets_not_read_before_seal=True,modes=MODES))
    print(task,batch,side,'SEALED',len(counts)*len(MODES),flush=True)
    if not _DTW_READY:
        validation=compile_dtw()
        write(dest/'dtw_implementation_validation.json',validation)
        _DTW_READY=True
    targets = {}
    def target(i):
        if i not in targets:
            ep = pairs[i]['real_episode']
            path = work/f'real_native/episode_{ep:06d}.npz'
            inputs[str(path)] = sha(path)
            z=np.load(path);off=0 if side=='left' else 8
            arm=ArmTrajectory(z['values'][:,off:off+7],z['valid'] if 'valid' in z else np.ones(len(z['times']),bool),z['values'][:,off+7].astype(np.int8),f'{side}_flange_zero')
            targets[i]=DualArmTrajectory(ep,z['times'],{side:arm})
            assert event_health(extract_events(targets[i],side),expected)['valid']
        return targets[i]
    raw_metrics = {}
    details = []
    def add_rows(i,n,mode,metrics):
        for scope,(pos,rot) in metrics.items():
            details.append(dict(task=task,batch=batch,side=side,pair_id=i,
                ego_episode=pairs[i]['ego_episode'],real_episode=pairs[i]['real_episode'],
                real_count=n,mode=mode,scope=scope,heldout=i in split['calibration'][str(n)]['holdout_pair_ids'],
                common_holdout=i in split['common_holdout_pair_ids'],repaired_ego_event=pairs[i]['ego_episode'] in repairs,
                pos_mm=float(pos),rot_deg=float(rot)))
    for n in counts:
        native = {}
        phase = {mode:dict(np.load(dest/f'r{n}_{mode}_phase.npz')) for mode in MODES}
        for j,i in enumerate(ids):
            source = sources[j];raw=source['trajectory'];arm=raw.sides[side];ref=target(i)
            if i not in raw_metrics:
                raw_metrics[i],_,_=measure(raw,ref,side,configs)
                oldrow=old[i,'raw'];mp,mr=raw_metrics[i]['original_event_segment']
                assert max(abs(mp-float(oldrow['D_pos_mm'])),abs(mr-float(oldrow['D_rot_deg'])))<1e-6
            add_rows(i,n,'raw',raw_metrics[i])
            for mode in MODES:
                pp,rr=phase[mode]['p'][j],phase[mode]['r'][j]
                pos=CubicSpline(source['grid'],pp,bc_type='natural')(source['phase'])
                quat=RotationSpline(source['gridt'],Rotation.from_matrix(rr))(raw.timestamps_s).as_quat()
                pose=np.c_[pos,quat]
                assert np.isfinite(pose).all() and np.max(abs(np.linalg.norm(quat,axis=1)-1))<1e-10
                pred=DualArmTrajectory(raw.episode_id,raw.timestamps_s,{side:ArmTrajectory(pose,arm.valid,arm.gripper_binary,arm.frame_name)})
                if mode=='scene_bridge' and j in [0,len(ids)-1]:
                    saved_path=work/f'r{n}/corrected_eef/episode_{pairs[i]["ego_episode"]:06d}.json'
                    saved=load_eef_json(saved_path,raw.episode_id)
                    assert saved.source['fingerprint']==seals[str(n)]['native_eef_sha256'][saved_path.name]
                    valid=arm.valid
                    pe=float(np.max(abs(pose[valid,:3]-saved.sides[side].position[valid])))
                    re=float(np.max((Rotation.from_quat(quat[valid]).inv()*Rotation.from_quat(saved.sides[side].quaternion_xyzw[valid])).magnitude()))
                    assert pe<1e-9 and re<1e-9
                    checks['native_transport_max_position_error_m']=max(checks['native_transport_max_position_error_m'],pe)
                    checks['native_transport_max_rotation_error_rad']=max(checks['native_transport_max_rotation_error_rad'],re)
                metrics,dp,dr=measure(pred,ref,side,configs)
                checks['independent_metric_position_max_error_mm']=max(checks['independent_metric_position_max_error_mm'],dp)
                checks['independent_metric_rotation_max_error_deg']=max(checks['independent_metric_rotation_max_error_deg'],dr)
                if mode=='scene_bridge':
                    oldrow=old[i,f'r{n}'];mp,mr=metrics['original_event_segment']
                    delta=max(abs(mp-float(oldrow['D_pos_mm'])),abs(mr-float(oldrow['D_rot_deg'])))
                    assert delta<1e-6,(task,batch,side,n,i,delta)
                    checks['baseline_metrics_max_error']=max(checks['baseline_metrics_max_error'],delta)
                native[f'{mode}_pair_{i:03d}_pose_xyzw']=pose
                add_rows(i,n,mode,metrics)
            native[f'pair_{i:03d}_times']=raw.timestamps_s
            native[f'pair_{i:03d}_valid']=arm.valid
            native[f'pair_{i:03d}_gripper']=arm.gripper_binary
            if j%30==0:
                print(task,batch,side,'EVALUATED',n,j,'/',len(ids),flush=True)
        np.savez_compressed(dest/f'r{n}_native_predictions.npz',**native)
    save_csv(dest/'per_pair.csv',details)
    summary=[]
    for n in counts:
        for mode in ['raw',*MODES]:
            for scope in [*configs,'first_grasp','first_release']:
                for cohort in ['all_pairs','heldout_real','common_holdout','unrepaired_heldout_real']:
                    selected=[r for r in details if r['real_count']==n and r['mode']==mode and r['scope']==scope and in_cohort(r,cohort)]
                    assert selected
                    row=dict(task=task,batch=batch,side=side,real_count=n,mode=mode,scope=scope,cohort=cohort,n=len(selected))
                    for key in ['pos_mm','rot_deg']:
                        v=np.array([r[key] for r in selected])
                        row.update({key:float(v.mean()),key+'_median':float(np.median(v)),key+'_p90':float(np.percentile(v,90))})
                    summary.append(row)
    save_csv(dest/'summary.csv',summary)
    for n in counts:
        for scope in [*configs,'first_grasp','first_release']:
            for cohort in ['all_pairs','heldout_real','common_holdout','unrepaired_heldout_real']:
                sets=[{r['pair_id'] for r in details if r['real_count']==n and r['mode']==mode and r['scope']==scope and in_cohort(r,cohort)} for mode in ['raw',*MODES]]
                assert all(s==sets[0] for s in sets)
    validation=dict(status='passed',task=task,batch=batch,side=side,counts=counts,
                    ego_pairs=len(ids),input_hashes=inputs,checks=checks,per_pair_rows=len(details),
                    summary_rows=len(summary),identical_cohorts_across_modes=True,paired_targets_used_only_for_evaluation=True)
    write(dest/'complete.json',validation)
    print(task,batch,side,'COMPLETE',flush=True)
    return validation


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path('/mnt/data/xule/TATE'))
    ap.add_argument('--output',type=Path)
    ap.add_argument('--real-counts',nargs='+',type=int,default=[25,50,75])
    ap.add_argument('--workers',type=int,default=3)
    args=ap.parse_args();out=args.output or args.repo/'outputs/scenebridge_mode_ablation_1124'
    out.mkdir(parents=True,exist_ok=True)
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(out/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=dict(tasks=TASKS,real_counts=args.real_counts,primary_real_count=50,modes=MODES,
        position_formula=dict(mean_only='mu_R(c)',mean_plus_raw_residual='mu_R(c)+(p_E-mu_E(c))',scene_bridge='mu_R(c)+B(p_E-mu_E(c))'),
        orientation='same mode in common-reference SO(3) tangent space; exp-map back to rotations',
        fit='reuse original sealed models; no refitting or test-driven model selection',
        source_domain='transductive; all original eligible ego arms, original repairs/exclusions unchanged',
        primary_cohort='heldout_real; per-budget target references excluded',
        budget_comparison_cohort='common_holdout; target references unused in every calibration budget',
        original_segment='original saved eval_config for each task',additional_segments=['grasp_to_release events 1:2','whole_recording'],
        dtw_position='accumulated Euclidean path cost divided by average number of valid input samples; mm',
        dtw_rotation='mean SO(3) angle on each method own position-DTW path; degrees',
        event_metrics='own native first close/release events; Euclidean TCP distance and SO(3) angle; no DTW',
        cpu_only=True,script_sha256=sha(Path(__file__)),
        code_sha256={name:sha(args.repo/name) for name in ['correction/unpaired_scene_bridge.py','evaluation/align.py','evaluation/metrics.py','evaluation/events.py','evaluation/resample.py']})
    if (out/'protocol.json').exists():
        assert read(out/'protocol.json')==protocol
    write(out/'protocol.json',protocol)
    write(out/'status.json',dict(state='running',pid=os.getpid(),completed_arms=0,started_at=time.time()))
    complete=[]
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs=[pool.submit(run_arm,str(args.repo),str(out),task,batch,side,args.real_counts) for task,batch,sides in TASKS for side in sides]
            for job in as_completed(jobs):
                complete.append(job.result())
                write(out/'status.json',dict(state='running',pid=os.getpid(),completed_arms=len(complete),updated_at=time.time()))
        details=[];summary=[]
        for task,batch,sides in TASKS:
            for side in sides:
                dest=out/f'{task}_{batch}_{side}'
                for path,rows in [(dest/'per_pair.csv',details),(dest/'summary.csv',summary)]:
                    with path.open() as f:
                        rows.extend(csv.DictReader(f))
        save_csv(out/'per_pair.csv',details);save_csv(out/'summary.csv',summary)
        write(out/'validation.json',dict(status='passed',arms=complete,raw_data_untouched=True,models_not_refitted=True))
        write(out/'status.json',dict(state='evaluation_complete',pid=os.getpid(),completed_arms=len(complete),per_pair_rows=len(details),summary_rows=len(summary),finished_at=time.time()))
        print('EVALUATION_COMPLETE',out,flush=True)
    except Exception:
        write(out/'status.json',dict(state='failed',pid=os.getpid(),completed_arms=len(complete),traceback=traceback.format_exc(),updated_at=time.time()))
        raise


if __name__=='__main__':
    main()
