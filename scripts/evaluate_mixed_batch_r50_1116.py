"""Evaluate complete native recordings, first hold phase, grasp and release."""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.align import align_pair
from evaluation.events import extract_events, event_health
from evaluation.loaders.eef_json import load_eef_json
from evaluation.metrics import evaluate_pair_side
from evaluation.types import ArmTrajectory, DualArmTrajectory
from scripts.evaluate_five_task_corrections import compile_dtw
from scripts.paired_batch import load_pairs

TASKS = [('cube','1106',['right']), ('bowl','1106',['right']),
         ('hanging','1106',['right']), ('cola','1103',['left','right']),
         ('drawer','1103',['left','right'])]


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def csv_write(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def event_error(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    delta = (a[:3]-b[:3])*1000
    angle = float(np.degrees((R.from_quat(a[3:]).inv()*R.from_quat(b[3:])).magnitude()))
    q1, q2 = a[3:]/np.linalg.norm(a[3:]), b[3:]/np.linalg.norm(b[3:])
    if q1@q2 < 0:
        q2 = -q2
    independent = float(np.degrees(4*np.arctan2(np.linalg.norm(q1-q2),np.linalg.norm(q1+q2))))
    assert abs(angle-independent)<1e-8
    return dict(pos_mm=float(np.linalg.norm(delta)), rot_deg=angle,
                dx_mm=float(delta[0]), dy_mm=float(delta[1]), dz_mm=float(delta[2]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path('/mnt/data/xule/TATE'))
    ap.add_argument('--output',type=Path)
    args = ap.parse_args()
    out = args.output or args.repo/'outputs/mixed_batch_r50_evaluation_1116'
    out.mkdir(parents=True,exist_ok=True)
    state = dict(state='running',pid=os.getpid(),started_at=time.time())
    write(out/'status.json',state)
    configs = {scope: dict(method='position_dtw',sample_count=200,max_invalid_gap_s=.25,
                          segment=segment,dtw_window_ratio=None)
               for scope,segment in [('whole_recording',dict(start_event=None,end_event=None)),
                                     ('grasp_to_release',dict(start_event=1,end_event=2))]}
    protocol = dict(real_calibration_count=50,tasks=TASKS,trajectory_configs=configs,
                    points=dict(first_grasp_event=1,first_release_event=2,metric='native TCP Euclidean distance and SO(3) angle; own event frames, no DTW'),
                    position_dtw_definition='Accumulated Euclidean path cost / average number of valid input samples, mm',
                    rotation_dtw_definition='Mean SO(3) angle on the position DTW path, degrees',
                    cohorts='all existing eligible r50 arm pairs; fixed heldout real reference subset; ego is transductive',
                    script_sha256=sha(Path(__file__)),
                    evaluator_sha256={str(p.relative_to(args.repo)):sha(p) for p in sorted((args.repo/'evaluation').rglob('*.py'))})
    write(out/'protocol.json',protocol)
    write(out/'dtw_validation.json',compile_dtw())
    details, provenance, baseline_checks, counts = [], [], [], []
    max_position_check = max_rotation_check = 0.
    try:
        for task,batch,sides in TASKS:
            work=args.repo/f'outputs/scenebridge_{batch}'/task
            result=read(work/'results.json')
            pairs=load_pairs(work,result['ego_total'])
            audits={r['episode']:r for r in read(work/'ego_audit.json')}
            seals=read(work/'prediction_seals.json')['50']['native_eef_sha256']
            split=read(work/'split.json')['calibration']['50']
            holdout=set(split['holdout_pair_ids'])
            train=set(split['pair_ids'])
            assert len(train)==50 and not train & holdout
            repairs={r['episode'] for r in read(work/'grasp_event_repairs.json')}
            with (work/'per_episode.csv').open() as f:
                eligible={(int(r['pair_id']),r.get('side','right')) for r in csv.DictReader(f) if r['variant']=='r50'}
            expected=['open','close','open','close'] if len(sides)==2 else ['open','close','open']
            for i in sorted({i for i,s in eligible}):
                pair=pairs[i];ep,real_ep=pair['ego_episode'],pair['real_episode']
                rawpath=Path(audits[ep]['path'])
                corpath=work/'r50/corrected_eef'/f'episode_{ep:06d}.json'
                raw=load_eef_json(rawpath,ep);cor=load_eef_json(corpath,ep)
                assert cor.source['fingerprint']==seals[corpath.name]
                assert raw.source['fingerprint']==audits[ep]['sha256']
                assert np.array_equal(raw.timestamps_s,cor.timestamps_s)
                realpath=work/'real_native'/f'episode_{real_ep:06d}.npz'
                z=np.load(realpath);v,t=z['values'],z['times']
                provenance.append(dict(task=task,batch=batch,pair_id=i,ego_episode=ep,real_episode=real_ep,
                                       raw_path=str(rawpath),raw_sha256=raw.source['fingerprint'],
                                       corrected_path=str(corpath),corrected_sha256=cor.source['fingerprint'],
                                       real_native_path=str(realpath),real_native_sha256=sha(realpath)))
                for side in sides:
                    if (i,side) not in eligible:
                        continue
                    a,c=raw.sides[side],cor.sides[side]
                    off=0 if side=='left' else 8
                    valid=z['valid'] if 'valid' in z else np.ones(len(t),bool)
                    target=DualArmTrajectory(real_ep,t,{side:ArmTrajectory(v[:,off:off+7],valid,v[:,off+7].astype(np.int8),f'{side}_flange_zero')})
                    b=target.sides[side]
                    assert a.frame_name==b.frame_name==c.frame_name
                    assert np.array_equal(a.valid,c.valid) and np.array_equal(a.gripper_binary,c.gripper_binary)
                    ee,re=extract_events(raw,side),extract_events(target,side)
                    assert event_health(ee,expected)['valid'] and event_health(re,expected)['valid']
                    identity=dict(task=task,batch=batch,side=side,pair_id=i,ego_episode=ep,real_episode=real_ep,
                                  heldout=i in holdout,repaired_ego_events=ep in repairs)
                    pairrows=[]
                    for scope,config in configs.items():
                        record=dict(**identity,scope=scope)
                        for label,source in [('before',raw),('after',cor)]:
                            al=align_pair(source,target,side,config)
                            m=evaluate_pair_side(source,target,side,al,config)
                            pose=al.ego.pose_xyzw[al.ego_indices]
                            ref=al.real.pose_xyzw[al.real_indices]
                            denom=(al.ego.valid.sum()+al.real.valid.sum())/2
                            pos=float(np.linalg.norm(pose[:,:3]-ref[:,:3],axis=1).sum()/denom*1000)
                            q1=pose[:,3:]/np.linalg.norm(pose[:,3:],axis=1)[:,None]
                            q2=ref[:,3:]/np.linalg.norm(ref[:,3:],axis=1)[:,None]
                            q2=np.where((q1*q2).sum(1)[:,None]<0,-q2,q2)
                            rot=float(np.degrees(4*np.arctan2(np.linalg.norm(q1-q2,axis=1),np.linalg.norm(q1+q2,axis=1))).mean())
                            dp=abs(pos-m['D_pos_m']*1000);dr=abs(rot-m['D_rot_deg'])
                            max_position_check=max(max_position_check,dp);max_rotation_check=max(max_rotation_check,dr)
                            assert dp<1e-7 and dr<1e-7
                            record.update({f'{label}_pos_mm':m['D_pos_m']*1000,f'{label}_rot_deg':m['D_rot_deg'],
                                           f'{label}_ego_valid_samples':int(al.ego.valid.sum()),f'{label}_real_valid_samples':int(al.real.valid.sum()),
                                           f'{label}_dtw_path_length':len(al.ego_indices)})
                        pairrows.append(record)
                    for scope,ordinal in [('first_grasp',1),('first_release',2)]:
                        ei,ri=ee[ordinal].frame_index,re[ordinal].frame_index
                        assert a.valid[ei] and c.valid[ei] and b.valid[ri]
                        record=dict(**identity,scope=scope,ego_frame=ei,real_frame=ri,
                                    ego_time_s=ee[ordinal].timestamp_s,real_time_s=re[ordinal].timestamp_s)
                        for label,pose in [('before',a.pose_xyzw[ei]),('after',c.pose_xyzw[ei])]:
                            record.update({f'{label}_{k}':value for k,value in event_error(pose,b.pose_xyzw[ri]).items()})
                        pairrows.append(record)
                    assert len(pairrows)==4
                    details.extend(pairrows)
                if i%20==0:
                    print(task,batch,'evaluated',i,flush=True)
                    write(out/'status.json',dict(**state,task=task,batch=batch,last_pair=i,detail_rows=len(details),updated_at=time.time()))
            for side in sides:
                counts.append(dict(task=task,batch=batch,side=side,eligible_pairs=sum(s==side for i,s in eligible),
                                   repaired_ego_events=sum(ep in repairs for i,s in eligible if s==side for ep in [pairs[i]['ego_episode']]),
                                   excluded_ego_arms=result['ego_total']-sum(s==side for i,s in eligible)))
            # Match the already published native grasp means to catch wrong batches/pairs.
            baselinepath=work/'grasp_r50/results.json' if (work/'grasp_r50/results.json').exists() else args.repo/'outputs/scenebridge_1103/grasp_r50/results.json'
            baseline=read(baselinepath)['runs']
            for side in sides:
                old=next(r for r in baseline if r['task']==task and r['side']==side and r['close_number']==1 and r['cohort']=='all_pairs')
                new=[r for r in details if r['task']==task and r['side']==side and r['scope']=='first_grasp']
                for label in ['before','after']:
                    for metric in ['pos_mm','rot_deg']:
                        delta=abs(float(np.mean([r[f'{label}_{metric}'] for r in new]))-old[f'{label}_{metric}_mean'])
                        assert delta<1e-7,(task,side,label,metric,delta)
                baseline_checks.append(dict(task=task,side=side,status='passed',source=str(baselinepath)))
            csv_write(out/f'{task}_{batch}_per_pair.csv',[r for r in details if r['task']==task])
            print(task,batch,'COMPLETE',flush=True)
        summary=[]
        for task,batch,sides in TASKS:
            for side in sides:
                for scope in ['whole_recording','grasp_to_release','first_grasp','first_release']:
                    for cohort in ['all_pairs','heldout_real']:
                        selected=[r for r in details if r['task']==task and r['side']==side and r['scope']==scope and (cohort=='all_pairs' or r['heldout'])]
                        row=dict(task=task,batch=batch,side=side,scope=scope,cohort=cohort,n=len(selected))
                        for label in ['before','after']:
                            for metric in ['pos_mm','rot_deg']:
                                values=[r[f'{label}_{metric}'] for r in selected]
                                row[f'{label}_{metric}']=float(np.mean(values))
                                row[f'{label}_{metric}_median']=float(np.median(values))
                                row[f'{label}_{metric}_p90']=float(np.percentile(values,90))
                        summary.append(row)
        assert len(summary)==56
        csv_write(out/'per_pair.csv',details);csv_write(out/'summary.csv',summary)
        validation=dict(status='passed',saved_native_hashes_verified=True,per_pair_rows=len(details),
                        max_position_recalculation_difference_mm=max_position_check,
                        max_rotation_recalculation_difference_deg=max_rotation_check,
                        existing_grasp_baseline_checks=baseline_checks)
        write(out/'source_provenance.json',provenance)
        write(out/'results.json',dict(protocol=protocol,counts=counts,validation=validation,runs=summary))
        write(out/'status.json',dict(state='complete',pid=os.getpid(),finished_at=time.time(),summary_rows=len(summary),detail_rows=len(details)))
        print('COMPLETE',out,flush=True)
    except Exception as error:
        write(out/'status.json',dict(state='failed',pid=os.getpid(),error=repr(error),updated_at=time.time()))
        raise


if __name__=='__main__':
    main()
