"""Task-normalized, unpaired Piper TCP calibration with heldout diagnostics."""
import argparse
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
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation as R,RotationSpline,Slerp
from correction.unpaired_scene_bridge import SceneBridge
from correction.piper_tcp import flange_to_tcp,tool_config,validate_tool_transform
from correction.piper_scene_features import scene
from evaluation.types import ArmTrajectory,DualArmTrajectory
from evaluation.events import extract_events,event_health
from evaluation.loaders.eef_json import load_eef_json
from evaluation.align import align_pair
from evaluation.metrics import evaluate_pair_side
from scripts.run_scenebridge_1103 import prepare_ego
from scripts.evaluate_five_task_corrections import compile_dtw
from scripts.audit_piper_three_tasks import video

ROOT=Path('/mnt/data/xule/TATE');BASE=ROOT/'outputs/piper_tasks_1112';AUDIT=BASE/'audit'
DTW_VALIDATION=None
TASKS={'bowl':dict(sides=['right'],events=['open','close','open'],threshold=.055,reference='target bowl colored silhouette'),
       'hanging':dict(sides=['right'],events=['open','close','open'],threshold=.055,reference='rack base ellipse; cup bottom-center'),
       'cola':dict(sides=['left','right'],events=['open','close','open','close'],threshold=.065,reference='box footprint; can bottom-centers')}


def scene_tool_config(side=None):
    config=tool_config()
    config['coordinate_frame']=f'piper_{side}_base' if side else 'per-arm Piper base'
    return config


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');q.replace(p)
def csvwrite(p,rows):
    with Path(p).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def trajectory(ep,t,pose,valid,g,side,frame):return DualArmTrajectory(ep,t,{side:ArmTrajectory(pose,np.asarray(valid,bool),np.asarray(g,np.int8),frame)})


def pack(task,side,ep,t,pose,valid,g,frame):
    t=np.asarray(t);pose=np.asarray(pose);valid=np.asarray(valid,bool);g=np.asarray(g,np.int8)
    if not valid.all():raise ValueError(f'Incomplete pose observations: {int(valid.sum())}/{len(valid)}')
    if not np.isfinite(pose).all() or np.any(np.diff(t)<=0):raise ValueError('Invalid pose/timestamps')
    tr=trajectory(ep,t,pose,valid,g,side,frame);events=extract_events(tr,side);health=event_health(events,TASKS[task]['events'])
    if not health['valid']:raise ValueError('Unhealthy events: '+str(health))
    # Cola's fourth close is a recording-end/rest gesture, not manipulation.
    # It can occur one frame before EOF; anchoring it compresses a return phase.
    all_events=events
    if task=='cola':events=events[:3]
    knots=t[[0,*[e.frame_index for e in events],len(t)-1]]
    if np.any(np.diff(knots)<=0):raise ValueError('Coincident event/end knots')
    anchors=np.arange(len(knots));grid=np.linspace(0,len(knots)-1,20*(len(knots)-1)+1)
    phase=np.interp(t,knots,anchors);gt=np.interp(grid,anchors,knots)
    p=np.column_stack([np.interp(gt,t,pose[:,i]) for i in range(3)]);r=Slerp(t,R.from_quat(pose[:,3:]))(gt).as_matrix()
    return dict(episode=ep,t=t,pose=pose,valid=valid,g=g,events=events,all_events=all_events,health=health,trajectory=tr,frame=frame,phase=phase,grid=grid,gridt=gt,p=p,r=r)


def native(row,p,r):
    xyz=CubicSpline(row['grid'],p,bc_type='natural')(row['phase'])
    q=RotationSpline(row['gridt'],R.from_matrix(r))(row['t']).as_quat()
    for i in range(1,len(q)):
        if np.dot(q[i-1],q[i])<0:q[i]*=-1
    return np.c_[xyz,q]


def prepare(task):
    work=BASE/task;work.mkdir(parents=True,exist_ok=True);spec=TASKS[task];audit=read(AUDIT/f'{task}_audit.json')
    piper=Path(audit['piper_root']);ego=Path(audit['ego_root']);cache=Path(audit['ego_cache'])
    records=[];excluded=[];repairs=[];previews=[];tcperrors=[]
    source_records=read(cache/'ego_audit.json');piper_info=audit['info'];ego_info=read(ego/'meta/info.json')
    selected={domain:set(ids[i] for i in np.rint(np.linspace(0,len(ids)-1,6)).astype(int)) for domain,ids in [('real',[r['episode'] for r in audit['episodes']]),('ego',[r['episode'] for r in source_records])]}
    for domain,items in [('real',audit['episodes']),('ego',source_records)]:
        for item in items:
            ep=item['episode']
            try:
                path=video(piper if domain=='real' else ego,piper_info if domain=='real' else ego_info,'observation.images.head',ep)
                features,preview=scene(path,task);armrecords={}
                if domain=='real':
                    source=Path(item['parquet']);table=pq.read_table(source);states=np.asarray(table['observation.state'].to_pylist(),float)
                    eef=np.asarray(table['observation.ee_pose'].to_pylist(),float)
                    t=np.asarray(table['real_observation_timestamp_s'].to_pylist(),float);t-=t[0]
                    if states.shape[1]!=14 or eef.shape[1]!=12:raise ValueError('Unexpected Piper pose layout')
                    for side in spec['sides']:
                        j=0 if side=='left' else 6;gcol=6 if side=='left' else 13
                        flange=np.c_[eef[:,j:j+3],R.from_euler('xyz',eef[:,j+3:j+6]).as_quat()]
                        pose=flange_to_tcp(flange);g=(states[:,gcol]<spec['threshold']).astype(np.int8)
                        rot=R.from_quat(flange[:,3:]).as_matrix();expected=flange[:,:3]+np.einsum('nij,j->ni',rot,[0,0,.145])
                        np.testing.assert_allclose(pose[:,:3],expected,atol=1e-13)
                        np.testing.assert_allclose(flange_to_tcp(pose,inverse=True),flange,atol=1e-13)
                        assert np.array_equal(pose[:,3:],flange[:,3:]);tcperrors.append(float(np.max(abs(pose[:,:3]-expected))))
                        row=pack(task,side,ep,t,pose,np.ones(len(t),bool),g,f'piper_{side}_base')
                        out=work/f'real_native/{side}/episode_{ep:06d}.npz';out.parent.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(out,times=t,pose_xyzw=pose,flange_pose_xyzw=flange,valid=row['valid'],gripper_binary=g,gripper_width_m=states[:,gcol],phase=row['phase'],gridt=row['gridt'],p=row['p'],r=row['r'])
                        armrecords[side]=dict(native=str(out),sha256=sha(out),health=row['health'],frame=row['frame'])
                else:
                    original=Path(item['path']);source=original
                    assert sha(original)==item['sha256']
                    if original.name!='eef_raw.json':
                        old_repair=read(original).get('metadata',{}).get('grasp_event_repair')
                        if not old_repair:raise ValueError('Unexpected non-raw ego input')
                        original=Path(old_repair['source_path']);source=original
                        assert sha(original)==old_repair['source_sha256']
                    if len(spec['sides'])==1:
                        source,repair=prepare_ego(original,work)
                        if repair is not None:repairs.append(dict(episode=ep,**repair))
                    tr=load_eef_json(source,ep);t=tr.timestamps_s
                    for side in spec['sides']:
                        arm=tr.sides[side];row=pack(task,side,ep,t,arm.pose_xyzw,arm.valid,arm.gripper_binary,arm.frame_name)
                        out=work/f'ego_native/{side}/episode_{ep:06d}.npz';out.parent.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(out,times=t,pose_xyzw=arm.pose_xyzw,valid=arm.valid,gripper_binary=arm.gripper_binary,phase=row['phase'],gridt=row['gridt'],p=row['p'],r=row['r'])
                        armrecords[side]=dict(native=str(out),sha256=sha(out),health=row['health'],frame=row['frame'],original_eef=str(original),original_sha256=sha(original))
                record=dict(domain=domain,episode=ep,source=str(source),source_sha256=sha(source),video=str(path),scene=features,arms=armrecords,frames=len(t))
                records.append(record)
                if ep in selected[domain]:
                    cv2.putText(preview,f'{domain} {task} {ep}',(8,24),0,.65,(0,0,255),2);previews.append((domain,ep,preview))
            except ValueError as ex:excluded.append(dict(domain=domain,episode=ep,reason=str(ex)))
            if len(records)%25==0:print('PREPARE',task,domain,ep,len(records),flush=True)
    source=[r for r in records if r['domain']=='ego'];target=[r for r in records if r['domain']=='real']
    if len(source)<6 or len(target)<=75:raise ValueError(f'Insufficient healthy records: ego={len(source)},real={len(target)}')
    write(work/'geometry.json',dict(task=task,records=records,exclusions=excluded,tool_transform=scene_tool_config(),spec=spec))
    write(work/'grasp_event_repairs.json',repairs)
    write(work/'reference_conversion_validation.json',dict(status='passed',episodes=len(target),active_sides=spec['sides'],tool_transform=scene_tool_config(),max_matrix_error_m=max(tcperrors),orientation_unchanged=True))
    rows=[]
    real=[im for domain,ep,im in previews if domain=='real'];egos=[im for domain,ep,im in previews if domain=='ego']
    for a,b in zip(real,egos):rows.append(np.hstack([a,b]))
    if rows:cv2.imwrite(str(work/'landmarks.jpg'),np.vstack(rows))
    write(work/'prepare_complete.json',dict(ego=len(source),real=len(target),exclusions=len(excluded)))
    print('PREPARE COMPLETE',task,len(source),len(target),'excluded',len(excluded),flush=True)


def load_rows(task,records):
    sides=TASKS[task]['sides'];out={s:[] for s in sides}
    for rec in records:
        for side in sides:
            a=rec['arms'][side];assert sha(a['native'])==a['sha256'];z=np.load(a['native'])
            row=pack(task,side,rec['episode'],z['times'],z['pose_xyzw'],z['valid'],z['gripper_binary'],a['frame'])
            row['scene']=rec['scene']['features'][side];out[side].append(row)
    return out


def fit_model(sp,sr,ss,tp,tr,ts):
    # Domain-centered SO(3) charts avoid cross-embodiment rotations near pi.
    source_mean=np.asarray([R.from_matrix(sr[:,k]).mean().as_matrix() for k in range(sr.shape[1])])
    target_mean=np.asarray([R.from_matrix(tr[:,k]).mean().as_matrix() for k in range(tr.shape[1])])
    offset=np.einsum('tij,tkj->tik',target_mean,source_mean)
    aligned=np.einsum('tij,ntjk->ntik',offset,sr)
    model=SceneBridge().fit(sp,aligned,ss,tp,tr,ts)
    return model,offset


def predict(model,offset,p,r,s):return model.predict(p,np.einsum('tij,ntjk->ntik',offset,r),s)


def fit(task):
    work=BASE/task;geo=read(work/'geometry.json');spec=TASKS[task];sides=spec['sides']
    srcrecs=[r for r in geo['records'] if r['domain']=='ego'];targrecs=[r for r in geo['records'] if r['domain']=='real']
    source=load_rows(task,srcrecs);target=load_rows(task,targrecs);order=np.random.default_rng(1112).permutation(len(targrecs))
    split=dict(seed=1112,paired_correspondence_used=False,ego_ids=[r['episode'] for r in srcrecs],common_holdout_real_ids=[targrecs[i]['episode'] for i in order[75:]],calibration={str(n):dict(train=[targrecs[i]['episode'] for i in order[:n]],holdout=[targrecs[i]['episode'] for i in order[n:]]) for n in [25,50,75]})
    write(work/'split.json',split);outputs={};validations=[];kinematics=[]
    for side in sides:
        sp=np.asarray([r['p'] for r in source[side]]);sr=np.asarray([r['r'] for r in source[side]])
        tp=np.asarray([r['p'] for r in target[side]]);tr=np.asarray([r['r'] for r in target[side]])
        positions=np.concatenate([r['pose'][:,:3] for r in target[side]]);bounds=np.array([positions.min(0),positions.max(0)])
        np.savez_compressed(work/f'phase_inputs_{side}.npz',source_ids=split['ego_ids'],target_ids=[r['episode'] for r in targrecs],source_p=sp,source_r=sr,target_p=tp,target_r=tr,source_scene=[r['scene']['normalized'] for r in source[side]],target_scene=[r['scene']['normalized'] for r in target[side]])
        for method in ['pixel','normalized']:
            ss=np.asarray([r['scene'][method] for r in source[side]]);ts=np.asarray([r['scene'][method] for r in target[side]])
            for n in [25,50,75]:
                ix=order[:n];model,offset=fit_model(sp,sr,ss,tp[ix],tr[ix],ts[ix]);cp,cr=predict(model,offset,sp,sr,ss)
                out=work/side/method/f'r{n}';out.mkdir(parents=True,exist_ok=True)
                artifact=dict(schema='tate.piper_task_scene_bridge',version=1,task=task,side=side,method=method,real_count=n,core=model.artifact(),orientation_pre_rotation=offset.tolist(),orientation_definition='phasewise unpaired domain means aligned before SO(3) residual transport; target axes unchanged',target_frame=f'piper_{side}_base',reference_point='grasp_center_tcp',tool_transform=scene_tool_config(side),scene_reference=spec['reference'],train_real_ids=split['calibration'][str(n)]['train'],source_ego_ids=split['ego_ids'],paired_correspondence_used=False,phase_anchor_policy='first open, first close, first release; recording-end close retained in gripper only' if task=='cola' else 'all three manipulation events')
                write(out/'model.json',artifact);saved=read(out/'model.json');restored=SceneBridge.from_artifact(saved['core'])
                rp,rr=predict(restored,np.asarray(saved['orientation_pre_rotation']),sp,sr,ss)
                reload_error=max(float(np.max(abs(cp-rp))),float(np.max(abs(cr-rr))));assert reload_error<1e-10
                rng=np.random.default_rng(145);a=rng.permutation(len(sp));b=rng.permutation(n)
                pm,po=fit_model(sp[a],sr[a],ss[a],tp[ix[b]],tr[ix[b]],ts[ix[b]])
                pp,pr=predict(pm,po,sp,sr,ss);perm_error=max(float(np.max(abs(cp-pp))),float(np.max(abs(cr-pr))));assert perm_error<1e-8
                np.savez_compressed(out/'phase_predictions.npz',episode_ids=split['ego_ids'],p=cp,r=cr)
                outputs[side,method,n]=[];seals={};event_error=0.;outside=0;count=0;ls=[];ars=[]
                for j,row in enumerate(source[side]):
                    pose=native(row,cp[j],cr[j]);assert np.isfinite(pose).all()
                    np.testing.assert_allclose(np.linalg.norm(pose[:,3:],axis=1),1,atol=1e-12)
                    for ev in row['events']:
                        node=(ev.ordinal+1)*20;k=ev.frame_index
                        error=max(float(np.max(abs(pose[k,:3]-cp[j,node]))),float((R.from_quat(pose[k,3:]).inv()*R.from_matrix(cr[j,node])).magnitude()))
                        event_error=max(event_error,error);assert error<1e-8
                    delta=np.diff(row['t']);ls.extend((np.linalg.norm(np.diff(pose[:,:3],axis=0),axis=1)/delta).tolist())
                    ars.extend((np.degrees((R.from_quat(pose[1:,3:])*R.from_quat(pose[:-1,3:]).inv()).magnitude())/delta).tolist())
                    outside+=int(np.any((pose[:,:3]<bounds[0]-.05)|(pose[:,:3]>bounds[1]+.05),axis=1).sum());count+=len(pose)
                    path=out/f'corrected_native/episode_{row["episode"]:06d}.npz';path.parent.mkdir(exist_ok=True);full=np.c_[pose,row['g']]
                    np.savez_compressed(path,timestamps_s=row['t'],pose_xyzw=pose,valid=row['valid'],gripper_binary=row['g'],state=full[:-1],action=full[1:],transition_valid=row['valid'][:-1]&row['valid'][1:],source_frame_index=np.arange(len(pose)),target_frame=np.array(f'piper_{side}_base'),reference_point=np.array('grasp_center_tcp'))
                    z=np.load(path);assert np.array_equal(z['pose_xyzw'],pose) and np.array_equal(z['action'][:-1],z['state'][1:])
                    seals[path.name]=sha(path);write(path.with_suffix('.json'),dict(schema='tate.cross_embodiment_eef',task=task,side=side,episode=row['episode'],frame=f'piper_{side}_base',reference_point='grasp_center_tcp',tool_transform=scene_tool_config(side),model=str(out/'model.json'),model_sha256=sha(out/'model.json'),npz_sha256=seals[path.name],pose_layout='xyz_m + quaternion_xyzw',gripper='0=open,1=closed',state_action_alignment='next native source frame'))
                    outputs[side,method,n].append(pose)
                write(out/'prediction_seals.json',dict(model_sha256=sha(out/'model.json'),native_sha256=seals,phase_sha256=sha(out/'phase_predictions.npz')))
                validations.append(dict(side=side,method=method,real_count=n,exports=len(source[side]),reload_error=reload_error,independent_domain_permutation_error=perm_error,event_node_error=event_error))
                kinematics.append(dict(side=side,method=method,real_count=n,linear_speed_m_s_quantiles=np.quantile(ls,[.5,.9,.99,1]).tolist(),angular_speed_deg_s_quantiles=np.quantile(ars,[.5,.9,.99,1]).tolist(),outside_observed_target_bbox_plus_5cm_fraction=outside/count,not_execution_or_reachability_validation=True))
                print('FITTED',task,side,method,n,len(source[side]),flush=True)
    write(work/'model_validation.json',dict(status='passed',runs=validations));write(work/'kinematic_diagnostics.json',kinematics)
    evaluate(task,source,target,order,outputs)


def evaluate(task,source,target,order,outputs):
    global DTW_VALIDATION
    work=BASE/task;spec=TASKS[task];sides=spec['sides']
    if DTW_VALIDATION is None:
        DTW_VALIDATION=compile_dtw()
        write(BASE/'dtw_implementation_validation.json',DTW_VALIDATION)
    joint_source=np.concatenate([np.asarray([r['scene']['normalized'] for r in source[s]]) for s in sides],axis=1)
    joint_target=np.concatenate([np.asarray([r['scene']['normalized'] for r in target[s]]) for s in sides],axis=1)
    config=dict(method='position_dtw',sample_count=200,max_invalid_gap_s=.25,segment=dict(start_event=0,end_event=2),dtw_window_ratio=None)
    details=[];summaries=[];matches=[]
    for n in [25,50,75]:
        train=order[:n];holdout=order[n:];dist=cdist(joint_source,joint_target[holdout]);nearest=np.argmin(dist,axis=1)
        means={}
        for side in sides:
            p=np.mean([target[side][k]['p'] for k in train],axis=0)
            rr=np.asarray([target[side][k]['r'] for k in train]);r=np.asarray([R.from_matrix(rr[:,t]).mean().as_matrix() for t in range(rr.shape[1])]);means[side]=(p,r)
        for j in range(len(joint_source)):
            k=holdout[nearest[j]];distance=float(dist[j,nearest[j]])
            matches.append(dict(real_count=n,ego_episode=source[sides[0]][j]['episode'],piper_episode=target[sides[0]][k]['episode'],scene_distance=distance,selection='nearest heldout normalized initial scene; concatenate both cans for cola',is_ground_truth=False))
            for side in sides:
                row=source[side][j];ref=target[side][k]
                for method in ['global_phase_mean','pixel','normalized']:
                    pose=native(row,*means[side]) if method=='global_phase_mean' else outputs[side,method,n][j]
                    candidate=trajectory(row['episode'],row['t'],pose,row['valid'],row['g'],side,ref['frame'])
                    alignment=align_pair(candidate,ref['trajectory'],side,config);metric=evaluate_pair_side(candidate,ref['trajectory'],side,alignment,config)
                    i1=row['events'][1].frame_index;i2=ref['events'][1].frame_index
                    details.append(dict(task=task,side=side,method=method,real_count=n,ego_episode=row['episode'],piper_episode=ref['episode'],scene_distance=distance,close_scene=distance<=.25,dtw_pos_mm=metric['D_pos_m']*1000,dtw_rot_deg=metric['D_rot_deg'],grasp_pos_mm=float(np.linalg.norm(pose[i1,:3]-ref['pose'][i2,:3])*1000),grasp_rot_deg=float(np.degrees((R.from_quat(pose[i1,3:]).inv()*R.from_quat(ref['pose'][i2,3:])).magnitude()))))
            if j%30==0:print('EVAL',task,n,j,flush=True)
        for side in sides:
            for method in ['global_phase_mean','pixel','normalized']:
                for cohort in ['all_scene_neighbors','close_scene_neighbors']:
                    rows=[r for r in details if r['real_count']==n and r['side']==side and r['method']==method and (cohort=='all_scene_neighbors' or r['close_scene'])]
                    summary=dict(task=task,side=side,method=method,real_count=n,cohort=cohort,n=len(rows),unique_real_references=len(set(r['piper_episode'] for r in rows)),is_ground_truth_error=False)
                    for key in ['scene_distance','dtw_pos_mm','dtw_rot_deg','grasp_pos_mm','grasp_rot_deg']:summary[key]=float(np.mean([r[key] for r in rows])) if rows else None
                    summaries.append(summary)
    csvwrite(work/'per_scene_neighbor.csv',details);csvwrite(work/'diagnostic_summary.csv',summaries);write(work/'scene_neighbor_matches.json',matches)
    geo=read(work/'geometry.json')
    result=dict(status='complete',task=task,active_sides=sides,corrected_ego=len(joint_source),healthy_piper=len(joint_target),primary_real_count=50,primary_method='normalized',reference_point='grasp_center_tcp',tool_transform=scene_tool_config(),gripper_threshold_m=spec['threshold'],scene_reference=spec['reference'],orientation='phasewise unpaired domain mean prealignment; target Piper axes retained',paired_ground_truth_available=False,metrics='DTW repository 200 native-time samples from first open through first release; grasp at first close',warning='Heldout initial-scene-neighbor distances, not paired GT accuracy. Raw ego/Piper base frames not directly comparable.',exclusions=geo['exclusions'],grasp_event_repairs=read(work/'grasp_event_repairs.json'),runs=summaries)
    write(work/'results.json',result);plot(task,result)


def plot(task,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sides=TASKS[task]['sides'];work=BASE/task
    fig,axes=plt.subplots(len(sides),3,figsize=(14,4.4*len(sides)),squeeze=False,constrained_layout=True)
    for i,side in enumerate(sides):
        z=np.load(work/f'phase_inputs_{side}.npz');pred=np.load(work/side/'normalized/r50/phase_predictions.npz')
        a=axes[i,0];a.scatter(*z['source_scene'].T,s=12,label='ego');a.scatter(*z['target_scene'].T,s=12,label='Piper');a.set(title=f'{side}: initial scene (no pairing)',xlabel='relative u / reference width',ylabel='relative v / reference height');a.legend()
        a=axes[i,1];a.scatter(z['target_p'][:,40,0],z['target_p'][:,40,1],s=12,label='Piper grasp TCP');a.scatter(pred['p'][:,40,0],pred['p'][:,40,1],s=12,label='corrected ego r50');a.set(title=f'{side}: grasp TCP distributions',xlabel='Piper base x (m)',ylabel='Piper base y (m)');a.legend(fontsize=8)
        a=axes[i,2];rows=[r for r in result['runs'] if r['side']==side and r['real_count']==50 and r['cohort']=='all_scene_neighbors'];a.bar(['Global mean','Raw pixels','Normalized'],[r['dtw_pos_mm'] for r in rows]);a.set(title=f'{side}: heldout scene-neighbor DTW\nNOT paired GT error',ylabel='position distance (mm)')
    fig.suptitle(f'{task}: Piper grasp-center TCP (145 mm), r50')
    fig.savefig(work/'diagnostics.png',dpi=170);fig.savefig(work/'diagnostics.pdf');plt.close(fig)


def report():
    results=[read(BASE/task/'results.json') for task in TASKS if (BASE/task/'results.json').exists()]
    lines=['# Piper 新任务跨本体 TCP 校正评估','', '所有真机先沿法兰局部 +z 转换 145 mm 至抓取中心 TCP，姿态轴保留 Piper 定义。位置/姿态均采用 SceneBridge；主版本 50 条真机，另保存 25/75 条。','', 'bowl：相对目标碗中心，以目标碗宽高归一化。hanging：以挂架底座椭圆作为尺度，使用杯子底部中心，减轻杯身高度的视差。cola：以盒子宽高归一化两罐底部中心，左右臂独立拟合；诊断时拼接两罐初始特征，为左右臂选择同一条留出真机。','', '姿态先按相位对齐两域各自的无配对均值，再拟合 SO(3) 残差，避免不同本体轴向偏差靠近旋转向量的 pi 分支。均值只使用对应训练真机与 ego，未使用留出真机拟合。','', '**没有跨本体逐条 GT。以下是相近初始场景的留出轨迹距离，不是实际抓取误差或配对校正精度。原始 ARX 与 Piper 坐标不可直接相减；基线均已在 Piper TCP 定义下。**','', '| 任务 | 臂 | 方法（r50） | ego数 | 独立参考数 | DTW位置 mm | DTW姿态 ° | 首次闭合点 mm | 首次闭合姿态 ° |','|---|---|---|---:|---:|---:|---:|---:|---:|']
    for result in results:
        for r in result['runs']:
            if r['real_count']==50 and r['cohort']=='all_scene_neighbors':lines.append('| '+ ' | '.join([r['task'],r['side'],r['method'],str(r['n']),str(r['unique_real_references']),*[f'{r[k]:.2f}' for k in ['dtw_pos_mm','dtw_rot_deg','grasp_pos_mm','grasp_rot_deg']]])+' |')
        lines+=['',f"{result['task']}：有效 ego {result['corrected_ego']}，有效 Piper {result['healthy_piper']}；排除记录 {len(result['exclusions'])}，source-only 事件修复 {len(result['grasp_event_repairs'])}。夹爪阈值 {result['gripper_threshold_m']} m（小于阈值为闭合）。",'']
    lines+=['', '目录：`outputs/piper_tasks_1112/{task}/{side}/normalized/r50/corrected_native/`。每条 NPZ 及 JSON 保留 ego 原生时间、有效帧、夹爪、当前帧状态及下一帧动作。模型/工具参数/源哈希均随产物保存。','', '抽样种子 1112；25/50/75 条为嵌套训练前缀，但留出集合不同。原始像素对照与尺度归一化模型使用完全相同的评估匹配，未按轨迹误差挑匹配。归一化假设相同参考物尺寸及相近视角方向，不是跨相机标定。','', '仅为离线校正，未做真机执行或可达性验证。','']
    (BASE/'report.md').write_text('\n'.join(lines));write(BASE/'results_summary.json',results)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tasks',nargs='+',default=list(TASKS));ap.add_argument('--stage',choices=['prepare','fit','all'],default='all');args=ap.parse_args()
    BASE.mkdir(parents=True,exist_ok=True);signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(BASE/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(BASE/'tool_transform_validation.json',validate_tool_transform())
    write(BASE/'source_fingerprints.json',{name:sha(ROOT/name) for name in ['scripts/run_piper_three_tasks.py','scripts/audit_piper_three_tasks.py','correction/piper_scene_features.py','correction/piper_tcp.py','correction/unpaired_scene_bridge.py','correction/scene_transport.py','evaluation/align.py','evaluation/metrics.py','evaluation/events.py','scripts/run_scenebridge_1103.py']})
    status=dict(state='running',pid=os.getpid(),tasks=args.tasks,started_at=time.time())
    try:
        for task in args.tasks:
            status.update(current_task=task,stage=args.stage);write(BASE/'pipeline_status.json',status)
            if args.stage in ['prepare','all'] and not (BASE/task/'prepare_complete.json').exists():prepare(task)
            if args.stage in ['fit','all'] and not (BASE/task/'results.json').exists():fit(task)
            report()
        status.update(state='complete',finished_at=time.time());write(BASE/'pipeline_status.json',status)
        print('PIPELINE COMPLETE',flush=True)
    except Exception:
        status.update(state='failed',traceback=traceback.format_exc());write(BASE/'pipeline_status.json',status);raise


if __name__=='__main__':main()
