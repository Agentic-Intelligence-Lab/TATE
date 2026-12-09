"""Unpaired ARX-camera ego -> Piper recorded end-pose SceneBridge experiment.

No cross-embodiment episode pairing is assumed. Scene-nearest held-out distances
are diagnostics, not GT accuracy. Exports have an explicit Piper frame/schema.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R, RotationSpline, Slerp
from scipy.spatial.distance import cdist
from correction.unpaired_scene_bridge import SceneBridge
from evaluation.events import extract_events,event_health
from evaluation.types import ArmTrajectory,DualArmTrajectory
from evaluation.loaders.eef_json import load_eef_json
from evaluation.align import align_pair
from evaluation.metrics import evaluate_pair_side
from scripts.run_scenebridge_1103 import prepare_ego
from scripts.evaluate_five_task_corrections import compile_dtw

ROOT=Path('/mnt/data/xule/TATE')
WORK=ROOT/'outputs/piper_cube_1106'
EGO=Path('/mnt/data/xule/Data_TATE_1103/cube_1106')
GRID=np.linspace(0,4,81)
FRAME='piper_right_base'
REFERENCE_POINT='recorded_flange'
POSE_SEMANTICS='Piper controller end-pose as recorded; no additional tool offset'
TOOL_CONFIG=None


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def csvwrite(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def trajectory(ep,t,pose,valid,g,frame):
    return DualArmTrajectory(ep,t,{'right':ArmTrajectory(pose,np.asarray(valid,bool),np.asarray(g,np.int8),frame)})


def pack(ep,t,pose,valid,g,frame):
    tr=trajectory(ep,t,pose,valid,g,frame)
    events=extract_events(tr,'right');health=event_health(events,['open','close','open'])
    if not health['valid']:raise ValueError(str(health))
    ix=np.flatnonzero(valid)
    knots=t[[ix[0],*[e.frame_index for e in events],ix[-1]]]
    if np.any(np.diff(knots)<=0):raise ValueError('Non-increasing event knots')
    if np.any(np.diff(t)<=0):raise ValueError('Non-increasing native timestamps')
    phase=np.interp(t,knots,np.arange(5));gridt=np.interp(GRID,np.arange(5),knots)
    p=np.column_stack([np.interp(gridt,t[ix],pose[ix,k]) for k in range(3)])
    r=Slerp(t[ix],R.from_quat(pose[ix,3:]))(gridt).as_matrix()
    return dict(episode=ep,t=t,pose=pose,valid=valid,g=g,phase=phase,gridt=gridt,p=p,r=r,trajectory=tr,events=events,health=health)


def detect(im,color,domain):
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV);h,s,v=cv2.split(hsv)
    mask=((((h>164)|(h<8)) if color=='red' else ((h>85)&(h<120)))&(s>70)&(v>40)).astype(np.uint8)
    height,width=mask.shape;mask[:int(.2*height)]=0;mask[int(.9*height):]=0;mask[:,:int(.1*width)]=0;mask[:,int(.9*width):]=0
    # Initial ARX workspace is above the parked human hand; skin can otherwise
    # dominate a red HSV component. This ROI is image-only, not pose-error tuned.
    if domain=='ego' and color=='red':
        mask[int(.65*height):]=0
    n,_,stats,centers=cv2.connectedComponentsWithStats(mask,8)
    candidates=[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>100]
    if not candidates:return None
    i=max(candidates,key=lambda j:stats[j,cv2.CC_STAT_AREA])
    return dict(uv=centers[i].tolist(),bbox=stats[i,:4].tolist(),area=int(stats[i,cv2.CC_STAT_AREA]))


def scene(video,domain):
    cap=cv2.VideoCapture(str(video));points={c:[] for c in ['red','blue']};preview=None
    for k in [0,5,10]:
        cap.set(cv2.CAP_PROP_POS_FRAMES,k);ok,im=cap.read()
        if not ok:raise ValueError(f'Cannot read initial frame {k}: {video}')
        if k==0:preview=im.copy()
        for color in points:
            found=detect(im,color,domain)
            if found is not None:points[color].append(found)
    cap.release();landmarks={}
    for color,pts in points.items():
        if len(pts)!=3:raise ValueError(f'Missing initial {color} landmark: {video}')
        center=np.median([p['uv'] for p in pts],axis=0)
        jitter=float(np.linalg.norm(np.asarray([p['uv'] for p in pts])-center,axis=1).max())
        if jitter>=5:raise ValueError(f'Unstable initial {color} landmark {jitter}: {video}')
        bbox=np.median([p['bbox'] for p in pts],axis=0)
        landmarks[color]=dict(uv=center.tolist(),bbox=bbox.tolist(),jitter_px=jitter)
        cv2.circle(preview,tuple(np.rint(center).astype(int)),5,(0,255,0),2)
        x,y,w,h=np.rint(bbox).astype(int);cv2.rectangle(preview,(x,y),(x+w,y+h),(0,255,0),1)
    delta=np.asarray(landmarks['red']['uv'])-landmarks['blue']['uv']
    scale=np.asarray(landmarks['blue']['bbox'][2:])
    return dict(landmarks=landmarks,pixel=(delta/100).tolist(),tray_normalized=(delta/scale).tolist()),preview


def geometry():
    source=read(WORK/'source_audit.json');piper=Path(source['piper_root']);records=[];excluded=[];images=[]
    for domain,ids in [('piper',range(100)),('ego',[r['episode'] for r in source['arx_episodes'] if r['domain']=='ego'])]:
        for ep in ids:
            video=piper/f'videos/chunk-000/observation.images.head/episode_{ep:06d}.mp4' if domain=='piper' else EGO/f'videos/observation.images.head/chunk-000/file-{ep:03d}.mp4'
            try:
                sc,preview=scene(video,domain)
                record=dict(domain=domain,episode=ep,video=str(video),scene=sc)
                if domain=='piper':
                    path=piper/f'data/chunk-000/episode_{ep:06d}.parquet';tab=pq.read_table(path)
                    eef=np.asarray(tab['observation.ee_pose'].to_pylist(),np.float64)[:,6:12]
                    state=np.asarray(tab['observation.state'].to_pylist(),np.float64)
                    t=np.asarray(tab['real_observation_timestamp_s'].to_pylist(),np.float64);t=t-t[0]
                    pose=np.c_[eef[:,:3],R.from_euler('xyz',eef[:,3:]).as_quat()]
                    g=(state[:,13]<.08).astype(np.int8);valid=np.ones(len(t),bool)
                    row=pack(ep,t,pose,valid,g,FRAME)
                    target=WORK/'piper_native'/f'episode_{ep:06d}.npz';target.parent.mkdir(exist_ok=True)
                    np.savez_compressed(target,times=t,pose_xyzw=pose,valid=valid,gripper_binary=g,gripper_width_m=state[:,13],phase=row['phase'],gridt=row['gridt'],p=row['p'],r=row['r'])
                    record.update(source_path=str(path),source_sha256=sha(path),native_path=str(target),health=row['health'],frames=len(t))
                records.append(record)
                if ep in ([0,25,50,99] if domain=='piper' else [1,51,101,199]):
                    cv2.putText(preview,f'{domain} {ep}',(10,25),0,.7,(0,0,255),2);images.append(preview)
            except ValueError as e:excluded.append(dict(domain=domain,episode=ep,reason=str(e)))
            if ep%25==0:print('geometry',domain,ep,flush=True)
    write(WORK/'geometry.json',dict(records=records,exclusions=excluded,scene_definition='object-minus-tray centroid; pixel /100 or divided by tray bounding-box width/height',piper_gripper='closed iff width < 0.08 m',piper_euler='extrinsic xyz radians; Rz(yaw) Ry(pitch) Rx(roll)',piper_frame=FRAME))
    if len(images)==8:cv2.imwrite(str(WORK/'landmarks.jpg'),np.vstack([np.hstack([images[i],images[i+4]]) for i in range(4)]))
    print('GEOMETRY COMPLETE',len(records),'excluded',excluded,flush=True)


def native(row,p,r):
    ps=CubicSpline(GRID,p,bc_type='natural');rs=RotationSpline(row['gridt'],R.from_matrix(r))
    quaternions=rs(row['t']).as_quat()
    for i in range(1,len(quaternions)):
        if np.dot(quaternions[i-1],quaternions[i])<0:quaternions[i]*=-1
    pose=np.c_[ps(row['phase']),quaternions]
    return pose


def fit():
    geo=read(WORK/'geometry.json');scenes={(r['domain'],r['episode']):r for r in geo['records']}
    fingerprint_paths=[ROOT/p for p in ['scripts/piper_cube_bridge.py','scripts/run_scenebridge_1103.py','correction/unpaired_scene_bridge.py','correction/scene_transport.py','evaluation/align.py','evaluation/metrics.py','evaluation/events.py','cfg/preprocess/base/RealSenseD405.yaml']]
    fingerprint_paths.append(Path('/mnt/data/xule/LifEgo/thirdparty/agx_arm_urdf/piper/urdf/piper_description.urdf'))
    write(WORK/'source_fingerprints.json',{str(p):sha(p) for p in fingerprint_paths})
    scene_audit={}
    for method in ['pixel','tray_normalized']:
        arrays={d:np.asarray([r['scene'][method] for r in geo['records'] if r['domain']==d]) for d in ['ego','piper']}
        scene_audit[method]=dict(domain_quantiles={d:np.quantile(a,[.05,.5,.95],axis=0).tolist() for d,a in arrays.items()},nearest_scene_distance_quantiles=np.quantile(cdist(arrays['ego'],arrays['piper']).min(1),[.5,.9,1]).tolist())
    write(WORK/'scene_scale_audit.json',scene_audit)
    excluded=list(geo['exclusions']);source=[];repairs=[]
    for rec in read(WORK/'source_audit.json')['arx_episodes']:
        if rec['domain']!='ego' or ('ego',rec['episode']) not in scenes:continue
        ep=rec['episode'];paths=list((WORK/'preprocess').glob(f'*/artifacts/eef/*/episode_{ep:06d}/eef_raw.json'));assert len(paths)==1
        try:
            path,repair=prepare_ego(paths[0],WORK)
            if repair is not None:repairs.append(dict(episode=ep,**repair))
            tr=load_eef_json(path,ep);arm=tr.sides['right']
            row=pack(ep,tr.timestamps_s,arm.pose_xyzw,arm.valid,arm.gripper_binary,arm.frame_name)
            row.update(source_path=str(path),source_sha256=sha(path),scene=scenes['ego',ep]['scene']);source.append(row)
        except ValueError as e:excluded.append(dict(domain='ego',episode=ep,reason=str(e)))
    target=[]
    for (domain,ep),rec in scenes.items():
        if domain!='piper':continue
        z=np.load(rec['native_path']);row=pack(ep,z['times'],z['pose_xyzw'],z['valid'],z['gripper_binary'],FRAME)
        row.update(scene=rec['scene'],source_path=rec['source_path'],source_sha256=rec['source_sha256']);target.append(row)
    assert len(target)>75 and len(source)>=6
    write(WORK/'exclusions.json',excluded);write(WORK/'grasp_event_repairs.json',repairs)
    write(WORK/'ego_health.json',[dict(episode=r['episode'],source_path=r['source_path'],source_sha256=r['source_sha256'],frames=len(r['t']),valid_frames=int(r['valid'].sum()),health=r['health']) for r in source])
    order=np.random.default_rng(1107).permutation(len(target))
    split={str(n):dict(train_episodes=[target[i]['episode'] for i in order[:n]],holdout_episodes=[target[i]['episode'] for i in order[n:]]) for n in [25,50,75]}
    write(WORK/'split.json',dict(seed=1107,source_episode_ids=[r['episode'] for r in source],target=split,paired_correspondence_used=False))
    sp=np.asarray([r['p'] for r in source]);sr=np.asarray([r['r'] for r in source])
    tp=np.asarray([r['p'] for r in target]);tr=np.asarray([r['r'] for r in target])
    np.savez_compressed(WORK/'phase_inputs.npz',source_ids=[r['episode'] for r in source],target_ids=[r['episode'] for r in target],source_p=sp,source_r=sr,target_p=tp,target_r=tr,source_scene=[r['scene']['tray_normalized'] for r in source],target_scene=[r['scene']['tray_normalized'] for r in target])
    outputs={};checks=[];kinematics=[]
    target_positions=np.concatenate([r['pose'][:,:3] for r in target]);bounds=np.array([target_positions.min(0),target_positions.max(0)])
    for method in ['pixel','tray_normalized']:
        ss=np.asarray([r['scene'][method] for r in source]);ts=np.asarray([r['scene'][method] for r in target])
        for n in [25,50,75]:
            ix=order[:n];model=SceneBridge().fit(sp,sr,ss,tp[ix],tr[ix],ts[ix]);cp,cr=model.predict(sp,sr,ss)
            out=WORK/method/f'r{n}';out.mkdir(parents=True,exist_ok=True)
            artifact=model.artifact();artifact['provenance']=dict(method=method,source='ARX-camera ego cube_1106',target='Piper measured observation.ee_pose',source_frame=source[0]['trajectory'].sides['right'].frame_name,target_frame=FRAME,target_pose_semantics='Piper controller end-pose, as recorded; no additional tool offset',real_count=n,train_episode_ids=split[str(n)]['train_episodes'],source_episode_ids=[r['episode'] for r in source],paired_correspondence_used=False,source_domain='transductive all healthy ego',scene_assumption='shared object/target size and similarly oriented views; tray bbox normalizes image scale' if method=='tray_normalized' else 'original pixel scene feature without camera-scale alignment')
            artifact['provenance'].update(target_pose_semantics=POSE_SEMANTICS,target_reference_point=REFERENCE_POINT,tool_transform=TOOL_CONFIG)
            write(out/'model.json',artifact)
            restored=SceneBridge.from_artifact(read(out/'model.json')).predict(sp,sr,ss)
            reload_error=max(float(np.max(abs(a-b))) for a,b in zip((cp,cr),restored));assert reload_error<1e-10
            rng=np.random.default_rng(7711);a=rng.permutation(len(source));b=rng.permutation(n)
            permuted=SceneBridge().fit(sp[a],sr[a],ss[a],tp[ix[b]],tr[ix[b]],ts[ix[b]]).predict(sp,sr,ss)
            permutation_error=max(float(np.max(abs(a-b))) for a,b in zip((cp,cr),permuted));assert permutation_error<1e-8
            np.savez_compressed(out/'phase_predictions.npz',episode_ids=[r['episode'] for r in source],p=cp,r=cr)
            folder=out/'corrected_native';folder.mkdir(exist_ok=True);native_hashes={};max_event_delta=0.;linear_speeds=[];angular_speeds=[];outside=0;valid_count=0
            outputs[method,n]=[]
            for j,row in enumerate(source):
                pose=native(row,cp[j],cr[j]);outputs[method,n].append(pose)
                assert np.isfinite(pose).all() and np.max(abs(np.linalg.norm(pose[:,3:],axis=1)-1))<1e-10
                assert np.min(np.sum(pose[1:,3:]*pose[:-1,3:],axis=1))>=-1e-10
                good=row['valid'][:-1]&row['valid'][1:];dt=np.diff(row['t'])
                linear_speeds.extend((np.linalg.norm(np.diff(pose[:,:3],axis=0),axis=1)/dt)[good].tolist())
                angular_speeds.extend((np.degrees((R.from_quat(pose[1:,3:])*R.from_quat(pose[:-1,3:]).inv()).magnitude())/dt)[good].tolist())
                valid_positions=pose[row['valid'],:3];valid_count+=len(valid_positions)
                outside+=int(np.any((valid_positions<bounds[0]-.05)|(valid_positions>bounds[1]+.05),axis=1).sum())
                for event in row['events']:
                    k=event.frame_index;node=(event.ordinal+1)*20
                    delta=max(float(np.max(abs(pose[k,:3]-cp[j,node]))),float((R.from_quat(pose[k,3:]).inv()*R.from_matrix(cr[j,node])).magnitude()))
                    max_event_delta=max(max_event_delta,delta);assert delta<1e-8
                path=folder/f'episode_{row["episode"]:06d}.npz';state=np.c_[pose,row['g']]
                np.savez_compressed(path,timestamps_s=row['t'],pose_xyzw=pose,gripper_binary=row['g'],valid=row['valid'],state=state[:-1],action=state[1:],transition_valid=row['valid'][:-1]&row['valid'][1:],source_frame_index=np.arange(len(pose)),target_frame=np.array(FRAME))
                z=np.load(path);assert np.array_equal(z['pose_xyzw'],pose) and np.array_equal(z['gripper_binary'],row['g']) and np.array_equal(z['valid'],row['valid'])
                assert np.array_equal(z['action'][:-1],z['state'][1:])
                native_hashes[path.name]=sha(path)
                write(path.with_suffix('.json'),dict(schema='tate.cross_embodiment_eef',version=1,episode=row['episode'],source_eef=row['source_path'],source_sha256=row['source_sha256'],npz=path.name,sha256=native_hashes[path.name],frame=FRAME,pose_semantics=POSE_SEMANTICS,reference_point=REFERENCE_POINT,tool_transform=TOOL_CONFIG,layout=['x_m','y_m','z_m','qx','qy','qz','qw','gripper_binary'],timestamps='original ego timestamps',model=str(out/'model.json'),model_sha256=sha(out/'model.json')))
            write(out/'prediction_seals.json',dict(model_sha256=sha(out/'model.json'),phase_sha256=sha(out/'phase_predictions.npz'),native_sha256=native_hashes))
            checks.append(dict(method=method,real_count=n,reload_error=reload_error,independent_domain_permutation_error=permutation_error,max_event_node_error=max_event_delta,native_exports=len(source)))
            kinematics.append(dict(method=method,real_count=n,speed_quantiles=[.5,.9,.99,1.],linear_speed_m_s=np.quantile(linear_speeds,[.5,.9,.99,1.]).tolist(),angular_speed_deg_s=np.quantile(angular_speeds,[.5,.9,.99,1.]).tolist(),outside_observed_piper_bbox_plus_5cm_fraction=outside/valid_count,not_a_reachability_or_execution_validation=True))
            print('FITTED AND SEALED',method,n,len(source),flush=True)
    write(WORK/'model_validation.json',dict(status='passed',models=checks))
    write(WORK/'kinematic_diagnostics.json',dict(observed_piper_bbox_m=bounds.tolist(),runs=kinematics))
    evaluate(source,target,order,outputs)


def evaluate(source,target,order,outputs):
    write(WORK/'dtw_implementation_validation.json',compile_dtw())
    config=dict(method='position_dtw',sample_count=200,max_invalid_gap_s=.25,segment=dict(start_event=0,end_event=2),dtw_window_ratio=None)
    ss=np.asarray([r['scene']['tray_normalized'] for r in source]);ts=np.asarray([r['scene']['tray_normalized'] for r in target])
    details=[];summaries=[];match_records=[]
    for n in [25,50,75]:
        train=order[:n];holdout=order[n:];dist=cdist(ss,ts[holdout]);nearest=np.argmin(dist,axis=1)
        mp=np.asarray([target[k]['p'] for k in train]).mean(0)
        mr=np.asarray([R.from_matrix(np.asarray([target[k]['r'][t] for k in train])).mean().as_matrix() for t in range(len(GRID))])
        for j,row in enumerate(source):
            k=holdout[nearest[j]];ref=target[k];scene_distance=float(dist[j,nearest[j]])
            match_records.append(dict(real_count=n,ego_episode=row['episode'],piper_episode=ref['episode'],scene_distance_tray_units=scene_distance,selection='nearest heldout initial scene; no trajectory/pose errors used',is_ground_truth=False))
            for method in ['global_phase_mean','pixel','tray_normalized']:
                pose=native(row,mp,mr) if method=='global_phase_mean' else outputs[method,n][j]
                candidate=trajectory(row['episode'],row['t'],pose,row['valid'],row['g'],FRAME)
                alignment=align_pair(candidate,ref['trajectory'],'right',config)
                metrics=evaluate_pair_side(candidate,ref['trajectory'],'right',alignment,config)
                i1=row['events'][1].frame_index;i2=ref['events'][1].frame_index
                grasp_pos=float(np.linalg.norm(pose[i1,:3]-ref['pose'][i2,:3])*1000)
                grasp_rot=float(np.degrees((R.from_quat(pose[i1,3:]).inv()*R.from_quat(ref['pose'][i2,3:])).magnitude()))
                details.append(dict(method=method,real_count=n,ego_episode=row['episode'],piper_episode=ref['episode'],scene_distance=scene_distance,close_scene=scene_distance<=.25,dtw_pos_mm=metrics['D_pos_m']*1000,dtw_rot_deg=metrics['D_rot_deg'],grasp_pos_mm=grasp_pos,grasp_rot_deg=grasp_rot))
            if j%30==0:print('DIAGNOSTICS',n,j,flush=True)
        for method in ['global_phase_mean','pixel','tray_normalized']:
            for cohort in ['all_scene_neighbors','close_scene_neighbors']:
                selected=[r for r in details if r['real_count']==n and r['method']==method and (cohort=='all_scene_neighbors' or r['close_scene'])]
                result=dict(method=method,real_count=n,cohort=cohort,n=len(selected),unique_heldout_references=len(set(r['piper_episode'] for r in selected)),is_ground_truth_error=False)
                for field in ['scene_distance','dtw_pos_mm','dtw_rot_deg','grasp_pos_mm','grasp_rot_deg']:
                    result[field]=float(np.mean([r[field] for r in selected])) if selected else None
                summaries.append(result)
    csvwrite(WORK/'per_scene_neighbor.csv',details);write(WORK/'scene_neighbor_matches.json',match_records)
    csvwrite(WORK/'diagnostic_summary.csv',summaries)
    output=dict(status='complete',source_ego_total=120,corrected_ego=len(source),healthy_piper=len(target),real_counts=[25,50,75],primary_method='tray_normalized',primary_real_count=50,target_frame=FRAME,target_reference_point=REFERENCE_POINT,tool_transform=TOOL_CONFIG,paired_ground_truth_available=False,metric_warning='Scene-neighbor distances are distribution-alignment diagnostics, not paired GT errors. Raw ARX coordinates and Piper coordinates are not directly comparable.',camera_adaptation='geometry-only scene scale normalization by tray bbox; images unmodified',exclusions=read(WORK/'exclusions.json'),grasp_event_repairs=len(read(WORK/'grasp_event_repairs.json')),runs=summaries)
    write(WORK/'results.json',output)
    plot_report(output)


def plot_report(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    z=np.load(WORK/'phase_inputs.npz');pred=np.load(WORK/'tray_normalized/r50/phase_predictions.npz')
    fig,axes=plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
    ax=axes[0,0];ax.scatter(*z['source_scene'].T,s=12,label='ego initial scenes');ax.scatter(*z['target_scene'].T,s=12,label='Piper initial scenes');ax.set(xlabel='cube-tray u / tray width',ylabel='cube-tray v / tray height',title='Scene geometry (no episode pairing)');ax.legend(fontsize=8)
    for k,axis in enumerate('xyz'):
        ax=axes.flat[k+1]
        for p,label,color in [(z['target_p'],'Piper real','C0'),(pred['p'],'Corrected ego r50','C1')]:
            mean=p[:,:,k].mean(0);std=p[:,:,k].std(0);ax.plot(GRID,mean,label=label,color=color);ax.fill_between(GRID,mean-std,mean+std,alpha=.15,color=color)
        ax.set(xlabel='event phase',ylabel=f'{axis} (m)',title=f'Piper-frame {axis}: mean +/- SD');ax.legend(fontsize=8)
    ax=axes[1,1];ax.scatter(z['target_p'][:,40,0],z['target_p'][:,40,1],s=15,label='Piper grasp');ax.scatter(pred['p'][:,40,0],pred['p'][:,40,1],s=15,label='Corrected ego grasp');ax.set(xlabel='Piper x (m)',ylabel='Piper y (m)',title='Grasp-position distributions');ax.legend(fontsize=8)
    ax=axes[1,2];rows=[r for r in result['runs'] if r['real_count']==50 and r['cohort']=='all_scene_neighbors'];ax.bar(['Global mean','Raw pixels','Tray normalized'],[r['dtw_pos_mm'] for r in rows]);ax.set(ylabel='DTW distance (mm)',title='Held-out scene-neighbor diagnostic\nNOT paired GT error')
    fig.savefig(WORK/'diagnostics.png',dpi=170);fig.savefig(WORK/'diagnostics.pdf');plt.close(fig)
    lines=['# ARX ego → Piper：cube 跨本体 SceneBridge 尝试','',
        f"校正有效 ego {result['corrected_ego']}/120 条；Piper 有效参考 {result['healthy_piper']}/100 条。",'',
        '主输出：`tray_normalized/r50/corrected_native/`。25/50/75 条 Piper 真机分别拟合位置与 SO(3) 姿态，默认模型超参数不变。另保存原始像素场景特征的对照模型。','',
        f'输出是 Piper 右臂基坐标系下的 {REFERENCE_POINT} 位姿；语义：{POSE_SEMANTICS}。位置为米，四元数顺序 xyzw，夹爪为 0=open / 1=closed。保留 ego 时间戳与有效帧 mask，下一帧动作包含在 NPZ 中。','',
        '## 评估含义','',
        '没有跨本体逐条 GT。本报告按初始场景特征，为 ego 选择未参加拟合的最近 Piper 场景，并计算仓库原生时间重采样 200 点的 DTW 和首次闭合点距离。这些仅是非配对对齐诊断，不能解释为校正精度或真实抓取误差。原始 ARX 坐标与 Piper 坐标不可直接计算前后 GT 误差。','',
        '归一化场景特征为 (方块中心−托盘中心)/(托盘包围框宽、高)，假设两个场景物体/托盘尺寸相同、视角方向相近；并未标定跨相机单应或修改图像。近场景子集阈值为上述二维特征欧氏距离 ≤0.25。匹配仅使用图像初始位置，未按轨迹误差选匹配。','',
        '| 方法 | 真机数 | 子集 | ego 数 | 独立留出参考数 | DTW位置距离 mm | DTW姿态距离 ° | 抓取点距离 mm | 抓取点姿态 ° |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in result['runs']:
        vals=[f"{r[k]:.2f}" if r[k] is not None else 'N/A' for k in ['dtw_pos_mm','dtw_rot_deg','grasp_pos_mm','grasp_rot_deg']]
        lines.append(f"| {r['method']} | {r['real_count']} | {r['cohort']} | {r['n']} | {r['unique_heldout_references']} | "+' | '.join(vals)+' |')
    lines+=['','## 数据与复核','',
        '- cube_1106 中按记录的关节运动识别 120 条 ego，182 为 ego、183 为真机；没有按固定奇偶号盲选。该批 ARX 真机未参与 Piper 校正。',
        '- Piper 直接读取实测 observation.ee_pose 和 real_observation_timestamp_s，旋转按 extrinsic xyz 弧度转换。夹爪宽度 <0.08 m 为闭合；0.07–0.09 m 的阈值审计均得到同样三事件顺序。',
        '- 姿态约定按 [Piper 官方 SDK](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/kinematics/piper_fk.py) 核实，并用服务器 Piper URDF 对记录关节独立复核；详情见 piper_protocol_audit.json。',
        '- 分域独立打乱拟合顺序、模型重载、原生导出重载、相位事件节点一致性和仓库 DTW 实现均已检查；见 model_validation.json 和 dtw_implementation_validation.json。',
        f"- ego 事件修复：{result['grasp_event_repairs']} 条。排除记录见 exclusions.json。",'',
        '本次产物为离线校正轨迹与诊断；未进行 Piper 真机执行或可达性验证。','',
        '![diagnostics](diagnostics.png)','']
    (WORK/'report.md').write_text('\n'.join(lines))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['geometry','fit']);args=ap.parse_args()
    if args.stage=='geometry':geometry()
    else:fit()
