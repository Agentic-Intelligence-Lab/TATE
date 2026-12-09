"""First sealed ray-height ablation; evaluation on development pairs only."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def trajectory(path, real):
    data = json.loads(path.read_text())
    p, r, times, states, valid = [], [], [], [], []
    for i, frame in enumerate(data['frames']):
        hand = frame.get('arms', {}).get('right') if real else frame.get('hand_r')
        good = hand is not None and hand.get('valid', True)
        pose = np.asarray(hand['T_tcp_in_output_frame' if real else 'tcp_pose_eef_frame']) if good else np.eye(4)
        p.append(pose[:3, 3]); r.append(pose[:3, :3]); valid.append(good)
        times.append(frame.get('timestamp_s', i/data['fps']))
        states.append((hand['gripper']['binary'] if real else hand['grasp_state']) if good else -1)
    valid = np.flatnonzero(valid); events = []; previous = None
    for i in valid:
        if previous is not None and states[i] != states[previous]:
            if times[i]-times[previous] > .25:
                raise ValueError('ambiguous event')
            events.append(i)
        previous = i
    if [states[i] for i in events] != [0, 1, 0]:
        raise ValueError('unexpected events: '+str([states[i] for i in events]))
    times = np.asarray(times); knots = times[[valid[0], *events, valid[-1]]]
    if np.any(np.diff(knots)<=0): raise ValueError('invalid phase timing')
    target = np.interp(np.linspace(0,4,81), np.arange(5), knots)
    p = np.asarray(p); r = np.asarray(r)
    pp = np.column_stack([np.interp(target,times[valid],p[valid,j]) for j in range(3)])
    rr = Slerp(times[valid], Rotation.from_matrix(r[valid]))(target).as_matrix()
    idx=np.clip(np.searchsorted(times[valid],target,side='right'),1,len(valid)-1)
    mask=~((times[valid][idx]-times[valid][idx-1]>.25)&(target>times[valid][idx-1]+1e-9)&(target<times[valid][idx]-1e-9))
    return pp, rr, mask, data


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();root=args.root
    spec=importlib.util.spec_from_file_location('ray_prior',root/'ray_task_prior.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    out=root/'ray_pilot_v1';out.mkdir(exist_ok=False)
    basis=[];excluded=[]
    for f in sorted((root/'basis_fk').glob('episode_*.json')):
        try: basis.append(trajectory(f,True)[0])
        except ValueError as e: excluded.append(dict(path=str(f),reason=str(e)))
    model=module.RayTaskPrior().fit(np.asarray(basis))
    rng=np.random.default_rng(20261023);development=sorted(rng.permutation(50)[:30].tolist())
    protocol=dict(development_pair_ids=development,untouched_pair_ids=sorted(set(range(50))-set(development)),
                  method='ray height prior only; orientation unchanged',basis_count=len(basis))
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    predicted={};sources={};audit=[]
    for i in range(50):
        matches=list((root/'preprocess').glob(f'*/artifacts/eef/*/episode_{2*i:06d}/eef_raw.json'))
        if len(matches)!=1: raise ValueError(f'ego {2*i}: expected one EEF, got {len(matches)}')
        f=matches[0]
        try:
            p,r,mask,data=trajectory(f,False)
            q,details=model.predict(p,data['arm_transforms']['T_cam_in_output_frame']['right'])
            predicted[str(i)+'_raw']=p;predicted[str(i)+'_corrected']=q
            sources[i]=(p,q,r,mask);audit.append(dict(pair=i,source=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),**details))
        except ValueError as e: excluded.append(dict(path=str(f),reason=str(e)))
    np.savez_compressed(out/'predictions.npz',**predicted)
    (out/'model.json').write_text(json.dumps(model.artifact(),indent=2))
    (out/'sealed.json').write_text(json.dumps(dict(audit=audit,exclusions=excluded,
        hashes={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in ['predictions.npz','model.json','protocol.json']}),indent=2))
    # Open development references only after saving frozen predictions.
    rows=[]
    for i in development:
        if i not in sources: continue
        try: gt,gr,gm,_=trajectory(root/'real_fk'/f'episode_{2*i+1:06d}.json',True)
        except ValueError as e:
            excluded.append(dict(pair=i,role='development_reference',reason=str(e)));continue
        p,q,r,mask=sources[i];mask=mask&gm
        for name,v in [('raw',p),('ray_height',q)]:
            error=np.linalg.norm(v-gt,axis=1)
            rows.append(dict(pair=i,method=name,path_cm=float(error[mask].mean()*100),
                grasp_cm=float(error[40]*100) if mask[40] else None,
                release_cm=float(error[60]*100) if mask[60] else None))
    means={name:{key:float(np.mean([x[key] for x in rows if x['method']==name and x[key] is not None])) for key in ['path_cm','grasp_cm','release_cm']} for name in ['raw','ray_height']}
    result=dict(protocol=protocol,means=means,rows=rows,exclusions=excluded)
    (out/'development_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(means))


if __name__=='__main__': main()
