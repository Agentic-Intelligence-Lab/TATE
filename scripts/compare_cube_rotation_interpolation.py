"""Four-way controlled SO(3) interpolation comparison on 801 phase samples.

Common source RotationSpline through saved 81 rotations, using native seconds.
Correction is Slerp/RotationSpline with 5/81 knots on the same native time axis.
This changes between-node source interpolation for ALL arms of the comparison.
"""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R, RotationSpline, Slerp

ROOT=Path('/mnt/data/xule/TATE/outputs')
sys.path.insert(0,str(ROOT/'expanded_cube_20261023'))
from pilot import trajectory


def times81(path):
    d=json.loads(path.read_text());ts=[];states=[];valid=[]
    for i,f in enumerate(d['frames']):
        h=f.get('hand_r');ts.append(f.get('timestamp_s',i/d['fps']))
        if h is not None and h.get('valid',True):valid.append(i);states.append((i,h['grasp_state']))
    events=[states[j][0] for j in range(1,len(states)) if states[j][1]!=states[j-1][1]]
    assert len(events)==3
    knots=np.asarray(ts)[[valid[0],*events,valid[-1]]]
    return np.interp(np.linspace(0,4,81),np.arange(5),knots)


def main():
    root=ROOT/'cube_rotation_20261025';out=root/'interpolation_comparison';out.mkdir(exist_ok=False)
    model=json.loads((root/'mode_model.json').read_text());bias=R.from_quat(model['dense_bias_quat'])
    source=np.load(root/'predictions.npz')['expanded_raw'];files=json.loads((root/'models.json').read_text())['expanded']['source_files']
    grid=np.linspace(0,80,801);names=['5_slerp','81_slerp','5_continuous','81_continuous']
    preds={n:[] for n in names};motion={n:[] for n in names};raw=[]
    for i,r in enumerate(source):
        t=times81(Path(files[i]['path']));query=np.interp(grid,np.arange(81),t)
        src=RotationSpline(t,R.from_matrix(r));raw.append(src(query).as_matrix())
        for name in names:
            ix=np.array([0,20,40,60,80]) if name.startswith('5_') else np.arange(81)
            interpolator=RotationSpline if name.endswith('continuous') else Slerp
            corr=interpolator(t[ix],bias[ix]);evaluate=lambda tt:src(tt)*corr(tt)
            got=evaluate(query);preds[name].append(got.as_matrix())
            # Audit actual corrected orientation, in physical seconds, at ALL
            # source knots (includes correction knots). Numerical jumps should
            # decrease with epsilon for the continuous model.
            jumps={}
            for eps in [1e-4,1e-5]:
                k=t[1:-1];left=(evaluate(k)*evaluate(k-eps).inv()).as_rotvec()/eps
                right=(evaluate(k+eps)*evaluate(k).inv()).as_rotvec()/eps
                jumps[str(eps)]=float(np.max(np.linalg.norm(right-left,axis=1)))
            speed=(got[1:]*got[:-1].inv()).magnitude()/np.diff(query)
            motion[name].append(dict(jump_max_rad_s=jumps,speed_p95_rad_s=float(np.quantile(speed,.95))))
            assert np.allclose(np.linalg.det(got.as_matrix()),1,atol=1e-8)
    np.savez_compressed(out/'predictions.npz',raw=np.array(raw),**{n:np.array(v) for n,v in preds.items()})
    protocol=dict(grid_points=801,source='common RotationSpline through original 81 poses in native seconds',
                  correction='5 or 81 knots, Slerp or RotationSpline in native seconds',
                  fit='frozen previous mode-matched model; no refitting',status='development comparison',
                  model_sha256=hashlib.sha256((root/'mode_model.json').read_bytes()).hexdigest())
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    (out/'prediction_sha256.txt').write_text(hashlib.sha256((out/'predictions.npz').read_bytes()).hexdigest())
    # Paired GT is used only for evaluation.
    gt=[];valid=[]
    for i in range(50):
        _,r,m,_=trajectory(ROOT/'expanded_cube_20261023/real_fk'/f'episode_{2*i+1:06d}.json',True)
        _,_,em,_=trajectory(Path(files[i]['path']),False)
        lo=np.floor(grid).astype(int);hi=np.ceil(grid).astype(int)
        valid.append((m&em)[lo]&(m&em)[hi]);gt.append(Slerp(np.arange(81),R.from_matrix(r))(grid).as_matrix())
    gt=np.array(gt);valid=np.array(valid)
    diag=json.loads((root/'orientation_cluster_diagnostic.json').read_text());labels=np.array([r['gt_cluster'] for r in diag['rows']])
    results={}
    for name,values in dict(raw=raw,**preds).items():
        e=np.degrees((R.from_matrix(gt.reshape(-1,3,3)).inv()*R.from_matrix(np.array(values).reshape(-1,3,3))).magnitude()).reshape(50,801)
        per=np.array([row[m].mean() for row,m in zip(e,valid)])
        results[name]={}
        for label,ix in [('aligned',np.flatnonzero(labels==0)),('rotated45',np.flatnonzero(labels==1)),('all',np.arange(50))]:
            results[name][label]=dict(n=len(ix),path_deg=float(per[ix].mean()),
                grasp_deg=float(e[ix,400][valid[ix,400]].mean()),release_deg=float(e[ix,600][valid[ix,600]].mean()))
        results[name]['per_episode_path_deg']=per.tolist()
    report=dict(protocol=protocol,results=results,motion=motion)
    (out/'results.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({n:{k:v for k,v in r.items() if k!='per_episode_path_deg'} for n,r in results.items()}))
    print('MOTION',json.dumps({n:dict(max_jump_1e4=max(r['jump_max_rad_s']['0.0001'] for r in rows),max_jump_1e5=max(r['jump_max_rad_s']['1e-05'] for r in rows),mean_episode_speed_p95=float(np.mean([r['speed_p95_rad_s'] for r in rows]))) for n,rows in motion.items()}))


if __name__=='__main__':main()
