"""Fit unpaired SO(3) corrections, seal predictions, then evaluate adjacent GT.

Primary method is five event-knot right-multiplicative correction with Slerp.
No paired reference is used for means, hyperparameters or method selection.
"""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT=Path('/mnt/data/xule/TATE')
sys.path.insert(0,str(ROOT/'outputs/expanded_cube_20261023'))
from pilot import trajectory


def main():
    base=ROOT/'outputs/expanded_cube_20261023'
    out=ROOT/'outputs/cube_rotation_20261025';out.mkdir(exist_ok=False)
    ids=[i for i in range(25) if i not in [4,9,14,19,24]]
    basis=np.array([trajectory(base/'basis_fk'/f'episode_{i:06d}.json',True)[1] for i in ids])
    real_mean=Rotation.from_matrix(np.array([Rotation.from_matrix(basis[:,s]).mean().as_matrix() for s in range(81)]))
    models={};predictions={};masks={};fingerprints={}
    for group in ['overlap','expanded']:
        directory=ROOT/'outputs/cube_cotrain_1021/preprocess' if group=='overlap' else base/'preprocess'
        episode_ids=list(range(50)) if group=='overlap' else list(range(0,100,2))
        rotations=[];valid=[];files=[]
        for i in episode_ids:
            paths=list(directory.glob(f'*/artifacts/eef/*/episode_{i:06d}/eef_raw.json'))
            assert len(paths)==1
            _,r,m,_=trajectory(paths[0],False);rotations.append(r);valid.append(m)
            files.append(dict(path=str(paths[0]),sha256=hashlib.sha256(paths[0].read_bytes()).hexdigest()))
        source=np.array(rotations);masks[group]=np.array(valid)
        ego_mean=Rotation.from_matrix(np.array([Rotation.from_matrix(source[:,s]).mean().as_matrix() for s in range(81)]))
        dense=ego_mean.inv()*real_mean
        knots=np.array([0,20,40,60,80]);phase=Slerp(knots,dense[knots])(np.arange(81))
        global_bias=dense.mean()
        predictions[group+'_raw']=source
        for name,bias in [('global',global_bias),('event_slerp',phase),('dense',dense)]:
            predictions[group+'_'+name]=np.array([(Rotation.from_matrix(r)*bias).as_matrix() for r in source])
        # Test quaternion serialization and legal SO(3), independent of GT.
        restored=Slerp(knots,Rotation.from_quat(dense[knots].as_quat()))(np.arange(81))
        assert np.allclose(restored.as_matrix(),phase.as_matrix(),atol=1e-12)
        assert np.allclose(np.linalg.det(predictions[group+'_event_slerp']),1,atol=1e-8)
        models[group]=dict(primary='event_slerp',application='R_corrected(s)=R_ego(s) @ B(s)',
            basis_episode_ids=ids,ego_episode_ids=episode_ids,knots=knots.tolist(),
            knot_bias_quat_xyzw=dense[knots].as_quat().tolist(),global_bias_quat_xyzw=global_bias.as_quat().tolist(),
            knot_angle_deg=np.degrees(dense[knots].magnitude()).tolist(),source_files=files)
    np.savez_compressed(out/'predictions.npz',**predictions)
    (out/'models.json').write_text(json.dumps(models,indent=2))
    protocol=json.loads((base/'ray_pilot_v1/protocol.json').read_text())
    (out/'protocol.json').write_text(json.dumps(dict(primary='event_slerp',paired_eval='expanded only',
        position='unchanged',split=protocol,selection='fixed before GT; no tuning on dev or heldout'),indent=2))
    (out/'seal.json').write_text(json.dumps({n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ['models.json','predictions.npz','protocol.json']},indent=2))
    # Evaluator boundary: read expanded paired references only after sealing.
    gt=[];gm=[]
    for i in range(1,100,2):
        _,r,m,_=trajectory(base/'real_fk'/f'episode_{i:06d}.json',True);gt.append(r);gm.append(m)
    gt=np.array(gt);valid=masks['expanded']&np.array(gm)
    results={};raw_errors=None
    for name in ['raw','global','event_slerp','dense']:
        r=predictions['expanded_'+name]
        error=np.degrees((Rotation.from_matrix(gt.reshape(-1,3,3)).inv()*Rotation.from_matrix(r.reshape(-1,3,3))).magnitude()).reshape(50,81)
        means=np.array([e[m].mean() for e,m in zip(error,valid)])
        if name=='raw':raw_errors=means
        result={}
        for split,ix in [('all50',list(range(50))),('development30',protocol['development_pair_ids']),('heldout20',protocol['untouched_pair_ids'])]:
            ix=np.array(ix);delta=raw_errors[ix]-means[ix];rng=np.random.default_rng(20261025)
            boot=np.mean(delta[rng.integers(0,len(ix),(3000,len(ix)))],axis=1)
            result[split]=dict(path_deg=float(means[ix].mean()),grasp_deg=float(np.mean(error[ix,40][valid[ix,40]])),
                release_deg=float(np.mean(error[ix,60][valid[ix,60]])),improved_episodes=int(np.sum(delta>0)),
                improvement_ci95_deg=np.quantile(boot,[.025,.975]).tolist())
        result['per_episode_path_deg']=means.tolist();results[name]=result
    (out/'results.json').write_text(json.dumps(results,indent=2))
    print('RESULT_BEGIN'+json.dumps({k:{s:v[s] for s in ['all50','development30','heldout20']} for k,v in results.items()})+'RESULT_END')


if __name__=='__main__':main()
