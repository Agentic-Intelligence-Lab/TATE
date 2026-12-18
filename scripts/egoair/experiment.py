"""Fit separate unpaired TATE transformations on a reviewed EgoAir task manifest."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from correction.unpaired_scene_bridge import SceneBridge

ARX = dict(cube='1106', bowl='1106', hanging='1116', cola='1103', drawer='1103')
PIPER = dict(cube='piper_cube_1106_tcp145', bowl='piper_tasks_1122/bowl_1118',
             hanging='piper_tasks_1112/hanging', cola='piper_tasks_1112/cola',
             drawer='piper_tasks_1122/drawer')


def sides(task):
    return ('left','right') if task in ('cola','drawer') else ('right',)


def balance(groups, seed):
    x = min(map(len,groups.values()))
    def key(name):
        return hashlib.sha256(f'{seed}/{name}'.encode()).hexdigest()
    return {task:sorted(names,key=key)[:x] for task,names in groups.items()}


def phase(t, pose, state, valid, events):
    idx = np.flatnonzero(valid)
    if len(idx)<2 or len(idx)<.8*len(t) or np.max(np.diff(t[idx]))>.25:
        raise ValueError('insufficient coverage or gap over 250 ms')
    changes = idx[1:][np.diff(state[idx])!=0]
    if list(state[idx[:1]]) != [1] or list(state[changes]) not in ([0,1,0],[0,1,0,1]):
        raise ValueError(f'unexpected grasp events {state[changes].tolist()}')
    anchors = t[[idx[0],*changes[:events],idx[-1]]]
    if len(anchors)!=events+2 or np.any(np.diff(anchors)<=0):
        raise ValueError('missing or coincident phase anchors')
    grid = np.interp(np.linspace(0,events+1,20*(events+1)+1),np.arange(events+2),anchors)
    p = np.stack([np.interp(grid,t[idx],v) for v in pose[idx,:3].T],1)
    r = Slerp(t[idx],Rotation.from_quat(pose[idx,3:]))(grid).as_matrix()
    return p,r,grid


def bowl_window(t,state,valid,x=None):
    # The bowl recordings include setup gestures. Require a unique manipulation
    # bracketed by stable pinched rest poses, with a sustained carry in between.
    idx = np.flatnonzero(valid)
    cuts = np.r_[0, np.flatnonzero(np.diff(state[idx]))+1, len(idx)]
    candidates = []
    for j in range(len(cuts)-5):
        a = idx[cuts[j:j+5]]
        if list(state[a]) != [1,0,1,0,1]:
            continue
        end = idx[cuts[j+5]-1]
        # Yellow bowl starts to the right of the pink bowl in this collection.
        if x is not None and x[a[2]]-x[a[3]] < .05:
            continue
        if np.all(np.diff(t[np.r_[a,end]]) >= [.6,.3,.6,.3,.6]):
            candidates.append((a[0],end))
    if len(candidates)!=1:
        raise ValueError(f'{len(candidates)} plausible bowl manipulation windows')
    start,end = candidates[0]
    return slice(start,end+1)


def source(z,side,events,task=None):
    i = int(side=='right')
    valid = z['valid'][:,i]
    if not valid.any():
        raise ValueError(f'no {side} hand')
    # A single fixed reference for the entire episode removes arbitrary SLAM map origins.
    origin = z['T_world_camera'][np.flatnonzero(np.isfinite(z['T_world_camera'][:,0,0]))[0]]
    h = np.linalg.inv(origin) @ z['T_world_hand'][:,i]
    pose = np.zeros((len(h),7))
    pose[valid,:3] = h[valid,:3,3]
    pose[valid,3:] = Rotation.from_matrix(h[valid,:3,:3]).as_quat()
    t = (z['timestamp_us']-z['timestamp_us'][0])*1e-6
    state = z['grasp'][:,i]
    win = slice(None)
    if task=='bowl' and np.count_nonzero(np.diff(state[valid]))>4:
        win = bowl_window(t,state,valid,pose[:,0])
    result = phase(t[win],pose[win],state[win],valid[win],events)
    # Phase samples can be half a second apart, especially during drawer return.
    # Gate native observations before any task-dependent time resampling.
    steps = np.linalg.norm(np.diff(pose[win,:3][valid[win]],axis=0),axis=1)
    if np.any(steps>.20):
        raise ValueError('position discontinuity in manipulation window')
    return result


def references(root,robot,task,side,events):
    if robot=='PiPER-X':
        file = 'phase_inputs.npz' if task=='cube' else f'phase_inputs_{side}.npz'
        with np.load(root/PIPER[task]/file) as z:
            return z['target_p'],z['target_r'],z['target_ids']
    path = root/f'scenebridge_{ARX[task]}'/task/'real_native'
    off = 8 if side=='right' else 0
    rows = []
    for f in sorted(path.glob('episode_*.npz')):
        with np.load(f) as z:
            a,t = z['values'][:,off:off+8],z['times']
            valid = z.get('valid',np.ones(len(t),bool))
            p,r,_ = phase(t,a[:,:7],a[:,7],valid,events)
            rows.append((p,r,int(f.stem.split('_')[-1])))
    return tuple(np.asarray(x) for x in zip(*rows))


def reference_scene(root,robot,task,side,ids):
    if robot=='PiPER-X':
        file = 'phase_inputs.npz' if task=='cube' else f'phase_inputs_{side}.npz'
        with np.load(root/PIPER[task]/file) as z:
            lookup = dict(zip(z['target_ids'],z['target_scene']))
    else:
        path = root/f'scenebridge_{ARX[task]}'/task/'scene_audit.json'
        lookup = {row['episode']:row['scene'] if 'scene' in row else row['scenes'][side]
                  for row in json.loads(path.read_text()) if row['episode'] in ids}
    return np.asarray([lookup[i] for i in ids])


def fit(p,r,tp,tr,scene=None):
    # Express orientation residuals in the same tangent frame in both domains.
    def means(rot):
        return np.stack([Rotation.from_matrix(x).mean().as_matrix() for x in rot.swapaxes(0,1)])
    offset = means(tr) @ means(r).transpose(0,2,1)
    # Standardize each view independently, using no robot holdout data.
    s,t = np.zeros((len(p),2)),np.zeros((len(tp),2))
    scaling = {}
    if scene is not None:
        s,t = scene
        for key,a in [('source',s),('reference',t)]:
            if np.any(a.std(0)<1e-5):
                raise ValueError('degenerate scene features')
            scaling[key] = dict(center=a.mean(0).tolist(),scale=a.std(0).tolist())
        s = (s-s.mean(0))/s.std(0)
        t = (t-t.mean(0))/t.std(0)
    model = SceneBridge().fit(p,offset@r,s,tp,tr,t)
    return model.predict(p,offset@r,s),dict(core=model.artifact(),pre_rotation=offset.tolist(),scene_scaling=scaling)


def native(path,dest,side,grid,p,r):
    """Sample the transformed curve back on the original observation clock."""
    with np.load(path) as z:
        i = int(side=='right')
        ts = z['timestamp_us']
        t = (ts-ts[0])*1e-6
        valid = z['valid'][:,i] & (t>=grid[0]) & (t<=grid[-1])
        out = np.full((len(t),4,4),np.nan)
        out[valid] = np.eye(4)
        out[valid,:3,3] = np.stack([np.interp(t[valid],grid,v) for v in p.T],1)
        out[valid,:3,:3] = Slerp(grid,Rotation.from_matrix(r))(t[valid]).as_matrix()
        np.savez_compressed(dest/path.name,timestamp_us=ts,frame_index=z['frame_index'],
                            valid=valid,T_base_eef=out,grasp=z['grasp'][:,i])


def report(dest,p,r,tp,tr):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def meanrot(a):
        return np.stack([Rotation.from_matrix(x).mean().as_matrix() for x in a.swapaxes(0,1)])
    delta = meanrot(r).transpose(0,2,1) @ meanrot(tr)
    metrics = dict(mean_path_distance_mm=float(1000*np.linalg.norm(p.mean(0)-tp.mean(0),axis=1).mean()),
                   mean_rotation_distance_deg=float(np.rad2deg(Rotation.from_matrix(delta).magnitude()).mean()))
    (dest/'metrics.json').write_text(json.dumps(metrics,indent=2))
    fig,axes = plt.subplots(3,1,sharex=True,figsize=(8,6))
    for j,ax in enumerate(axes):
        for data,color,label in [(tp,'#bd632f','Robot holdout'),(p,'#126784','TATE-transformed')]:
            a = data[:,:,j]
            x = np.arange(a.shape[1])/20
            ax.fill_between(x,a.mean(0)-a.std(0),a.mean(0)+a.std(0),color=color,alpha=.16)
            ax.plot(x,a.mean(0),color=color,label=label)
        ax.set_ylabel('xyz'[j]+' (m)')
    axes[0].legend()
    axes[2].set_xlabel('Task phase')
    fig.tight_layout()
    fig.savefig(dest/'position.png')
    plt.close(fig)


def run(args):
    groups = json.loads(args.manifest.read_text())
    landmarks = json.loads(args.landmarks.read_text()) if args.landmarks else None
    ids = [name for names in groups.values() for name in names]
    if not groups or set(groups)-set(ARX) or (not args.pilot and len(groups)!=4):
        raise ValueError('need four known tasks for full evaluation')
    if len(set(ids))!=len(ids) or any(Path(n).name!=n or not n.startswith('episode_') for n in ids):
        raise ValueError('invalid or duplicate episode')
    args.out.mkdir(parents=True,exist_ok=False)
    eligible,excluded,cache = {},{},{}
    for task,names in groups.items():
        eligible[task] = []
        for name in names:
            with np.load(args.cache/(name+'.npz')) as z:
                try:
                    for side in sides(task):
                        for n in ({3,4} if len(sides(task))==2 else {3}):
                            cache[name,side,n] = source(z,side,n,task)
                    eligible[task].append(name)
                except ValueError as e:
                    excluded[name] = str(e)
    chosen = balance(eligible,args.seed)
    audit = dict(seed=args.seed,pilot=args.pilot,eligible=eligible,excluded=excluded,selected=chosen)
    (args.out/'selection.json').write_text(json.dumps(audit,indent=2))
    (args.out/'selected.json').write_text(json.dumps(chosen,indent=2))
    if min(map(len,chosen.values()))<6:
        raise ValueError('need at least six eligible episodes per task for TATE')
    for task,names in chosen.items():
        for robot in ('ARX','PiPER-X'):
            for side in sides(task):
                n = 4 if robot=='ARX' and len(sides(task))==2 else 3
                p,r,grid = [np.stack(x) for x in zip(*(cache[name,side,n] for name in names))]
                tp,tr,ids = references(args.references,robot,task,side,n)
                order = np.random.default_rng(args.seed).permutation(len(ids))
                train,test = order[:20],order[20:]
                if not len(test) or len(np.unique(ids))!=len(ids):
                    raise ValueError('need distinct references and holdout')
                scene = None
                if landmarks is not None:
                    scene = (np.array([landmarks[name][side] for name in names]),
                             reference_scene(args.references,robot,task,side,ids[train]))
                (pp,rr),artifact = fit(p,r,tp[train],tr[train],scene)
                dest = args.out/task/robot/side
                dest.mkdir(parents=True)
                artifact.update(train_ids=ids[train].tolist(),holdout_ids=ids[test].tolist(),
                                scene='relative_landmarks' if scene else 'intercept_only',frame='flange' if robot=='ARX' else 'grasp_center_tcp')
                (dest/'model.json').write_text(json.dumps(artifact))
                np.savez_compressed(dest/'trajectories.npz',episodes=names,grid_s=grid,p=pp,r=rr)
                (dest/'native').mkdir()
                for name,g,pos,rot in zip(names,grid,pp,rr):
                    native(args.cache/(name+'.npz'),dest/'native',side,g,pos,rot)
                report(dest,pp,rr,tp[test],tr[test])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ('manifest','cache','references','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--landmarks',type=Path)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--seed',type=int,default=1218)
    run(parser.parse_args())
