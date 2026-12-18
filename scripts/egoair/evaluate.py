"""Check native files and compare unpaired phase-pose distributions."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from evaluation.distribution import balanced_reference, mmd2_from_grams
from evaluation.pose_distribution import phase_pose_features, pose_kernel_triplets
from scripts.egoair.experiment import fit, references, sides, source


def read(path):
    return json.loads(path.read_text())


def verify_native(cache,path,side,grid):
    with np.load(cache/path.name) as z, np.load(path) as native:
        k = int(side=='right')
        ts = z['timestamp_us']
        t = (ts-ts[0])*1e-6
        valid = z['valid'][:,k] & (t>=grid[0]) & (t<=grid[-1])
        np.testing.assert_array_equal(native['timestamp_us'],ts)
        np.testing.assert_array_equal(native['valid'],valid)
        np.testing.assert_array_equal(native['grasp'],z['grasp'][:,k])
        h = native['T_base_eef']
        if not np.isnan(h[~valid]).all() or not np.isfinite(h[valid]).all():
            raise ValueError(f'Invalid pose mask {path}')
        rot = h[valid,:3,:3]
        np.testing.assert_allclose(np.linalg.det(rot),1,atol=1e-6)
        np.testing.assert_allclose(rot.transpose(0,2,1)@rot,np.tile(np.eye(3),(len(rot),1,1)),atol=1e-6)


def join(features):
    return np.concatenate(features,axis=1)/np.sqrt(len(features))


def plot(out,robot,curves,before=False):
    fig,axes = plt.subplots(len(curves),3,figsize=(12,2*len(curves)+1),squeeze=False)
    for row,(task,side,p,tp) in enumerate(curves):
        for j,ax in enumerate(axes[row]):
            x = np.arange(p.shape[1])/20
            lines = [(p,'#7148a5','Without TATE')] if before else [
                (tp,'#c96a26','Robot holdout'),(p,'#006883','TATE-transformed')]
            for data,c,label in lines:
                a = data[:,:,j]*1000
                if data is p:
                    ax.plot(x,a.T,color=c,lw=.65,alpha=.28)
                ax.fill_between(x,a.mean(0)-a.std(0),a.mean(0)+a.std(0),color=c,alpha=.12)
                ax.plot(x,a.mean(0),color=c,lw=1.9,label=label)
            ax.set_xticks(np.arange(int(x[-1])+1))
            ax.grid(axis='x',color='#d1dce1',lw=.7)
            ax.spines[['top','right']].set_visible(False)
            if j==0:
                ax.set_ylabel(task.title()+' • '+side,labelpad=10)
            if row==0:
                ax.set_title('XYZ'[j]+' (mm)',loc='left',fontweight='bold')
            if row==len(curves)-1:
                ax.set_xlabel('Task phase')
    title = (f'EgoAir   /   Initial camera frame   /   {robot} phases' if before else
             f'EgoAir   /   {robot}   /   '+('Flange' if robot=='ARX' else 'Grasp-center TCP'))
    fig.suptitle(title,
                 x=.06,y=.993,ha='left',fontsize=16,fontweight='bold')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,0,1,.975))
    fig.savefig(out/(robot+('_raw.png' if before else '.png')),dpi=145)
    plt.close(fig)


def plot_overlay(out, robot, inputs, curves):
    """Compare phase means in their original frames, with one scale per panel."""
    if len(inputs) != len(curves):
        raise ValueError("Missing source or robot curves")
    fig, axes = plt.subplots(len(curves), 3, figsize=(13, 14.5), squeeze=False)
    fig.subplots_adjust(left=.118, right=.976, top=.865, bottom=.055, hspace=.34, wspace=.23)
    ink = '#193548'
    for row, ((task, side, raw, _), (name, arm, pred, real)) in enumerate(zip(inputs, curves)):
        if (task, side) != (name, arm) or raw.shape != pred.shape or real.shape[1:] != raw.shape[1:]:
            raise ValueError("Inconsistent task or phase grid")
        x = np.arange(raw.shape[1]) / 20
        series = [(raw, '#7946a6', '-', 'EgoAir without TATE'),
                  (pred, '#00778a', '-', 'TATE-transformed'),
                  (real, '#d45b0d', (0, (3, 2)), 'Robot holdout')]
        for j, ax in enumerate(axes[row]):
            ax.set_axisbelow(True)
            ax.grid(color='#e0e7ec', linewidth=.65)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=9, pad=4, colors='#496273')
            ax.set_xticks(np.arange(int(x[-1])+1))
            ax.set_xlim(0, x[-1])
            ax.locator_params(axis='y', nbins=5)
            for data, color, style, label in series:
                v = data[:, :, j]*1000
                mean, sd = v.mean(axis=0), v.std(axis=0)
                ax.fill_between(x, mean-sd, mean+sd, color=color, alpha=.12, lw=0, zorder=1)
                ax.plot(x, mean, color=color, ls=style, lw=2.25 if data is pred else 1.9,
                        label=label, zorder=3)
            if j == 0:
                ax.text(-.235, .5, task.title()+'\n'+side.title(), transform=ax.transAxes,
                        ha='right', va='center', fontsize=10.5, color=ink, weight='bold')
            if row == 0:
                ax.set_title('XYZ'[j]+'  (mm)', loc='left', pad=9, color=ink, weight='bold')
            if row == len(curves)-1:
                ax.set_xlabel('Task phase', color=ink, labelpad=7)
    point = 'flange' if robot=='ARX' else 'grasp-center TCP'
    fig.text(.028,.966, f'EgoAir  /  {robot}     ·     Gripper position by task phase',
             color=ink, weight='bold', fontsize=19)
    fig.text(.028,.94, f'Without TATE: fixed initial camera frame.    Transformed and robot: base frame ({point}).    Bands: ±1 SD.',
             color='#496273', fontsize=11)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc='upper left', bbox_to_anchor=(.018,.936),
               frameon=False, ncol=3, handlelength=3.6, fontsize=11)
    for ext in ('png','pdf'):
        fig.savefig(out/f'{robot}_overlay.{ext}', dpi=165, bbox_inches='tight', pad_inches=.23)
    plt.close(fig)


def run(root,cache,ref):
    manifest = read(root/'selected.json')
    out = root/'summary'
    out.mkdir(exist_ok=True)
    rows,arms = [],[]
    checked = 0
    for robot in ['ARX','PiPER-X']:
        curves,inputs = [],[]
        for task,names in manifest.items():
            targets,transformed,control,original = [],[],[],[]
            holdout = None
            for side in sides(task):
                dest = root/task/robot/side
                model = read(dest/'model.json')
                train,test = model['train_ids'],model['holdout_ids']
                if len(set(train))!=20 or set(train)&set(test) or (holdout is not None and holdout!=test):
                    raise ValueError('Inconsistent robot split')
                holdout = test
                events = 4 if robot=='ARX' and len(sides(task))==2 else 3
                tp,tr,ids = references(ref,robot,task,side,events)
                ix = {int(uid):j for j,uid in enumerate(ids)}
                a,b = [[ix[uid] for uid in group] for group in (train,test)]
                with np.load(dest/'trajectories.npz') as z:
                    if z['episodes'].tolist()!=names:
                        raise ValueError('Episode order mismatch')
                    p,r,grids = z['p'],z['r'],z['grid_s']
                raw = []
                for name,grid in zip(names,grids):
                    verify_native(cache,dest/'native'/(name+'.npz'),side,grid)
                    with np.load(cache/(name+'.npz')) as z:
                        raw.append(source(z,side,events,task))
                    checked+=1
                sp,sr,sg = map(np.stack,zip(*raw))
                np.testing.assert_allclose(sg,grids)
                # Score the actual input, before the phasewise orientation pre-rotation.
                original.append(phase_pose_features(sp,sr))
                inputs.append((task,side,sp,None))
                (cp,cr),_ = fit(sp,sr,tp[a],tr[a])
                control.append(phase_pose_features(cp,cr))
                targets.append(phase_pose_features(tp[b],tr[b]))
                transformed.append(phase_pose_features(p,r))
                curves.append((task,side,p,tp[b]))
                arms.append(dict(robot=robot,task=task,side=side,**read(dest/'metrics.json')))
            y = join(targets)
            scores = {}
            for key,features in [('without_TATE',original),('TATE',transformed),('no_scene',control)]:
                x = join(features)
                grams = pose_kernel_triplets(x,y)['pose']
                balanced = balanced_reference(grams)
                scores[key] = 1000*mmd2_from_grams(*grams)
                scores[key+'_balanced'] = 1000*balanced['candidate']['mean']
                scores['real_real_balanced'] = 1000*balanced['real_real']['mean']
            row = dict(robot=robot,task=task,ego=len(names),holdout=len(y),**scores)
            rows.append(row)
            print(robot,task,len(names),len(y),round(scores['TATE'],2),flush=True)
        plot_overlay(out,robot,inputs,curves)
        plot(out,robot,inputs,before=True)
        plot(out,robot,curves)
    for file,data in [('scores',rows),('arms',arms)]:
        with (out/(file+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (out/'verified.json').write_text(json.dumps(dict(native_files=checked,rows=rows),indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ['root','cache','references']:
        p.add_argument(key,type=Path)
    args = p.parse_args()
    run(args.root,args.cache,args.references)
