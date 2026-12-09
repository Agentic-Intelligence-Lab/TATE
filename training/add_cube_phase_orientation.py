"""Add five-knot SO(3) correction to existing position-corrected datasets."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import hashlib
import json
import os
import shutil
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation, Slerp
from training.build_cube_1021_datasets import phase
from training.build_arx_cotrain_datasets import continuous_quaternions

ROOT=Path('/mnt/data/xule/TATE')


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')


def copy_file(src,dst):
    if str(src).endswith('.mp4'):
        try:os.link(src,dst)
        except OSError:shutil.copy2(src,dst)
    else:shutil.copy2(src,dst)
    return dst


def main():
    modelroot=ROOT/'outputs/cube_rotation_20261025'
    models=json.loads((modelroot/'models.json').read_text())
    matched=json.loads((modelroot/'mode_model.json').read_text())
    reports=[]
    for group in ['expanded','overlap']:
        name=f'cube_{group}_e50r20_tate';source=ROOT/'outputs/lerobot/local'/name
        dest=source.with_name(name+'_all');temp=dest.with_name(dest.name+'.building')
        if dest.exists() or temp.exists():raise FileExistsError(dest)
        if group=='expanded':
            knots=[0,20,40,60,80];quat=np.asarray(matched['dense_bias_quat'])[knots]
            selected=[models[group]['ego_episode_ids'][i] for i in matched['source_mode_pair_indices']]
            rule='ego-only grasp mode nearest basis, matching previous evaluation'
        else:
            knots=models[group]['knots'];quat=np.asarray(models[group]['knot_bias_quat_xyzw'])
            selected=models[group]['ego_episode_ids'];rule='all ego; no separated grasp orientation modes (two-cluster separation 5.97 degrees)'
        correction=dict(method='shared_mode_matched_five_knot_right_SO3',application='R_new=R_old @ B(phase)',
            knots=knots,knot_bias_quat_xyzw=quat.tolist(),basis_episode_ids=models[group]['basis_episode_ids'],
            ego_fit_episode_ids=selected,selection_rule=rule,position='inherited without change',
            interpolation='Slerp',model_sha256=sha(modelroot/('mode_model.json' if group=='expanded' else 'models.json')))
        interpolator=Slerp(knots,Rotation.from_quat(quat))
        originals={str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file() and p.suffix!='.mp4'}
        shutil.copytree(source,temp,copy_function=copy_file)
        manifest=json.loads((source/'cube_1021_manifest.json').read_text());states=[];actions=[];changed=0
        for i,record in enumerate(manifest['sources']):
            path=temp/f'data/chunk-000/file-{i:03d}.parquet';table=pq.read_table(path)
            old_s=np.asarray(table['observation.state'].to_pylist(),dtype=np.float32)
            old_a=np.asarray(table['action'].to_pylist(),dtype=np.float32)
            if record['domain']=='ego':
                assert np.array_equal(old_a[:-1],old_s[1:])
                full=np.vstack([old_s,old_a[-1]])
                native,_=phase(full,np.ones(len(full),bool),np.arange(len(full))/30)
                rot=Rotation.from_quat(full[:,11:15])*interpolator(native*20)
                full[:,11:15]=continuous_quaternions(rot.as_quat())
                s,a=full[:-1],full[1:]
                for key,v in [('observation.state',s),('action',a)]:
                    table=table.set_column(table.schema.get_field_index(key),key,pa.array(v.tolist(),type=pa.list_(pa.float32(),16)))
                pq.write_table(table,path,compression='zstd');changed+=1
                assert np.array_equal(s[:,:11],old_s[:,:11]) and np.array_equal(a[:,:11],old_a[:,:11])
                assert np.array_equal(s[:,15],old_s[:,15]) and np.array_equal(a[:,15],old_a[:,15])
                assert np.allclose(np.linalg.norm(s[:,11:15],axis=1),1,atol=1e-6)
                assert np.array_equal(a[:-1],s[1:])
                # Invert the correction and recover original rotations.
                restored=Rotation.from_quat(full[:,11:15])*interpolator(native*20).inv()
                old=Rotation.from_quat(np.vstack([old_s,old_a[-1]])[:,11:15])
                assert np.max((old.inv()*restored).magnitude())<1e-6
            else:
                s,a=old_s,old_a;assert sha(path)==originals[str(path.relative_to(temp))]
            states.append(s);actions.append(a)
        assert changed==50 and len(states)==70
        stats=json.loads((temp/'meta/stats.json').read_text())
        for key,arrays in [('observation.state',states),('action',actions)]:
            v=np.concatenate(arrays);stats[key]=dict(min=v.min(0).tolist(),max=v.max(0).tolist(),mean=v.mean(0).tolist(),std=v.std(0).tolist(),count=[len(v)])
        write(temp/'meta/stats.json',stats)
        cp=json.loads((temp/'cotrain_provenance.json').read_text());cp.update(orientation_correction=True,orientation_correction_model=correction,position_only_parent=str(source));write(temp/'cotrain_provenance.json',cp)
        manifest['summary']['dataset']=str(dest);manifest['orientation_correction']=correction;manifest['position_only_parent']=str(source);write(temp/'cube_1021_manifest.json',manifest)
        for name_,digest in originals.items():assert sha(source/name_)==digest
        assert len(list((temp/'videos').rglob('*.mp4')))==210
        for p in (temp/'videos').rglob('*.mp4'):
            old=source/p.relative_to(temp)
            assert p.stat().st_size==old.stat().st_size
            assert os.path.samefile(p,old) or sha(p)==sha(old)
        report=dict(dataset=str(dest),episodes=70,ego=50,real=20,frames=sum(map(len,states)),
            status='passed',checks=['source files unchanged','position/gripper unchanged','real parquet byte-identical',
            '70 episodes, 210 unchanged videos','unit quaternions','next-frame actions','inverse rotation recovery','stats recomputed'],model=correction)
        write(temp/'orientation_validation.json',report);temp.rename(dest);reports.append(report)
        print(json.dumps({k:v for k,v in report.items() if k!='model'}),flush=True)
    write(modelroot/'all_datasets_validation.json',reports)


if __name__=='__main__':main()
