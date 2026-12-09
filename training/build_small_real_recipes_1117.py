"""Extend latest matched ARX datasets with e85r15/e90r10/e95r5."""
from __future__ import annotations

import copy
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

import numpy as np
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.build_cotrain_1111 import build_recipe,read,write,sha

OUT=ROOT/'outputs/lerobot/local'
WORK=ROOT/'outputs/cotrain_small_real_1117'
TASKS=[('cube','1111'),('bowl','1111'),('hanging','1116'),('drawer','1111'),('cola','1111')]
RECIPES=[(85,15),(90,10),(95,5)]


def plan(task,batch):
    previous=ROOT/f'outputs/cotrain_{batch}'/f'{task}_selection.json'
    p=copy.deepcopy(read(previous))
    assert p['output_label']==task+'_'+batch
    p['base_selection_path']=str(previous);p['base_selection_sha256']=sha(previous)
    p['real_subset_sampling_seed']=1117
    p['real_subset_permutation']=np.random.default_rng(1117).permutation(p['r20']).tolist()
    for nr in [15,10,5]:p[f'r{nr}']=p['real_subset_permutation'][:nr]
    p['e85']=p['e100'][:85];p['e90']=p['e100'][:90];p['e95']=p['e100'][:95]
    assert set(p['r5'])<set(p['r10'])<set(p['r15'])<set(p['r20'])<set(p['r50'])
    assert p['e80']==p['e85'][:80] and p['e85']==p['e90'][:85] and p['e90']==p['e95'][:90]
    assert p['e95']==p['e100'][:95] and p['e50']==p['e100'][:50]
    p['parents']={k:str(OUT/(p['output_label']+'_'+suffix)) for k,suffix in [('real100','e0r100'),('ego100','e100r0')]}
    p['parent_manifest_sha256']={k:sha(Path(v)/'dataset_manifest.json') for k,v in p['parents'].items()}
    for model in p['calibration_models']:
        assert sha(model['path'])==model['sha256']
        assert read(model['path'])['provenance']['real_episode_ids']==p['r50']
    for domain,key,selected in [('real','real100',p['r100']),('ego','ego100',p['e100'])]:
        m=read(Path(p['parents'][key])/'dataset_manifest.json')
        assert m['status']=='validated'
        assert [r['episode'] for r in m['sources']]==selected
        assert all(r['domain']==domain for r in m['sources'])
    for ne,nr in RECIPES:
        name=p['output_label']+f'_e{ne}r{nr}'
        if (OUT/name).exists():
            old=read(OUT/name/'dataset_manifest.json')
            assert old['status']=='validated' and old['selection']==p
        assert not (OUT/(name+'.building')).exists()
    return p


def cache_sources(p):
    result={}
    for domain,key,required in [('real','real100',p['r15']),('ego','ego100',p['e95'])]:
        parent=Path(p['parents'][key]);m=read(parent/'dataset_manifest.json')
        assert sha(parent/'dataset_manifest.json')==p['parent_manifest_sha256'][key]
        for rec in m['sources']:
            ep=rec['episode']
            if ep not in required:continue
            parquet=parent/f'data/chunk-000/file-{rec["output_episode"]:03d}.parquet'
            t=pq.read_table(parquet);s=np.asarray(t['observation.state'].to_pylist(),np.float32)
            a=np.asarray(t['action'].to_pylist(),np.float32)
            assert s.shape==a.shape and len(s)==rec['source_frames']-1
            assert np.array_equal(a[:-1],s[1:]) and np.isfinite(s).all() and np.isfinite(a).all()
            assert set(t['policy.source_episode_index'].to_pylist())=={ep}
            assert sha(rec['source_parquet'])==rec['source_sha256']
            if domain=='ego':assert sha(rec['eef_path'])==rec['eef_sha256']
            values=np.vstack([s,a[-1]])
            for off in [3,11]:
                q=values[:,off:off+4]
                assert np.max(abs(np.linalg.norm(q,axis=1)-1))<1e-6
                assert np.min(np.sum(q[:-1]*q[1:],axis=1))>=-1e-7
            result['real' if domain=='real' else 'corrected',ep]=(values,dict(rec,parent_dataset=str(parent),parent_parquet_sha256=sha(parquet)))
    assert len(result)==110
    return result


def main():
    WORK.mkdir(parents=True,exist_ok=True);signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(WORK/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    summaries=[];loaders=[];relationships=[]
    try:
        plans=[plan(task,batch) for task,batch in TASKS]
        write(WORK/'preflight.json',dict(status='passed',plans=plans))
        for p,(_,batch) in zip(plans,TASKS):
            task=p['task'];work=WORK/task;work.mkdir(exist_ok=True)
            write(work/f'{task}_selection.json',p)
            write(WORK/'status.json',dict(state='running',stage='source_cache',task=task,completed=len(summaries),pid=os.getpid(),updated_at=time.time()))
            cache=cache_sources(p);sub=[]
            for ne,nr in RECIPES:
                write(WORK/'status.json',dict(state='running',stage='build_validate',task=task,recipe=[ne,nr],completed=len(summaries),pid=os.getpid(),updated_at=time.time()))
                sub.append(build_recipe(p,cache,OUT,work,ne,nr,False));summaries.append(sub[-1])
                write(work/'datasets_summary.json',sub);write(WORK/'datasets_summary.json',summaries)
            del cache
        for p,(_,batch) in zip(plans,TASKS):
            work=WORK/p['task']
            write(WORK/'status.json',dict(state='running',stage='loader_validation',task=p['task'],datasets=len(summaries),pid=os.getpid(),updated_at=time.time()))
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',OMP_NUM_THREADS='1')
            with (work/'loader.log').open('a') as log:
                subprocess.run([str(ROOT/'thirdparty/openpi/.venv/bin/python'),'-u','scripts/validate_cotrain_1116.py',
                                '--work-dir',str(work),'--batch-label',batch],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            report=read(work/'loader_validation.json');assert report['status']=='passed' and len(report['datasets'])==3
            loaders.extend(report['datasets']);relationships.extend(report['relationships'])
            print('LOADER PASSED',p['output_label'],flush=True)
        assert len(summaries)==len(loaders)==15
        write(WORK/'loader_validation.json',dict(status='passed',datasets=loaders,relationships=relationships))
        lines=['# Latest ARX e85r15 / e90r10 / e95r5 datasets','',
               'Output: /mnt/data/xule/TATE/outputs/lerobot/local/','',
               'Latest versions: cube/bowl/drawer/cola 1111; hanging 1116. All ego use existing r50 position+orientation SceneBridge labels. No camera dropout; ego head only, real all three cameras.',
               '', 'Real subsets: a shared seed-1117 permutation of each existing r20, taking prefixes 15/10/5. r5 is a subset of r10, r15, r20, r50. Ego prefixes 85/90/95 of existing healthy e100 extend e80. Same source sample labels and videos are preserved; new per-episode/global statistics and indices are generated.',
               '', '| Dataset | Ego | Real | Frames |','|---|---:|---:|---:|']
        for s in summaries:lines.append(f"| {Path(s['dataset']).name} | {s['counts']['ego']['episodes']} | {s['counts']['real']['episodes']} | {s['frames']} |")
        lines+=['','All 15 datasets passed full label/index/mask/video/statistics checks, 50-step LeRobot loading, boundary padding and cross-recipe source equality. OpenPI normalization stats must be computed for the new names before training.','']
        (WORK/'report.md').write_text('\n'.join(lines))
        write(WORK/'status.json',dict(state='complete',datasets=15,finished_at=time.time()))
        print('COMPLETE 15',flush=True)
    except Exception:
        write(WORK/'status.json',dict(state='failed',completed=len(summaries),traceback=traceback.format_exc(),updated_at=time.time()))
        raise


if __name__=='__main__':main()
