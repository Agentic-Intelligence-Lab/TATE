"""Build raw ego controls and exactly matched real-only 15/10/5 subsets."""
from __future__ import annotations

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
from training.build_e50r50_none import build as build_none

OUT=ROOT/'outputs/lerobot/local'
WORK=ROOT/'outputs/cotrain_small_real_controls_1117'
BASE=ROOT/'outputs/cotrain_small_real_1117'
TASKS=[('cube','1111'),('bowl','1111'),('hanging','1116'),('drawer','1111'),('cola','1111')]
COUNTS=[(85,15),(90,10),(95,5)]


def real_cache(p):
    root=OUT/(p['output_label']+'_e0r100');manifest=read(root/'dataset_manifest.json')
    assert manifest['status']=='validated'
    cache={}
    for record in manifest['sources']:
        ep=record['episode']
        if ep not in p['r15']:continue
        path=root/f'data/chunk-000/file-{record["output_episode"]:03d}.parquet'
        table=pq.read_table(path)
        state=np.asarray(table['observation.state'].to_pylist(),np.float32)
        action=np.asarray(table['action'].to_pylist(),np.float32)
        assert state.shape==action.shape and len(state)==record['source_frames']-1
        assert np.array_equal(action[:-1],state[1:])
        assert np.isfinite(state).all() and np.isfinite(action).all()
        assert sha(record['source_parquet'])==record['source_sha256']
        cache['real',ep]=(np.vstack([state,action[-1]]),dict(record,parent_dataset=str(root),parent_parquet_sha256=sha(path)))
    assert len(cache)==15
    return cache


def main():
    WORK.mkdir(parents=True,exist_ok=True);signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(WORK/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    summaries=[];loaders=[];relations=[]
    try:
        assert read(BASE/'status.json')['state']=='complete'
        plans=[read(BASE/task/f'{task}_selection.json') for task,_ in TASKS]
        for p in plans:
            assert set(p['r5'])<set(p['r10'])<set(p['r15'])<set(p['r20'])
            for ne,nr in COUNTS:
                ref=OUT/(p['output_label']+f'_e{ne}r{nr}')
                m=read(ref/'dataset_manifest.json');v=read(ref/'cotrain_provenance.json')
                assert m['status']=='validated' and m['selection']==p
                assert v['real_selected_episode_ids']==p[f'r{nr}']
                assert v['ego_selected_episode_ids']==p['e100'][:ne]
        write(WORK/'preflight.json',dict(status='passed',plans=plans))
        for p in plans:
            task=p['task'];work=WORK/task;work.mkdir(exist_ok=True)
            write(work/f'{task}_selection.json',p);sub=[]
            cache=real_cache(p)
            for ne,nr in COUNTS:
                write(WORK/'status.json',dict(state='running',stage='real_only',task=task,recipe=[0,nr],completed=len(summaries),pid=os.getpid(),updated_at=time.time()))
                result=build_recipe(p,cache,OUT,work,0,nr,False)
                sub.append(result);summaries.append(result)
                write(work/'datasets_summary.json',sub);write(WORK/'datasets_summary.json',summaries)
            del cache
            for ne,nr in COUNTS:
                write(WORK/'status.json',dict(state='running',stage='uncorrected_ego',task=task,recipe=[ne,nr],completed=len(summaries),pid=os.getpid(),updated_at=time.time()))
                result=build_none(OUT,work,p['output_label'],'er',ne,nr)
                sub.append(result);summaries.append(result)
                write(work/'datasets_summary.json',sub);write(WORK/'datasets_summary.json',summaries)
        for p,(_,batch) in zip(plans,TASKS):
            work=WORK/p['task']
            write(WORK/'status.json',dict(state='running',stage='loader_validation',task=p['task'],datasets=len(summaries),pid=os.getpid(),updated_at=time.time()))
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',OMP_NUM_THREADS='1')
            with (work/'loader.log').open('a') as log:
                subprocess.run([str(ROOT/'thirdparty/openpi/.venv/bin/python'),'-u','scripts/validate_cotrain_1116.py',
                                '--work-dir',str(work),'--batch-label',batch],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            validation=read(work/'loader_validation.json')
            assert validation['status']=='passed' and len(validation['datasets'])==6
            for ne,nr in COUNTS:
                prefix=p['output_label']
                mixed=read(OUT/(prefix+f'_e{ne}r{nr}')/'cotrain_provenance.json')
                raw=read(OUT/(prefix+f'_e{ne}r{nr}_none')/'cotrain_provenance.json')
                pure=read(OUT/(prefix+f'_e0r{nr}')/'cotrain_provenance.json')
                assert mixed['real_selected_episode_ids']==raw['real_selected_episode_ids']==pure['real_selected_episode_ids']==p[f'r{nr}']
                assert mixed['ego_selected_episode_ids']==raw['ego_selected_episode_ids']==p['e100'][:ne]
            loaders.extend(validation['datasets'])
            relations.append(dict(task=p['output_label'],status='passed',mixed_none_real_only_exact_real_ids=True,
                                  corrected_none_exact_ego_ids=True,r5_subset_r10_subset_r15_subset_r20=True))
            print('LOADER AND MATCHING PASSED',p['output_label'],flush=True)
        assert len(summaries)==len(loaders)==30
        write(WORK/'loader_validation.json',dict(status='passed',datasets=loaders,relationships=relations))
        lines=['# Latest ARX small-real controls','',
               'Output: /mnt/data/xule/TATE/outputs/lerobot/local/','',
               'cube/bowl/drawer/cola use 1111; hanging uses 1116. Raw ego controls preserve exact reference IDs, order, video, gripper and non-pose columns. Real-only sets use exactly the real IDs in each corresponding corrected/raw mixture. r5 is a subset of r10, r15, r20. All labels/statistics and actual 50-step LeRobot loading validated.',
               '', '| Dataset | Ego | Real | Frames |','|---|---:|---:|---:|']
        for s in summaries:lines.append(f"| {Path(s['dataset']).name} | {s['counts']['ego']['episodes']} | {s['counts']['real']['episodes']} | {s['frames']} |")
        lines+=['','Ego head-only; real three cameras. Single train split, no camera dropout. Compute new OpenPI normalization stats before training.','']
        (WORK/'report.md').write_text('\n'.join(lines))
        write(WORK/'status.json',dict(state='complete',datasets=30,finished_at=time.time()))
        print('COMPLETE 30',flush=True)
    except Exception:
        write(WORK/'status.json',dict(state='failed',completed=len(summaries),traceback=traceback.format_exc(),updated_at=time.time()))
        raise


if __name__=='__main__':main()
