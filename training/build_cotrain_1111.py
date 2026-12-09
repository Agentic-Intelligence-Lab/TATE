"""Build matched, nested 1111 recipes from validated ARX source labels.

Old datasets are read-only. Video files may share inodes; metadata never does.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training import build_arx_cotrain_datasets as b
from training.build_e50r50_none import raw_values

TASKS = ['cube', 'bowl', 'hanging', 'drawer', 'cola']
RECIPES = [(0,100,False),(50,50,False),(80,20,False),(100,0,False),
           (50,50,True),(80,20,True),(100,0,True),(0,50,False),(0,20,False)]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(p)


def stats(x):
    return {k: getattr(x,k)(axis=0).tolist() for k in ['min','max','mean','std']} | {'count':[len(x)]}


def parents(task, out):
    batch = '1106' if task in TASKS[:3] else '1103'
    label = task+'_'+batch
    er = batch == '1106'
    return label, dict(real100=out/(label+('_e0r100' if er else '_r100e0')),
                      real50=out/(label+'_e0r50'),
                      ego100=out/(label+('_e100r0' if er else '_r0e100')),
                      raw80=out/(label+'_e80r20_none'))


def plan(task, out):
    label, paths = parents(task, out)
    manifests = {k: read(v/'dataset_manifest.json') for k,v in paths.items()}
    assert all(m['status']=='validated' for m in manifests.values())
    selection = read(ROOT/'outputs/calibration_real_subsets_1109'/f'{label}_selection.json')
    r50, r20 = selection['r50_episode_ids'], selection['r20_episode_ids']
    oldr100 = [r['episode'] for r in manifests['real100']['sources']]
    r100 = r50 + [ep for ep in oldr100 if ep not in r50][:50]
    e100 = [r['episode'] for r in manifests['ego100']['sources']]
    assert len(set(r100))==100 and len(set(r50))==50 and len(set(r20))==20
    assert set(r20)<set(r50)<set(r100) and len(set(e100))==100
    assert set(r50)=={r['episode'] for r in manifests['real50']['sources']}
    raw80 = [r['episode'] for r in manifests['raw80']['sources'] if r['domain']=='ego']
    assert raw80==e100[:80], (task,'existing raw80 is not a prefix of ego100')
    for model in selection['calibration_models']:
        assert sha(model['path'])==model['sha256']
        assert read(model['path'])['provenance']['real_episode_ids']==r50
    return dict(task=task, source_label=label, output_label=task+'_1111',
                source_root=selection['source_root'], active_sides=selection['active_sides'],
                task_prompt=selection['task_prompt'], r100=r100, r50=r50, r20=r20,
                e100=e100, e80=e100[:80], e50=e100[:50],
                r20_sampling_seed=selection['r20_sampling_seed'],
                calibration_models=selection['calibration_models'],
                calibration_gripper_exceptions=selection.get('calibration_gripper_exceptions',[]),
                r100_added_vs_previous=sorted(set(r100)-set(oldr100)),
                r100_removed_vs_previous=sorted(set(oldr100)-set(r100)),
                parents={k:str(v) for k,v in paths.items()},
                parent_manifest_sha256={k:sha(v/'dataset_manifest.json') for k,v in paths.items()})


def cache_sources(p):
    cache = {}
    for kind in ['real100','real50','ego100','raw80']:
        root = Path(p['parents'][kind])
        assert sha(root/'dataset_manifest.json')==p['parent_manifest_sha256'][kind]
        records = read(root/'dataset_manifest.json')['sources']
        for rec in records:
            domain, ep = rec['domain'], rec['episode']
            if kind=='raw80' and domain!='ego':
                continue
            variant = 'none' if kind=='raw80' else ('real' if domain=='real' else 'corrected')
            path = root/'data/chunk-000'/f'file-{rec["output_episode"]:03d}.parquet'
            tab = pq.read_table(path)
            state = np.asarray(tab['observation.state'].to_pylist(),np.float32)
            action = np.asarray(tab['action'].to_pylist(),np.float32)
            assert len(state)==rec['source_frames']-1
            assert np.array_equal(action[:-1],state[1:]) and np.isfinite(state).all() and np.isfinite(action).all()
            assert set(tab['policy.source_episode_index'].to_pylist())=={ep}
            assert sha(rec['source_parquet'])==rec['source_sha256']
            values = np.vstack([state,action[-1]])
            cache[(variant,ep)] = (values,dict(rec, parent_dataset=str(root),parent_parquet_sha256=sha(path)))
    for ep in p['e100']:
        corrected, rec = cache['corrected',ep]
        if ('none',ep) not in cache:
            raw, _ = raw_values(rec,p['active_sides'])
            cache['none',ep] = (raw, dict(rec, eef_path=rec['original_eef_path'],
                                       eef_sha256=rec['original_eef_sha256'],ego_correction='none'))
        raw = cache['none',ep][0]
        assert raw.shape==corrected.shape
        for off in [0,8]:
            assert np.array_equal(raw[:,off+7],corrected[:,off+7])
    for variant, ep in cache:
        x = cache[variant,ep][0]
        for off in [3,11]:
            q = x[:,off:off+4]
            assert np.max(abs(np.linalg.norm(q,axis=1)-1))<1e-6
            assert np.min(np.sum(q[:-1]*q[1:],axis=1))>=-1e-7
        if len(p['active_sides'])==1:
            assert np.all(x[:,:8]==b.CANONICAL_ARM)
    return cache


def build_recipe(p, cache, out, work, ne, nr, none):
    name = f'{p["output_label"]}_e{ne}r{nr}'+('_none' if none else '')
    target = out/name
    eids, rids = p['e100'][:ne], p[f'r{nr}'] if nr else []
    recipe = dict(ego=ne,real=nr)
    if target.exists():
        old = read(target/'dataset_manifest.json')
        assert old['status']=='validated' and old['selection']==p and old['recipe']==recipe
        return old['summary']
    staging = target.with_name(target.name+'.building')
    if staging.exists():
        raise FileExistsError(f'Incomplete staging needs inspection: {staging}')
    sides = tuple(p['active_sides']); mask = b.eef_mask(sides)
    source = Path(p['source_root']); info = read(source/'meta/info.json')
    threshold = -1.65 if p['task'] in ['bowl','hanging'] else -2.6
    spec = b.TaskSpec(p['output_label'],'cotrain_1111','none' if none else 'r50',
                     p['task_prompt'],sides,source,Path(p['parents']['ego100']))
    writer = b.DatasetWriter(staging,info,spec,'train','nodropout','head',eids,rids,mask,
                            'matched nested 1111 selection; all train',False,
                            real_gripper_threshold=threshold)
    records, epstats = [], []
    for domain, ids in [('ego',eids),('real',rids)]:
        variant = 'real' if domain=='real' else ('none' if none else 'corrected')
        for ep in ids:
            values, rec = cache[variant,ep]
            length = len(values)-1
            writer.add(source=domain,source_root=source,source_episode=ep,selected=np.arange(length),
                       source_length=len(values),state=values[:-1],action=values[1:],
                       source_frame_index=np.arange(length),
                       image_mask=np.tile([1,0,0] if domain=='ego' else [1,1,1],(length,1)).astype(bool))
            records.append(dict(rec,output_episode=len(records)))
            epstats.append(dict(episode_index=len(epstats),stats={
                'observation.state':stats(values[:-1]),'action':stats(values[1:])}))
    summary = writer.finish(); summary['dataset']=str(target)
    meta = read(staging/'meta/info.json'); meta['total_videos']=(ne+nr)*3
    meta['arx_eef']['gripper']=f'binary: real raw > {threshold:g} closed; recorded calibration debounce exceptions preserved'
    write(staging/'meta/info.json',meta)
    b.write_jsonl(staging/'meta/episodes_stats.jsonl',epstats)
    prov = read(staging/'cotrain_provenance.json')
    calibrated = ne>0 and not none
    prov.update(correction=None,correction_models=p['calibration_models'] if calibrated else [],
                ego_correction_real_count=50 if calibrated else 0,
                calibration_real_ids=p['r50'] if calibrated else [],
                ego_variant='none' if none else ('r50' if ne else None),
                ego_label_source='original uncorrected native EEF' if none else 'validated r50 native EEF' if ne else None,
                ego_gripper_binary_threshold_raw=None,ego_gripper_source='original healthy grasp_state',
                gripper_binary_comparison='>',camera_dropout=False,
                calibration_gripper_exceptions=[x for x in p['calibration_gripper_exceptions'] if x['episode'] in rids],
                selection_file=str(work/f'{p["task"]}_selection.json'),
                total_distinct_real_supervision=len(set(rids)|set(p['r50'] if calibrated else [])))
    write(staging/'cotrain_provenance.json',prov)
    offset = 0; arrays = {'observation.state':[],'action':[]}
    for i,rec in enumerate(records):
        table = pq.read_table(staging/f'data/chunk-000/file-{i:03d}.parquet')
        variant = 'real' if rec['domain']=='real' else ('none' if none else 'corrected')
        expected = cache[variant,rec['episode']][0]; n=len(expected)-1
        assert len(table)==n and np.array_equal(table['index'].to_pylist(),np.arange(offset,offset+n))
        assert np.array_equal(table['frame_index'].to_pylist(),np.arange(n))
        assert np.array_equal(table['policy.source_frame_index'].to_pylist(),np.arange(n))
        assert set(table['episode_index'].to_pylist())=={i}
        assert set(table['policy.source_episode_index'].to_pylist())=={rec['episode']}
        assert set(table['policy.domain'].to_pylist())=={int(rec['domain']=='real')}
        assert np.all(np.asarray(table['policy.action_mask'].to_pylist())==mask)
        assert table['policy.state_mask'].equals(table['policy.action_mask'])
        assert np.all(np.asarray(table['policy.image_mask'].to_pylist())==([1,1,1] if rec['domain']=='real' else [1,0,0]))
        assert np.allclose(table['timestamp'].to_pylist(),np.arange(n)/info['fps'],atol=1e-6)
        for column, expected_values in [('observation.state',expected[:-1]),('action',expected[1:])]:
            values = np.asarray(table[column].to_pylist(),np.float32)
            assert np.array_equal(values,expected_values)
            arrays[column].append(values)
            for metric in ['min','max','mean','std']:
                assert np.allclose(getattr(values,metric)(axis=0),epstats[i]['stats'][column][metric],atol=1e-6)
        for key in b.VIDEO_KEYS:
            dst=staging/'videos'/key/'chunk-000'/f'file-{i:03d}.mp4'
            src=b.source_video(source,key,rec['episode'])
            assert dst.is_file() and (os.path.samefile(src,dst) or sha(src)==sha(dst))
        offset += n
    aggregate=read(staging/'meta/stats.json')
    for column, chunks in arrays.items():
        values=np.concatenate(chunks)
        assert aggregate[column]['count']==[offset]
        for metric in ['min','max','mean','std']:
            assert np.allclose(getattr(values,metric)(axis=0),aggregate[column][metric],atol=1e-6)
    assert offset==summary['frames'] and summary['episodes']==ne+nr
    assert meta['splits']=={'train':f'0:{ne+nr}'}
    assert len(list((staging/'videos').rglob('*.mp4')))==3*(ne+nr)
    validation=dict(status='passed',frames=offset,episodes=ne+nr,labels_match_source_cache=True,
                    next_state_alignment=True,video_identity=True,all_stats_recomputed=True,
                    image_mask_ego=[1,0,0],image_mask_real=[1,1,1],nested_selection=True)
    write(staging/'validation.json',validation)
    write(staging/'dataset_manifest.json',dict(status='validated',task=p['task'],variant='none' if none else 'r50' if ne else 'real',
          recipe=recipe,selection=p,sources=records,summary=summary,validation=validation,builder_sha256=sha(__file__)))
    staging.rename(target)
    print('BUILT',name,offset,flush=True)
    return summary


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--tasks',nargs='+',default=TASKS,choices=TASKS)
    args=ap.parse_args()
    out=ROOT/'outputs/lerobot/local'; work=ROOT/'outputs/cotrain_1111'; work.mkdir(exist_ok=True)
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(work/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    all_plans=[plan(t,out) for t in args.tasks]
    for p in all_plans:write(work/f'{p["task"]}_selection.json',p)
    write(work/'preflight.json',dict(status='passed',tasks=all_plans))
    if args.preflight:
        print('PREFLIGHT PASSED',len(all_plans),flush=True);return
    summaries=[]
    try:
        for p in all_plans:
            write(work/'status.json',dict(state='running',stage='source_cache',task=p['task'],pid=os.getpid(),completed=len(summaries),updated_at=time.time()))
            cache=cache_sources(p)
            for ne,nr,none in RECIPES:
                write(work/'status.json',dict(state='running',stage='build_validate',task=p['task'],recipe=[ne,nr,none],pid=os.getpid(),completed=len(summaries),updated_at=time.time()))
                summaries.append(build_recipe(p,cache,out,work,ne,nr,none))
                write(work/'datasets_summary.json',summaries)
            del cache
        write(work/'status.json',dict(state='running',stage='loader_validation',datasets=len(summaries),pid=os.getpid(),updated_at=time.time()))
        env=dict(os.environ,HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1')
        subprocess.run([str(ROOT/'thirdparty/openpi/.venv/bin/python'),'-u',str(ROOT/'scripts/validate_cotrain_1111.py')],cwd=ROOT,env=env,check=True)
        assert read(work/'loader_validation.json')['status']=='passed'
        write(work/'status.json',dict(state='complete',datasets=len(summaries),updated_at=time.time()))
        print('COMPLETE',len(summaries),flush=True)
    except Exception:
        write(work/'status.json',dict(state='failed',completed=len(summaries),traceback=traceback.format_exc(),updated_at=time.time()))
        raise


if __name__=='__main__':
    main()
