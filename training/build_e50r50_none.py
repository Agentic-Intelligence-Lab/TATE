"""Create raw-ego controls using exactly the episodes of validated cotrain sets."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from evaluation.events import event_health, extract_events
from evaluation.loaders.eef_json import load_eef_json
from training import build_arx_cotrain_datasets as b

DEFAULTS = ['cube_1103', 'bowl_1103', 'hanging_1103', 'drawer_1103', 'cola_1103', 'cube_1105']


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def stats(values):
    return {k: getattr(values, k)(axis=0).tolist() for k in ['min','max','mean','std']} | {'count':[len(values)]}


def copy_file(source, target):
    # Only videos share inodes; every mutable metadata/label file is copied.
    if Path(source).suffix == '.mp4':
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
    else:
        shutil.copy2(source, target)


def raw_values(record, sides):
    path = Path(record['original_eef_path'])
    assert path.name == 'eef_raw.json' and '/prepared_eef/' not in str(path)
    assert sha(path) == record['original_eef_sha256']
    tr = load_eef_json(path, record['episode'])
    assert tr.n == record['source_frames']
    values = np.tile(np.r_[b.CANONICAL_ARM,b.CANONICAL_ARM], (tr.n,1))
    expected = ['open','close','open','close'] if len(sides)==2 else ['open','close','open']
    for side in sides:
        arm = tr.sides[side]
        assert arm.valid.all()
        assert arm.frame_name == f'{side}_flange_zero'
        assert event_health(extract_events(tr,side),expected)['valid']
        off = 0 if side=='left' else 8
        values[:,off:off+7] = arm.pose_xyzw
        values[:,off+7] = arm.gripper_binary
        values[:,off+3:off+7] = b.continuous_quaternions(values[:,off+3:off+7])
    assert np.isfinite(values).all()
    return values.astype(np.float32), tr


def locate(root, name):
    candidates = [root/name,root/'local'/name]
    found = [p for p in candidates if (p/'dataset_manifest.json').exists()]
    assert len(found)==1, (name,found)
    return found[0]


def build(root, work, label, reference_order='re', ego_count=50, real_count=50):
    assert ego_count > 0 and real_count >= 0 and ego_count+real_count == 100
    suffix = f'_e{ego_count}r{real_count}' if reference_order=='er' else f'_r{real_count}e{ego_count}'
    reference = locate(root,label+suffix)
    target = root/(label+f'_e{ego_count}r{real_count}_none')
    recipe = dict(real=real_count,ego=ego_count)
    manifest = read(reference/'dataset_manifest.json')
    reference_hash = sha(reference/'dataset_manifest.json')
    assert manifest['status']=='validated' and manifest['recipe']==recipe
    if target.exists():
        previous = read(target/'dataset_manifest.json')
        assert previous['status']=='validated' and previous['variant']=='none'
        assert previous['reference_manifest_sha256']==reference_hash
        assert previous['recipe']==recipe
        return previous['summary']
    staging = target.with_name(target.name+'.building')
    if staging.exists():
        raise FileExistsError(f'Incomplete target requires inspection: {staging}')
    records = manifest['sources']
    assert len(records)==100
    counts = {domain:sum(r['domain']==domain for r in records) for domain in ['real','ego']}
    assert counts==recipe
    ids = {d:[r['episode'] for r in records if r['domain']==d] for d in counts}
    assert all(len(set(selected))==counts[d] for d,selected in ids.items())
    info = read(reference/'meta/info.json')
    sides = info['arx_eef']['active_sides']
    assert info['total_episodes']==100 and info['splits']=={'train':'0:100'}
    shutil.copytree(reference,staging,copy_function=copy_file)
    # A copied validation/manifest must not describe an unfinished raw variant.
    write(staging/'dataset_manifest.json',dict(status='building',variant='none',reference=str(reference)))
    (staging/'validation.json').unlink(missing_ok=True)
    epstats = [json.loads(line) for line in (reference/'meta/episodes_stats.jsonl').read_text().splitlines()]
    assert len(epstats)==100
    output_records = []
    states, actions = [], []
    max_pos = max_rot = 0.0
    different_ego_episodes = 0
    comparison = []
    for i, record in enumerate(records):
        assert record['output_episode']==i
        assert sha(Path(record['source_parquet']))==record['source_sha256']
        before = pq.read_table(reference/f'data/chunk-000/file-{i:03d}.parquet')
        old_s = np.asarray(before['observation.state'].to_pylist(),np.float32)
        old_a = np.asarray(before['action'].to_pylist(),np.float32)
        n = len(before)
        assert n==record['source_frames']-1
        output_record = copy.deepcopy(record)
        if record['domain']=='ego':
            values,tr = raw_values(record,sides)
            state,action = values[:-1],values[1:]
            for side in sides:
                off = 0 if side=='left' else 8
                assert np.array_equal(state[:,off+7],old_s[:,off+7])
                assert np.array_equal(action[:,off+7],old_a[:,off+7])
                pos=float(np.max(abs(values[:,off:off+3]-tr.sides[side].position)))
                rot=float(np.max((Rotation.from_quat(values[:,off+3:off+7]).inv()*Rotation.from_quat(tr.sides[side].quaternion_xyzw)).magnitude()))
                max_pos=max(max_pos,pos);max_rot=max(max_rot,rot)
                assert pos<1e-6 and rot<1e-6
            if len(sides)==1:
                assert np.array_equal(state[:,:8],old_s[:,:8]) and np.array_equal(action[:,:8],old_a[:,:8])
            changed = not np.array_equal(state,old_s)
            different_ego_episodes += int(changed)
            assert changed, (label,record['episode'],'raw and calibrated states identical')
            table = before
            for column,array in [('observation.state',state),('action',action)]:
                index = table.schema.get_field_index(column)
                table = table.set_column(index,table.schema.field(index),pa.array(array.tolist(),type=table.schema.field(index).type))
            path = staging/f'data/chunk-000/file-{i:03d}.parquet'
            pq.write_table(table,path,compression='zstd')
            output_record.update(eef_path=record['original_eef_path'],eef_sha256=record['original_eef_sha256'],ego_correction='none')
        else:
            state,action = old_s,old_a
        for off in [3,11]:
            full=np.vstack([state,action[-1]])
            assert np.max(abs(np.linalg.norm(full[:,off:off+4],axis=1)-1))<1e-6
            assert np.min(np.sum(full[1:,off:off+4]*full[:-1,off:off+4],axis=1))>=-1e-7
        after = pq.read_table(staging/f'data/chunk-000/file-{i:03d}.parquet')
        assert before.column_names==after.column_names and len(after)==n
        for column in before.column_names:
            if column not in ['observation.state','action']:
                assert before[column].equals(after[column]),(label,i,column)
        saved_s=np.asarray(after['observation.state'].to_pylist(),np.float32)
        saved_a=np.asarray(after['action'].to_pylist(),np.float32)
        assert np.array_equal(saved_s,state) and np.array_equal(saved_a,action)
        assert np.array_equal(saved_a[:-1],saved_s[1:])
        if record['domain']=='real':
            assert before.equals(after) and sha(reference/f'data/chunk-000/file-{i:03d}.parquet')==sha(staging/f'data/chunk-000/file-{i:03d}.parquet')
        for key in b.VIDEO_KEYS:
            video = Path('videos')/key/'chunk-000'/f'file-{i:03d}.mp4'
            assert os.path.samefile(reference/video,staging/video) or sha(reference/video)==sha(staging/video)
        epstats[i]['stats']['observation.state']=stats(saved_s)
        epstats[i]['stats']['action']=stats(saved_a)
        states.append(saved_s);actions.append(saved_a)
        output_records.append(output_record)
        comparison.append(dict(output_episode=i,domain=record['domain'],source_episode=record['episode'],frames=n,non_pose_columns_identical=True,real_labels_identical=record['domain']=='real'))
        if i%25==0:
            print(label,'verified',i,flush=True)
    assert different_ego_episodes==ego_count
    aggregate=read(staging/'meta/stats.json')
    for column,arrays in [('observation.state',states),('action',actions)]:
        aggregate[column]=stats(np.concatenate(arrays))
    write(staging/'meta/stats.json',aggregate)
    b.write_jsonl(staging/'meta/episodes_stats.jsonl',epstats)
    info['total_videos']=300
    write(staging/'meta/info.json',info)
    provenance=read(staging/'cotrain_provenance.json')
    provenance.update(task=target.name,correction=None,correction_sha256=None,correction_models={},ego_correction_real_count=0,calibration_real_ids=[],ego_label_source='original uncorrected native WiLoR EEF, position and orientation; no SceneBridge',ego_variant='none',ego_gripper_source='original healthy grasp_state',camera_dropout=False,reference_corrected_dataset=str(reference),reference_manifest_sha256=reference_hash)
    write(staging/'cotrain_provenance.json',provenance)
    summary=dict(dataset=str(target),episodes=100,frames=sum(len(a) for a in states),counts=provenance['counts'])
    assert summary['frames']==info['total_frames']==manifest['summary']['frames']
    assert len(list((staging/'data').rglob('*.parquet')))==100 and len(list((staging/'videos').rglob('*.mp4')))==300
    # Re-read the written statistics and verify against persisted labels.
    saved_stats=read(staging/'meta/stats.json')
    for column,arrays in [('observation.state',states),('action',actions)]:
        values=np.concatenate(arrays)
        assert saved_stats[column]['count']==[summary['frames']]
        for metric in ['min','max','mean','std']:
            assert np.allclose(getattr(values,metric)(axis=0),saved_stats[column][metric],atol=1e-6)
    assert (staging/'meta/tasks.jsonl').read_bytes()==(reference/'meta/tasks.jsonl').read_bytes()
    validation=dict(status='passed',episodes=100,counts=counts,frames=summary['frames'],videos=300,reference_sample_ids_identical=True,real_parquet_bytes_identical=True,ego_pose_source='original uncorrected eef_raw.json',ego_changed_episodes=different_ego_episodes,no_missing_detection_in_active_arms=True,max_position_export_error_m=max_pos,max_rotation_export_error_rad=max_rot,non_pose_columns_identical=True,reference_videos_identical=True,statistics_recomputed=True,active_sides=sides)
    write(staging/'validation.json',validation)
    selection=dict(reference_dataset=str(reference),reference_manifest_sha256=reference_hash,ego_ids=ids['ego'],real_ids=ids['real'],sample_selection='exact reference cotrain episode IDs and order',correction='none')
    write(staging/'dataset_manifest.json',dict(status='validated',variant='none',task=manifest['task'],recipe=recipe,summary=summary,selection=selection,sources=output_records,reference_manifest_sha256=reference_hash,reference_dataset=str(reference),validation=validation,builder=str(Path(__file__).resolve()),builder_sha256=sha(Path(__file__).resolve())))
    write(staging/'reference_comparison.json',dict(reference=str(reference),episodes=comparison))
    staging.rename(target)
    print('BUILT',target.name,summary['frames'],flush=True)
    write(work/(label+'_validation.json'),validation)
    return summary


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('/mnt/data/xule/TATE'))
    ap.add_argument('--datasets',nargs='+',default=DEFAULTS)
    ap.add_argument('--output-root',type=Path)
    ap.add_argument('--work-dir',type=Path)
    ap.add_argument('--reference-order',choices=['re','er'],default='re')
    ap.add_argument('--ego-count',type=int,default=50)
    ap.add_argument('--real-count',type=int,default=50)
    args=ap.parse_args()
    root=args.output_root or args.root/'outputs/lerobot';work=args.work_dir or args.root/'outputs/cotrain_none'
    work.mkdir(parents=True,exist_ok=True)
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(work/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        summaries=[]
        for label in args.datasets:
            write(work/'status.json',dict(state='running',stage='build_validate',dataset=label,pid=os.getpid(),completed=len(summaries),updated_at=time.time()))
            summaries.append(build(root,work,label,args.reference_order,args.ego_count,args.real_count))
            write(work/'datasets_summary.json',summaries)
        write(work/'status.json',dict(state='running',stage='loader_validation',datasets=len(summaries),pid=os.getpid(),updated_at=time.time()))
        env=dict(os.environ,HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        command=[str(args.root/'thirdparty/openpi/.venv/bin/python'),'-u','scripts/smoke_1103_cotrain_loader.py','--work-dir',str(work)]
        subprocess.run(command,cwd=args.root,env=env,stdin=subprocess.DEVNULL,check=True)
        loader=read(work/'loader_validation.json')
        assert loader['status']=='passed' and len(loader['datasets'])==len(summaries)
        lines=[f'# e{args.ego_count}r{args.real_count}_none 数据集','',
               f'每个数据集使用对应已校正数据集的同一批 {args.ego_count} 条 ego、{args.real_count} 条真机，episode 顺序、视频和所有非位姿数据列一致。ego 的位置和姿态来自原始未校正 eef_raw.json，动作重新取下一帧；真机 parquet 字节完全一致。','',
               '全部样本在所有活动臂上全帧有效，沿用原有健康样本选择；单一 train split、无 camera dropout。已重新计算全局和逐 episode 状态/动作统计，并通过实际 LeRobotDataset 加载。','',
               '| 数据集 | 真机 | ego | 帧数 |','|---|---:|---:|---:|']
        for s in summaries:
            lines.append(f"| {Path(s['dataset']).name} | {args.real_count} | {args.ego_count} | {s['frames']} |")
        lines += ['',f'服务器输出目录：`{root}`','']
        (work/'report.md').write_text('\n'.join(lines))
        write(work/'status.json',dict(state='complete',datasets=len(summaries),loader_validation='passed',finished_at=time.time()))
        print('COMPLETE',len(summaries),'datasets',flush=True)
    except Exception:
        write(work/'status.json',dict(state='failed',traceback=traceback.format_exc(),finished_at=time.time()))
        raise


if __name__=='__main__':
    main()
