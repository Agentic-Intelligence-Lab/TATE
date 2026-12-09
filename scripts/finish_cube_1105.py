"""Server-owned restartable cube_1105 calibration, dataset build and validation."""
import fcntl
import json
import os
import signal
import subprocess
import time
import traceback
from pathlib import Path

ROOT = Path('/mnt/data/xule/TATE')
BASE = ROOT/'outputs/scenebridge_1105'
WORK = BASE/'cube'
COTRAIN = ROOT/'outputs/cotrain_1105'
PY = '/mnt/data/envs/lifego/bin/python'
TRAIN = str(ROOT/'thirdparty/openpi/.venv/bin/python')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def stage(name, command):
    checkpoint = WORK/f'{name}_complete.json'
    if checkpoint.exists():
        return
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1')
    with (WORK/f'{name}.log').open('a') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write(WORK/'pipeline_status.json', dict(state='running', stage=name, pid=process.pid, supervisor_pid=os.getpid(), updated_at=time.time()))
        code = process.wait()
    if code:
        raise RuntimeError(f'{name} exited {code}; see {WORK/name}.log')
    write(checkpoint, dict(command=command, returncode=code, finished_at=time.time()))


def report():
    result = read(WORK/'results.json')
    grasp = read(BASE/'grasp_r50/results.json')
    status = read(COTRAIN/'status.json')
    summaries = read(COTRAIN/'datasets_summary.json')
    lines = ['# cube_1105 校正与数据集报告', '',
             '数据源：`/mnt/data/xule/Data_TATE_1103/cube_1105`。共 200 条：100 真机 + 100 ego，偶数真机与随后奇数 ego 配对。', '',
             'SceneBridge 同时校正右臂位置和姿态。随机种子 1105，25/50/75 条真机采用嵌套子集；所有有效 ego 用于源域拟合。', '',
             f"有效校正 ego：{result['ego_corrected']}/100；修复夹爪事件：{result['grasp_event_repaired']} 条。", '',
             '## DTW 轨迹评估', '',
             '位置是仓库 DTW 累积距离除以平均有效输入长度；姿态是沿位置 DTW 路径的 SO(3) 角度均值。每个配对等权。', '',
             '| 真机校正数 | 评估集合 | 配对数 | 位置：前→后 (mm) | 姿态：前→后 (°) |', '|---:|---|---:|---:|---:|']
    for r in result['runs']:
        lines.append(f"| {r['real_count']} | {r['cohort']} | {r['n']} | {r['before_pos_mm']:.2f} → {r['after_pos_mm']:.2f} | {r['before_rot_deg']:.2f} → {r['after_rot_deg']:.2f} |")
    lines += ['', 'all_pairs 含拟合真机参考；holdout 为各自未拟合真机参考；common_holdout25 为三个校正规模共有的 25 条留出真机参考。ego 源域为 transductive。', '',
              '## 50 条真机校正：首次抓取点', '',
              'ego 与配对真机各取首次 open→close 的原生帧，直接比较 TCP，不做 DTW。闭合信号是抓取时刻代理，不代表实际接触定位或抓取成功率。', '',
              '| 集合 | N | 位置：前→后 (mm) | 姿态：前→后 (°) | 校正后位置 P90 (mm) |', '|---|---:|---:|---:|---:|']
    for r in grasp['runs']:
        if r['close_number']==1:
            lines.append(f"| {r['cohort']} | {r['n']} | {r['before_pos_mm_mean']:.2f} → {r['after_pos_mm_mean']:.2f} | {r['before_rot_deg_mean']:.2f} → {r['after_rot_deg_mean']:.2f} | {r['after_pos_mm_p90']:.2f} |")
    lines += ['', '## LeRobot 数据集', '',
              '输出目录：`/mnt/data/xule/TATE/outputs/lerobot/`。ego 使用 r50 校正；筛选全帧有效、事件健康且未修复事件的样本；不放回采样，全部为单一 train split，无相机 dropout。', '',
              '任务文本：`pick the cube and stack it on the blue plate`。状态/动作为 16 维原生 TCP，动作对应下一帧。', '',
              '| 数据集 | 真机 | ego | 帧数 |', '|---|---:|---:|---:|']
    for r in summaries:
        lines.append(f"| {Path(r['dataset']).name} | {r['counts']['real']['episodes']} | {r['counts']['ego']['episodes']} | {r['frames']} |")
    lines += ['', '未能生成的配方（若有）：', '', '```json', json.dumps(status['blocked_recipes'], ensure_ascii=False, indent=2), '```', '',
              '已通过保存 DTW 路径重算、校正文件校验值、原生 EEF 导出核对、数据集逐帧标签/元数据/视频检查，以及训练环境实际 LeRobotDataset 加载检查。', '']
    (WORK/'report.md').write_text('\n'.join(lines))


def main():
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    lock = (WORK/'pipeline.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        write(WORK/'pipeline_status.json', dict(state='waiting', stage='preprocess', supervisor_pid=os.getpid(), updated_at=time.time()))
        deadline = time.time()+12*3600
        while True:
            path = WORK/'preprocess_status.json'
            state = read(path) if path.exists() else {}
            if state.get('state')=='failed':
                raise RuntimeError('Preprocessing failed; inspect preprocess_status.json')
            if state.get('state')=='complete':
                break
            if time.time()>deadline:
                raise RuntimeError('Preprocessing deadline exceeded')
            time.sleep(20)
        assert len(list((WORK/'preprocess').glob('*/artifacts/eef/*/episode_*/eef_raw.json')))==100
        # The initial geometry job runs independently; reuse only complete audited outputs.
        if not (WORK/'scene_audit.json').exists() or not (WORK/'real_audit.json').exists():
            stage('geometry', [PY,'-u','scripts/extract_scenebridge_1103.py','--tasks','cube','--output-base',str(BASE),'--source','/mnt/data/xule/Data_TATE_1103/cube_1105','--pairs','100'])
        assert all(r['healthy'] for r in read(WORK/'scene_audit.json'))
        assert all(r['phase_ok'] for r in read(WORK/'real_audit.json'))
        stage('calibration_evaluation', [PY,'-u','scripts/run_scenebridge_1103.py','--task','cube','--output-base',str(BASE),'--pairs','100','--seed','1105'])
        stage('independent_validation', [PY,'-u','scripts/validate_scenebridge_1103.py','--tasks','cube','--output-base',str(BASE)])
        stage('grasp_evaluation', [PY,'-u','scripts/evaluate_1103_grasp_points.py','--tasks','cube','--root',str(BASE)])
        stage('cotrain_build', [PY,'-u','training/build_1103_cotrain_recipes.py','--tasks','cube','--batch-label','1105','--source','/mnt/data/xule/Data_TATE_1103/cube_1105','--calibration-base',str(BASE),'--work-dir',str(COTRAIN),'--pairs','100','--allow-partial','--resume'])
        stage('cotrain_validation', [PY,'-u','scripts/verify_1103_cotrain_recipes.py','--work-dir',str(COTRAIN),'--calibration-base',str(BASE),'--expected-datasets','0'])
        stage('loader_validation', [TRAIN,'-u','scripts/smoke_1103_cotrain_loader.py','--work-dir',str(COTRAIN)])
        report()
        status = read(COTRAIN/'status.json')
        write(WORK/'pipeline_status.json', dict(state=status['state'], stage='finished', datasets=status['datasets'], blocked_recipes=status['blocked_recipes'], finished_at=time.time()))
        print('FINISHED', status, flush=True)
    except Exception:
        write(WORK/'pipeline_status.json', dict(state='failed', traceback=traceback.format_exc(), finished_at=time.time()))
        raise


if __name__ == '__main__':
    main()
