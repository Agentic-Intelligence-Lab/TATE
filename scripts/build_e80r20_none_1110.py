"""Build five raw-ego controls, then verify the installed training loader."""
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path('/mnt/data/xule/TATE')
sys.path.insert(0, str(ROOT))
from training.build_e50r50_none import build, read, write


def main():
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    work = ROOT/'outputs/cotrain_e80r20_none_1110'
    work.mkdir(parents=True, exist_ok=True)
    lock = (work/'pipeline.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    targets = [('cube_1106', 'er'), ('bowl_1106', 'er'), ('hanging_1106', 'er'),
               ('drawer_1103', 're'), ('cola_1103', 're')]
    try:
        summaries = []
        for label, order in targets:
            write(work/'status.json', dict(state='running', stage='build_validate',
                  dataset=label, completed=len(summaries), pid=os.getpid(), updated_at=time.time()))
            summaries.append(build(ROOT/'outputs/lerobot/local', work, label, order, 80, 20))
            write(work/'datasets_summary.json', summaries)
        write(work/'status.json', dict(state='running', stage='loader_validation',
              datasets=len(summaries), pid=os.getpid(), updated_at=time.time()))
        env = dict(os.environ, HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        subprocess.run([str(ROOT/'thirdparty/openpi/.venv/bin/python'), '-u',
                        'scripts/smoke_1103_cotrain_loader.py', '--work-dir', str(work)],
                       cwd=ROOT, env=env, stdin=subprocess.DEVNULL, check=True)
        loader = read(work/'loader_validation.json')
        assert loader['status'] == 'passed' and len(loader['datasets']) == len(targets)
        lines = ['# 五个任务 e80r20_none 数据集', '',
                 '服务器目录：`/mnt/data/xule/TATE/outputs/lerobot/local`。', '',
                 '每个数据集 80 条未校正 ego + 20 条真机，与对应已校正 e80r20 数据集保持完全相同的样本和顺序。'
                 'ego 位置和姿态恢复自原始 eef_raw.json，action 使用下一帧；真机 parquet 字节一致。', '',
                 '仅采用全帧有效、无事件修复的健康样本；单一 train split，无相机 dropout。'
                 'ego 仅头部输入，真机三路输入。全局及逐 episode 状态/动作统计已重算，实际 LeRobot 加载通过。', '',
                 '| 数据集 | ego | 真机 | 帧数 |', '|---|---:|---:|---:|']
        for summary in summaries:
            lines.append(f"| {Path(summary['dataset']).name} | 80 | 20 | {summary['frames']} |")
        (work/'report.md').write_text('\n'.join(lines)+'\n')
        write(work/'status.json', dict(state='complete', datasets=len(summaries),
              loader_validation='passed', finished_at=time.time()))
        print('COMPLETE', len(summaries), 'datasets', flush=True)
    except Exception:
        write(work/'status.json', dict(state='failed', traceback=traceback.format_exc(),
              finished_at=time.time()))
        raise


if __name__ == '__main__':
    main()
