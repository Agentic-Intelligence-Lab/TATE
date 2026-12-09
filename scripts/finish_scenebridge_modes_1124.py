"""Finish reporting after detached CPU evaluation, including client disconnects."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path('/mnt/data/xule/TATE')
OUT=ROOT/'outputs/scenebridge_mode_ablation_1124'


def main():
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(OUT/'report.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for _ in range(1080):
        path=OUT/'status.json'
        state=json.loads(path.read_text()) if path.exists() else {}
        if state.get('state')=='complete':
            return
        if state.get('state') in ['failed','report_failed']:
            raise RuntimeError(state)
        if state.get('state')=='evaluation_complete':
            try:
                subprocess.run([sys.executable,'-u','scripts/report_scenebridge_modes_1124.py'],
                               cwd=ROOT,stdin=subprocess.DEVNULL,check=True)
                return
            except Exception:
                state.update(state='report_failed',traceback=traceback.format_exc(),report_pid=os.getpid())
                path.write_text(json.dumps(state,indent=2)+'\n')
                raise
        time.sleep(20)
    raise TimeoutError('Evaluation did not finish within six hours')


if __name__=='__main__':
    main()
