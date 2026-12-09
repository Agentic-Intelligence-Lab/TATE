"""Detached calibration -> independent validation -> nested cotrain export."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_piper_tasks_1122 import BASE,ROOT,read,write

signal.signal(signal.SIGHUP,signal.SIG_IGN)
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
py='/mnt/data/envs/lifego/bin/python'
try:
    for stage,args in [('calibration',['scripts/run_piper_tasks_1122.py','--stage','fit']),('protocol',['scripts/validate_piper_protocol_1122.py']),('independent_validation',['scripts/validate_piper_tasks_1122.py']),('cotrain',['training/build_piper_cotrain_1122.py'])]:
        write(BASE/'overall_status.json',dict(state='running',stage=stage,pid=os.getpid(),updated_at=time.time()))
        with (BASE/f'{stage}.log').open('a') as log:subprocess.run([py,'-u',*args],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,check=True)
    write(BASE/'overall_status.json',dict(state='complete',finished_at=time.time(),datasets=18))
except Exception:
    write(BASE/'overall_status.json',dict(state='failed',traceback=traceback.format_exc(),finished_at=time.time()));raise
