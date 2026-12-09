"""Wait for the detached build and run the training-environment loader checks."""
import json
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path('/mnt/data/xule/TATE')
WORK=ROOT/'outputs/piper_cube_1106'
signal.signal(signal.SIGHUP,signal.SIG_IGN)
deadline=time.time()+6*3600
while time.time()<deadline:
    status=json.loads((WORK/'cotrain_status.json').read_text())
    if status['state']=='failed':raise RuntimeError(status)
    if status['state']=='complete':break
    if status['state']=='built':
        code=subprocess.call([str(ROOT/'thirdparty/openpi/.venv/bin/python'),'-u','scripts/validate_piper_cotrain_loader.py'],cwd=ROOT,start_new_session=True)
        if code:
            status.update(state='loader_failed',returncode=code)
            (WORK/'cotrain_status.json').write_text(json.dumps(status,indent=2))
            raise RuntimeError(status)
        break
    time.sleep(15)
else:raise TimeoutError('Piper cotrain build deadline exceeded')
