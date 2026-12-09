"""Audit cube_1105 and run restartable GPU extraction under a server supervisor."""
import fcntl
import json
import os
import signal
import subprocess
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import yaml

ROOT = Path('/mnt/data/xule/TATE')
WORK = ROOT / 'outputs/scenebridge_1105/cube'
SOURCE = Path('/mnt/data/xule/Data_TATE_1103/cube_1105')
PY = '/mnt/data/envs/lifego/bin/python'


def write(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    lock = (WORK/'preprocess.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        info = json.loads((SOURCE/'meta/info.json').read_text())
        assert info['total_episodes'] == 200
        audit = []
        for ep in range(200):
            path = SOURCE/f'data/chunk-000/file-{ep:03d}.parquet'
            table = pq.read_table(path)
            state = np.asarray(table['observation.state'].to_pylist())
            assert state.shape == (len(table), 14) and np.isfinite(state).all()
            assert set(table['episode_index'].to_pylist()) == {ep}
            assert np.array_equal(table['frame_index'].to_pylist(), np.arange(len(table)))
            span = float(np.linalg.norm(np.ptp(state[:, 7:13], axis=0)))
            grip = float(np.ptp(state[:, 13]))
            domain = 'real' if span > .1 and grip > 1 else 'ego'
            assert domain == ('real' if ep % 2 == 0 else 'ego'), (ep, span, grip)
            for key in ['head', 'left', 'right']:
                assert (SOURCE/f'videos/observation.images.{key}/chunk-000/file-{ep:03d}.mp4').is_file()
            audit.append(dict(episode=ep, domain=domain, frames=len(table), joint_span=span, gripper_span=grip))
        write(WORK/'pairing.json', dict(pairs=[dict(pair_id=i, real_episode=2*i, ego_episode=2*i+1) for i in range(100)], audit=audit))
        images = []
        for ep in [0, 1, 50, 51, 100, 101, 198, 199]:
            cap = cv2.VideoCapture(str(SOURCE/f'videos/observation.images.head/chunk-000/file-{ep:03d}.mp4'))
            ok, im = cap.read(); cap.release()
            assert ok
            cv2.putText(im, f'cube_1105 {ep} {audit[ep]["domain"]}', (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,0,255), 2)
            images.append(im)
        cv2.imwrite(str(WORK/'initial_audit.jpg'), np.vstack([np.hstack(images[j:j+2]) for j in range(0,8,2)]))
        jobs = []
        for worker in range(4):
            config = yaml.safe_load((ROOT/'outputs/cube_1027/expanded_w0.yaml').read_text())
            config['experiment_id'] = f'w{worker}'
            config['source']['ego_dataset'] = str(SOURCE)
            config['outputs'] = dict(cache_root=str(WORK/'wilor_cache'), experiment_root=str(WORK/'preprocess'))
            path = WORK/f'w{worker}.yaml'; path.write_text(yaml.safe_dump(config))
            cmd = [PY, '-u', '-m', 'preprocess.batch_preprocess', '--config', str(path), '--episodes', ','.join(str(2*i+1) for i in range(worker,100,4)), '--stages', 'wilor,eef']
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(worker % 2), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
            log = (WORK/f'w{worker}.log').open('a')
            process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            log.close()
            jobs.append((process, dict(worker=worker, gpu=worker % 2, pid=process.pid, command=cmd)))
        write(WORK/'jobs.json', [record for _, record in jobs])
        while any(p.poll() is None for p, _ in jobs):
            count = len(list((WORK/'preprocess').glob('*/artifacts/eef/*/episode_*/eef_raw.json')))
            write(WORK/'preprocess_status.json', dict(state='running', expected=100, ready=count, supervisor_pid=os.getpid(), updated_at=time.time(), workers=[dict(record,returncode=p.poll()) for p,record in jobs]))
            time.sleep(15)
        codes = [p.returncode for p,_ in jobs]
        count = len(list((WORK/'preprocess').glob('*/artifacts/eef/*/episode_*/eef_raw.json')))
        assert codes == [0]*4 and count == 100, (codes,count)
        write(WORK/'preprocess_status.json', dict(state='complete', expected=100, ready=count, finished_at=time.time()))
    except Exception:
        write(WORK/'preprocess_status.json', dict(state='failed', traceback=traceback.format_exc(), finished_at=time.time()))
        raise


if __name__ == '__main__':
    main()
