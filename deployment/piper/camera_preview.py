"""Camera-only preview worker. No robot SDK, CAN, inference or motion access."""
import fcntl
import io
import json
from pathlib import Path
import signal
import sys
import threading
import time
from common import ROOT,read_config

def event(kind,**value):print(json.dumps({'event':kind,**value}),flush=True)

def main():
    config=read_config();closing=threading.Event();alive={'at':time.monotonic()};errors=[]
    def reader():
        for line in sys.stdin:
            try:command=json.loads(line).get('action')
            except Exception:closing.set();continue
            if command=='heartbeat':alive['at']=time.monotonic()
            elif command=='stop':closing.set()
        closing.set()
    threading.Thread(target=reader,daemon=True).start()
    signal.signal(signal.SIGTERM,lambda *_:closing.set())
    signal.signal(signal.SIGINT,lambda *_:closing.set())
    workers=[]
    try:
        lock_path=Path(config['hardware_lock'])
        if not lock_path.is_file() or any(p.is_symlink() for p in (lock_path,*lock_path.parents)):
            raise RuntimeError('Original shared hardware lock missing or symlinked')
        with lock_path.open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            from camera_conflicts import owners
            conflicts=owners(config)
            if conflicts:raise RuntimeError('Target camera is occupied; use Prepare or Start Live Preview to review and confirm termination: '+str([x['pid'] for x in conflicts]))
            import numpy as np
            import pyrealsense2 as rs
            from PIL import Image
            output=ROOT/'state/live_previews';output.mkdir(parents=True,exist_ok=True)
            def camera(role,serial):
                pipeline=rs.pipeline();started=False
                try:
                    if closing.is_set():return
                    settings=rs.config();settings.enable_device(serial)
                    settings.enable_stream(rs.stream.color,640,480,rs.format.rgb8,30)
                    pipeline.start(settings);started=True;last_frame=time.monotonic();event('preview_camera_ready',role=role)
                    while not closing.is_set():
                        try:frames=pipeline.wait_for_frames(500)
                        except RuntimeError:
                            if closing.is_set():break
                            if time.monotonic()-last_frame>3:raise
                            continue
                        frame=frames.get_color_frame()
                        if frame:
                            last_frame=time.monotonic()
                            buffer=io.BytesIO();Image.fromarray(np.asanyarray(frame.get_data())).save(buffer,format='JPEG',quality=85)
                            temp=output/(role+'.tmp');temp.write_bytes(buffer.getvalue());temp.replace(output/(role+'.jpg'))
                        closing.wait(.1)
                except Exception as exc:
                    errors.append(f'{role}: {exc}');event('preview_fault',message=errors[-1]);closing.set()
                finally:
                    if started:
                        try:pipeline.stop()
                        except Exception as exc:errors.append(str(exc))
            for role,serial in config['cameras'].items():
                thread=threading.Thread(target=camera,args=(role,serial),daemon=True);thread.start();workers.append(thread)
            try:
                while not closing.wait(.1):
                    if time.monotonic()-alive['at']>config['limits']['heartbeat_timeout_s']:
                        event('preview_stopped',message='Preview stopped: browser heartbeat expired');closing.set()
            finally:
                closing.set()
                # Keep the ownership lock until every camera has closed.
                for thread in workers:thread.join()
            if errors:raise RuntimeError('; '.join(errors))
    except Exception as exc:
        event('preview_fault',message=str(exc));raise
    finally:event('preview_closed')

if __name__=='__main__':main()
