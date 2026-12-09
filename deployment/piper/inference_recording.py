"""Continuous head video off the control loop, using existing camera frames."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import threading
import time

class InferenceRecording:
    def __init__(self,source,directory,checkpoint,emit,fps=30):
        self.source=source;self.directory=Path(directory);self.checkpoint=checkpoint
        self.emit=emit;self.fps=fps;self.done=threading.Event();self.thread=None
    def start(self):
        if self.thread is not None:return
        self.thread=threading.Thread(target=self.run,daemon=True,name='head-inference-recording');self.thread.start()
    def request_stop(self):self.done.set()
    def stop(self):
        self.done.set()
        if self.thread is not None:
            self.thread.join(timeout=10)
            if self.thread.is_alive():self.emit('recording_error',message='Head video finalization timed out',directory=str(self.directory))
    def run(self):
        # Imports/codec initialization and all disk work happen in this thread.
        writer=None;frames=missing=0;error=None;started=time.monotonic()
        path=self.directory/'head.mp4';partial=self.directory/'head.partial.mp4'
        metadata={'directory':str(self.directory),'path':str(path),'checkpoint':self.checkpoint,
                  'fps':self.fps,'started_at':datetime.now(timezone.utc).isoformat()}
        try:
            import cv2
            import numpy as np
            self.directory.mkdir(parents=True,exist_ok=True)
            writer=cv2.VideoWriter(str(partial),cv2.VideoWriter_fourcc(*'mp4v'),self.fps,(640,480))
            if not writer.isOpened():raise RuntimeError('Cannot open head video writer')
            self.emit('recording_started',**metadata)
            while not self.done.is_set():
                value=self.source()
                if value is not None and 0<=time.monotonic()-value[1]<=.5:
                    image=cv2.cvtColor(value[0],cv2.COLOR_RGB2BGR)
                    if image.shape!=(480,640,3):raise ValueError('Head frame must be 640x480 RGB')
                else:
                    missing+=1;image=np.zeros((480,640,3),np.uint8)
                    cv2.putText(image,'HEAD unavailable',(24,50),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
                writer.write(image);frames+=1
                self.done.wait(max(0,started+frames/self.fps-time.monotonic()))
        except Exception as exc:error=str(exc)
        finally:
            if writer is not None:
                try:writer.release()
                except Exception as exc:error=error or str(exc)
            try:
                if frames and partial.is_file():os.replace(partial,path)
                else:
                    partial.unlink(missing_ok=True)
                    error=error or 'No head video frames recorded'
                metadata.update(frames=frames,missing_frames=missing,duration_s=time.monotonic()-started,
                                ended_at=datetime.now(timezone.utc).isoformat(),error=error)
                (self.directory/'head.json').write_text(json.dumps(metadata,indent=2))
            except Exception as exc:error=metadata['error']=str(exc)
            self.emit('recording_error' if error else 'recording_saved',**metadata,
                      message=error or 'Head video and session log saved')
