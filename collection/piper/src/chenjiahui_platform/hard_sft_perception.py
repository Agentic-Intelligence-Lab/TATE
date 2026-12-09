"""Camera-thread-independent, causal YOLO adapter; never imports robot drivers."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import queue
import select
import subprocess
import sys
import threading
import time
from .hard_sft_contract import PhaseGate, GLOBAL_PROMPT, perception_for, prompt_for, OVERLAY_SCHEMES, SOFT_BIDIR_SCHEMES


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()


def contained(root, relative):
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Perception paths must be workspace relative')
    resolved = (root/p).resolve(strict=True)
    resolved.relative_to(root)
    return root/p


class DetectorProcess:
    def __init__(self, root, contract, log_dir):
        if contract != perception_for(contract.get('scheme')):
            raise ValueError('Unreviewed perception settings')
        weight = contained(root, contract['weights'])
        if digest(weight) != contract['detector_sha256']:
            raise ValueError('YOLO weight SHA-256 mismatch')
        # Venv executable is an ordinary interpreter symlink; dependency read only.
        python = root/contract['python']
        if not python.is_file(): raise FileNotFoundError(python)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log = (log_dir/'detector.log').open('ab')
        env = dict(os.environ, PYTHONPATH=str(root/'src'), PYTHONDONTWRITEBYTECODE='1',
                   PYTHONNOUSERSITE='1', YOLO_CONFIG_DIR=str(log_dir/'yolo_config'),
                   YOLO_OFFLINE='true', OMP_NUM_THREADS='2')
        self.proc = subprocess.Popen([str(python), '-u', '-m', __name__, '--detector', str(weight)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env)
        try:
            ready = self.read_json(60)
            if ready.get('ready') is not True: raise RuntimeError(ready)
        except BaseException:
            self.close()
            raise

    def read_json(self, timeout):
        if not select.select([self.proc.stdout], [], [], timeout)[0]:
            raise TimeoutError('YOLO worker response timeout')
        line = self.proc.stdout.readline()
        if not line: raise RuntimeError('YOLO worker exited; see detector.log')
        return json.loads(line)

    def predict(self, rgb):
        import numpy as np
        a = np.ascontiguousarray(rgb, dtype=np.uint8)
        if a.shape != (480,640,3): raise ValueError('Head image must be raw 640x480 RGB')
        self.proc.stdin.write(a.tobytes())
        self.proc.stdin.flush()
        result = self.read_json(2)
        return result['objects']

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try: self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill(); self.proc.wait()
        for f in (self.proc.stdin,self.proc.stdout,self.log): f.close()


class PerceivedImages(dict):
    pass


class CameraPerception:
    def __init__(self, detector, contract, log_dir, runtime_prompts=()):
        from .hard_sft_contract import allowed_prompts
        from .prompt_overrides import validate
        original = allowed_prompts(contract["scheme"])
        self.prompt_map = dict(zip(original, validate(runtime_prompts, count=len(original)) if runtime_prompts else original))
        self.detector, self.contract = detector, contract
        if contract['scheme'] in SOFT_BIDIR_SCHEMES:
            from .soft_phase_gate import PhaseGate as SoftPhaseGate
            self.gate = SoftPhaseGate()
        else:
            self.gate = PhaseGate()
        self.queue = queue.Queue(maxsize=4)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.ready_event = threading.Event()
        self.error = None
        self.latest = None
        self.log = (log_dir/'perception.jsonl').open('a')
        self.thread = threading.Thread(target=self.run, name='logistics-yolo-head', daemon=True)
        self.thread.start()

    def submit(self, bundle):
        if 'head' not in bundle.new_cameras: return
        try: self.queue.put_nowait(bundle)
        except queue.Full:
            # Never block camera acquisition/control; skipped indices reset the streak.
            try: self.queue.get_nowait()
            except queue.Empty: pass
            self.queue.put_nowait(bundle)

    def run(self):
        import numpy as np
        import cv2
        try:
            while not self.stop_event.is_set():
                try: b = self.queue.get(timeout=.1)
                except queue.Empty: continue
                head = b.frames['head']
                objects = self.detector.predict(head.image)
                prompt = self.gate.update(head.image_frame_index, objects)
                if self.contract['scheme'] in SOFT_BIDIR_SCHEMES:
                    from .soft_phase_gate import PROMPTS
                    prompt = PROMPTS[prompt]
                elif self.contract['scheme'] in OVERLAY_SCHEMES:
                    prompt = prompt_for(self.contract['scheme'])
                prompt = self.prompt_map[prompt]
                images = PerceivedImages({k: np.array(v.image, copy=True) for k,v in b.frames.items()})
                if self.contract['scheme'] in OVERLAY_SCHEMES:
                    for obj in objects:
                        xy = [int(round(v)) for v in obj['bbox_xyxy']]
                        color = self.contract['parcel_rgb'] if obj['class_id'] == 0 else self.contract['label_rgb']
                        cv2.rectangle(images['head'],tuple(xy[:2]),tuple(xy[2:]),tuple(color),2)
                tag = dict(contract=self.contract, prompt=prompt, head_frame_id=head.image_frame_index,
                           source_event_id=head.source_event_id, capture_ns=head.image_host_monotonic_ns)
                images.perception = tag
                info = {k: v.metadata() for k,v in b.frames.items()}
                with self.lock: self.latest = (images,info,head.image_host_monotonic_ns)
                self.ready_event.set()
                if head.image_frame_index % 30 == 0 or prompt != getattr(self,'last_prompt',None):
                    self.log.write(json.dumps(dict(frame=head.image_frame_index,prompt=prompt,objects=objects,
                        detector_ms_age=(time.monotonic_ns()-head.image_host_monotonic_ns)/1e6))+'\n')
                    self.log.flush()
                self.last_prompt = prompt
        except BaseException as exc:
            self.error = exc
            self.ready_event.set()

    def snapshot(self):
        import numpy as np
        if self.error: raise RuntimeError(f'Perception failed: {self.error}') from self.error
        with self.lock: latest = self.latest
        if latest is None: raise RuntimeError('First processed head frame is not ready')
        images, info, stamp = latest
        if time.monotonic_ns()-stamp > 250_000_000:
            raise RuntimeError('Processed head frame older than 250 ms; refusing stale inference')
        copied = PerceivedImages({k:np.array(v,copy=True) for k,v in images.items()})
        copied.perception = dict(images.perception)
        return copied, info

    def close(self):
        self.stop_event.set()
        self.thread.join(3)
        self.detector.close()
        self.thread.join(3)
        self.log.close()


@contextlib.contextmanager
def install_perception(rise, expected):
    root = Path(os.environ['CHENJIAHUI_ROOT']).resolve(strict=True)
    log_dir = Path(os.environ['CHENJIAHUI_RUNTIME_ARTIFACT_DIR']).resolve(strict=True)
    log_dir.relative_to(root)
    contract = expected['perception']
    detector = DetectorProcess(root,contract,log_dir)
    bridge = CameraPerception(detector,contract,log_dir,expected.get("runtime_prompts", ()))
    original_coordinator, original_build = rise.CameraCoordinator, rise.build_remote_observation
    class PerceptionCoordinator(original_coordinator):
        def __init__(self,*args,**kwargs):
            callback = kwargs.get('on_bundle')
            def on_bundle(bundle):
                if callback: callback(bundle)  # Rollout archive retains original images.
                bridge.submit(bundle)
            kwargs['on_bundle'] = on_bundle
            super().__init__(*args,**kwargs)
        def snapshot(self): return bridge.snapshot()
        def wait_until_ready(self, timeout_s):
            deadline = time.monotonic() + timeout_s
            if not super().wait_until_ready(timeout_s): return False
            if not bridge.ready_event.wait(max(0, deadline-time.monotonic())): return False
            self.raise_if_failed()
            return True
        def raise_if_failed(self):
            super().raise_if_failed()
            if bridge.error: raise RuntimeError(f'YOLO failed: {bridge.error}')
    def build(**kwargs):
        tag = getattr(kwargs['images'],'perception',None)
        if tag is None: raise ValueError('Missing matching per-frame perception result')
        kwargs['prompt'] = tag['prompt']
        observation = original_build(**kwargs)
        observation['logistics_perception'] = tag
        return observation
    rise.CameraCoordinator, rise.build_remote_observation = PerceptionCoordinator, build
    try: yield bridge
    finally:
        rise.CameraCoordinator, rise.build_remote_observation = original_coordinator, original_build
        bridge.close()


def detector_main(weight):
    output = sys.stdout
    sys.stdout = sys.stderr  # Library progress must not corrupt the local pipe protocol.
    import numpy as np
    from ultralytics import YOLO
    model = YOLO(weight)
    if model.names not in ({0:'hard_parcel',1:'shipping_label'}, {0:'soft_parcel',1:'shipping_label'}): raise ValueError(model.names)
    model.predict(np.zeros((480,640,3),dtype=np.uint8),device=0,imgsz=640,conf=.25,iou=.7,half=False,verbose=False)
    output.write(json.dumps({'ready':True})+'\n'); output.flush()
    size = 480*640*3
    while True:
        data = sys.stdin.buffer.read(size)
        if not data: return
        if len(data) != size: raise ValueError('Incomplete RGB frame')
        rgb = np.frombuffer(data,dtype=np.uint8).reshape(480,640,3)
        bgr = np.ascontiguousarray(rgb[:,:,::-1])
        r = model.predict(bgr,device=0,imgsz=640,conf=.25,iou=.7,half=False,verbose=False)[0]
        objects = [dict(class_id=int(c),confidence=float(p),bbox_xyxy=b)
            for b,c,p in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.cls.cpu().tolist(),r.boxes.conf.cpu().tolist())]
        output.write(json.dumps({'objects':objects})+'\n'); output.flush()

if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--detector': raise SystemExit('Internal detector entry only')
    detector_main(sys.argv[2])
