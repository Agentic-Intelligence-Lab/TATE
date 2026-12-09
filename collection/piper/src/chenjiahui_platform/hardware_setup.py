"""Local hardware identity workbench. Never opens a CAN socket or sends robot commands."""
from __future__ import annotations
import argparse
import copy
import datetime as dt
import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

ROLES = ('left', 'right')
CAMERA_ROLES = ('head', 'left_wrist', 'right_wrist', 'front_view')

def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def read(p, default=''):
    try:
        return Path(p).read_text().strip()
    except OSError:
        return default

def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp-' + secrets.token_hex(4))
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    os.replace(temp, path)

def can_inventory(base=Path('/sys/class/net')):
    rows = []
    for p in sorted(base.glob('can*')):
        q = (p / 'device').resolve()
        for a in [q, *q.parents]:
            if (a / 'idVendor').exists():
                rows.append({'interface': p.name, 'serial': read(a/'serial'),
                    'usb_path': a.name, 'state': read(p/'operstate'),
                    'rx_packets': int(read(p/'statistics/rx_packets', '0')),
                    'tx_packets': int(read(p/'statistics/tx_packets', '0')),
                    'rx_errors': int(read(p/'statistics/rx_errors', '0'))})
                break
    return rows

def by_serial(rows):
    result = {}
    for row in rows:
        serial = row.get('serial', '')
        if not re.fullmatch(r'[A-Za-z0-9]{6,64}', serial) or serial in result:
            raise ValueError('设备序列号缺失或重复，无法可靠识别')
        result[serial] = row
    return result

class Identification:
    """Require an isolated disappearance for >= 1 s and the exact identity's return."""
    def __init__(self, role, rows, now):
        if role not in ROLES:
            raise ValueError('不支持的机械臂角色')
        baseline = by_serial(rows)
        if len(baseline) < 2:
            raise ValueError('请先接好两只 CAN 适配器，再开始识别')
        self.role, self.baseline = role, set(baseline)
        self.started, self.last_seen = now, now
        self.state, self.candidate, self.missing_since = 'disconnect', None, None
        self.returned_since = None
        self.reason = ''

    def update(self, rows, now):
        if self.state in ('invalid', 'expired'):
            return
        if now - self.started > 180:
            self.state, self.reason = 'expired', '识别已超时，请重新开始'
            return
        current = set(by_serial(rows))
        missing = self.baseline - current
        if current - self.baseline or len(missing) > 1:
            self.state, self.reason = 'invalid', '多只设备同时变化，无法判断。请全部接回后重试，只拔目标适配器的 USB。'
            return
        if self.state == 'disconnect':
            if len(missing) == 1:
                candidate = next(iter(missing))
                if self.candidate and candidate != self.candidate:
                    self.state, self.reason = 'invalid', '本次有不同设备断开，请重新开始'
                    return
                self.candidate = candidate
                if self.missing_since is None:
                    self.missing_since = now
                if now - self.missing_since >= 1:
                    self.state = 'reconnect'
            else:
                self.missing_since = None
        elif self.state in ('reconnect', 'ready'):
            if missing and missing != {self.candidate}:
                self.state, self.reason = 'invalid', '另一只适配器也发生了变化，请重新开始'
            elif self.candidate in current:
                if self.returned_since is None:
                    self.returned_since = now
                if now - self.returned_since >= 1:
                    self.state = 'ready'
            else:
                self.state, self.returned_since = 'reconnect', None

    def public(self):
        return {'role': self.role, 'state': self.state, 'candidate': self.candidate,
                'reason': self.reason, 'remaining': max(0, int(180-(time.monotonic()-self.started)))}

def resolve_mapping(mapping, rows):
    devices = by_serial(rows)
    arms = mapping.get('arms', {})
    if set(arms) != set(ROLES):
        raise ValueError('请分别完成左臂和右臂的现场确认')
    serials = [arms[r]['serial'] for r in ROLES]
    if len(set(serials)) != 2:
        raise ValueError('左右臂不能使用同一个适配器')
    if any(s not in devices for s in serials):
        raise ValueError('已确认的适配器不在线，请接回后再保存')
    return {r: dict(devices[arms[r]['serial']], role=r) for r in ROLES}

class Workbench:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.profile_path = self.root/'profiles/robots/piper_dual_arm_4cam.json'
        self.profile = json.loads(self.profile_path.read_text())
        self.profile_hash = hashlib.sha256(self.profile_path.read_bytes()).hexdigest()
        self.directory = self.root/'state/hardware_setup'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.run_id = dt.datetime.now().strftime('%Y%m%d_%H%M%S_')+secrets.token_hex(3)
        self.run = self.root/'runs/hardware_setup'/self.run_id
        self.run.mkdir(parents=True)
        atomic(self.run/'resolved_config.json', {'profile': self.profile, 'profile_sha256': self.profile_hash,
            'mode': 'identity_only', 'can_transmit': False, 'started_at': utc(), 'hostname':socket.gethostname()})
        self.mapping = json.loads((self.directory/'confirmed_mapping.json').read_text()) if (self.directory/'confirmed_mapping.json').exists() else {'arms':{}, 'cameras':{}}
        self.mutex = threading.RLock()
        self.wizard = None
        self.handles = []
        self.can = []
        self.cameras, self.camera_error = [], ''
        self.previewing = False
        self.capture_thread = None
        self.preview_result = None
        self.scan_error = ''
        self.events = []
        self.stop = threading.Event()
        self.camera_refresh = 0
        self.worker = threading.Thread(target=self.monitor, daemon=True)
        self.worker.start()

    def event(self, text):
        row = {'at': utc(), 'text': text}
        self.events = (self.events+[row])[-25:]
        with (self.run/'events.jsonl').open('a') as f:
            f.write(json.dumps(row, ensure_ascii=False)+'\n')

    def acquire(self):
        # Same shared hardware locks as the existing collection/inference runtime.
        if self.handles:
            raise ValueError('当前识别或相机测试还未结束')
        try:
            for path in (self.root/'state/locks/piper_real_robot_global.lock', Path('/tmp/rise_pi05base_piper_3cam.lock')):
                path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(path, os.O_CREAT|os.O_RDWR|os.O_CLOEXEC|os.O_NOFOLLOW, 0o600)
                f = os.fdopen(fd, 'r+')
                self.handles.append(f)
                fcntl.flock(f.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)
        except Exception:
            self.release()
            raise ValueError('采集或控制程序正在占用设备，请先在原页面停止并释放设备')

    def release(self):
        for f in reversed(self.handles):
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            f.close()
        self.handles = []

    def monitor(self):
        previous = None
        while not self.stop.is_set():
            try:
                rows = can_inventory()
                identities = {r['serial'] for r in rows}
                with self.mutex:
                    self.can = rows
                    self.scan_error = ''
                    if previous is not None and identities != previous:
                        for s in previous-identities: self.event('USB 已断开：'+s)
                        for s in identities-previous: self.event('USB 已接入：'+s)
                    previous = identities
                    if self.wizard:
                        self.wizard.update(rows, time.monotonic())
                        if self.wizard.state in ('expired','invalid') and self.handles:
                            self.release()
                    scan_cam = not self.previewing and not self.wizard and time.monotonic()-self.camera_refresh > 8
                    if scan_cam: self.camera_refresh = time.monotonic()
                if scan_cam:
                    try:
                        import pyrealsense2 as rs
                        cams = []
                        for d in rs.context().query_devices():
                            cams.append({'serial':d.get_info(rs.camera_info.serial_number),
                                         'name':d.get_info(rs.camera_info.name),
                                         'usb':d.get_info(rs.camera_info.usb_type_descriptor)})
                        with self.mutex: self.cameras, self.camera_error = cams, ''
                    except Exception as e:
                        with self.mutex: self.camera_error = str(e)
            except Exception as e:
                with self.mutex: self.scan_error = str(e)
            self.stop.wait(.5)

    def state(self):
        with self.mutex:
            from .can_binding import resolve_can
            try:
                active_binding = resolve_can(self.root, self.profile['can_roles'])
            except Exception as error:
                active_binding = {'mode':'error','error':str(error)}
            expected = self.profile['can_usb_addresses']
            rows = [dict(r,registered_role=next((role for role,s in expected.items() if s==r['serial']),None)) for r in self.can]
            return copy.deepcopy({'host':socket.gethostname(),'at':utc(),'can':rows,'cameras':self.cameras,
                'camera_error':self.camera_error,'scan_error':self.scan_error,
                'registered_cameras':self.profile['cameras'], 'registered_can':expected,
                'default_can':self.profile['can_roles'], 'mapping':self.mapping,
                'wizard':self.wizard.public() if self.wizard else None,
                'previewing':self.previewing,'preview':self.preview_result,
                'events':self.events[-8:],'run_id':self.run_id,
                'active_can_binding':active_binding, 'production_config_modified':active_binding['mode'] != 'profile_default'})

    def start(self, role):
        with self.mutex:
            if self.wizard or self.previewing: raise ValueError('请先结束当前操作')
            wizard = Identification(role, can_inventory(), time.monotonic())
            self.acquire()
            self.wizard = wizard
            self.event(('左' if role=='left' else '右')+'从臂识别开始')

    def cancel(self):
        with self.mutex:
            if self.previewing: raise ValueError('相机短时预览正在结束，请稍候')
            self.wizard = None
            self.release()

    def confirm(self):
        with self.mutex:
            w = self.wizard
            if not w: raise ValueError('没有进行中的识别')
            w.update(can_inventory(), time.monotonic())
            if w.state != 'ready': raise ValueError('请完成单设备断开与重新接入')
            other = 'right' if w.role=='left' else 'left'
            if self.mapping['arms'].get(other,{}).get('serial') == w.candidate:
                raise ValueError('这只适配器已登记为另一侧；请先清除之前的确认，再重新核对')
            self.mapping['arms'][w.role] = {'serial':w.candidate,'confirmed_at':utc(),'method':'single_usb_disconnect_reconnect'}
            self.mapping.update(profile_sha256=self.profile_hash, production_applied=False)
            atomic(self.directory/'confirmed_mapping.json',self.mapping)
            self.event(('左' if w.role=='left' else '右')+'从臂已现场确认：'+w.candidate)
            self.wizard = None
            self.release()

    def clear(self, role):
        with self.mutex:
            if self.wizard or self.previewing: raise ValueError('请先结束当前操作')
            if role not in ROLES: raise ValueError('角色错误')
            self.mapping['arms'].pop(role,None)
            atomic(self.directory/'confirmed_mapping.json',self.mapping)

    def confirm_camera(self, role, serial):
        with self.mutex:
            if self.previewing or self.wizard: raise ValueError('请先结束当前操作')
            if role not in CAMERA_ROLES: raise ValueError('相机角色错误')
            if serial not in {c['serial'] for c in self.cameras}: raise ValueError('相机不在线')
            if not self.preview_result or self.preview_result.get('serial')!=serial or not self.preview_result.get('ok'):
                raise ValueError('请先查看这台相机的本次画面')
            if any(v.get('serial')==serial for k,v in self.mapping.get('cameras',{}).items() if k!=role):
                raise ValueError('该相机已确认给另一视角，请选择正确的相机')
            self.mapping.setdefault('cameras',{})[role]={'serial':serial,'confirmed_at':utc(),'method':'operator_view_confirmation'}
            atomic(self.directory/'confirmed_mapping.json',self.mapping)
            self.event('相机视角已确认：'+role+' → '+serial)

    def clear_camera(self, role):
        with self.mutex:
            if self.previewing or self.wizard: raise ValueError('请先结束当前操作')
            if role not in CAMERA_ROLES: raise ValueError('相机角色错误')
            self.mapping.setdefault('cameras',{}).pop(role,None)
            atomic(self.directory/'confirmed_mapping.json',self.mapping)

    def capture(self, serial):
        with self.mutex:
            if self.wizard or self.previewing: raise ValueError('请先结束当前操作')
            if serial not in {c['serial'] for c in self.cameras}: raise ValueError('相机不在线')
            self.acquire()
            devices = [str(p) for p in Path('/dev').glob('video*')]
            try:
                if devices:
                    busy = subprocess.run(['fuser',*devices],capture_output=True,timeout=3)
                    if busy.returncode==0:
                        raise ValueError('相机正被其他进程使用，请先结束原预览或采集')
            except Exception:
                self.release()
                raise
            self.previewing = True
            self.preview_result = None
            atomic(self.run/'camera_request.json',{'serial':serial,'width':640,'height':480,'fps':15,'at':utc(),'profile_sha256':self.profile_hash})
            self.capture_thread=threading.Thread(target=self.capture_worker,args=(serial,),daemon=True)
            self.capture_thread.start()

    def capture_worker(self,serial):
        try:
            output = self.run/(serial+'.jpg')
            proc = subprocess.run([sys.executable,'-m','chenjiahui_platform.hardware_setup','--root',str(self.root),
                '--capture',serial,'--output',str(output)],capture_output=True,text=True,timeout=14)
            if proc.returncode:
                raise ValueError((proc.stderr or proc.stdout or '相机采集失败')[-1200:])
            result=json.loads(proc.stdout.strip().splitlines()[-1])
            if not result.get('ok') or not output.exists(): raise ValueError('未收到相机画面')
            with self.mutex:
                self.preview_result=dict(result,filename=output.name,version=time.time_ns())
        except Exception as e:
            with self.mutex: self.preview_result={'ok':False,'serial':serial,'error':str(e)}
        finally:
            with self.mutex:
                self.previewing=False
                self.release()

    def save(self):
        with self.mutex:
            if self.wizard or self.previewing: raise ValueError('请先结束当前操作')
            resolved=resolve_mapping(self.mapping,can_inventory())
            if hashlib.sha256(self.profile_path.read_bytes()).hexdigest()!=self.profile_hash:
                raise ValueError('原配置已被其他程序修改，请重启本页面服务后重新审核')
            self.acquire()
            try:
                report={'schema_version':1,'saved_at':utc(),'hostname':socket.gethostname(),
                    'mapping':self.mapping,'resolved_can':resolved,'registered_can':self.profile['can_usb_addresses'],
                    'registered_cameras':self.profile['cameras'],'production_applied':False,
                    'note':'本次只保存核验草稿，不改动已生效的运行绑定，未启用CAN或执行动作。'}
                atomic(self.directory/'resolved_mapping.json',report)
                atomic(self.run/'resolved_mapping.json',report)
                self.event('已保存核验草稿；现有运行绑定保持不变')
                return report
            finally: self.release()

def capture_one(serial,output):
    import cv2
    import numpy as np
    import pyrealsense2 as rs
    if not re.fullmatch(r'\d{8,20}',serial): raise ValueError('Invalid serial')
    p=rs.pipeline(); cfg=rs.config()
    cfg.enable_device(serial); cfg.enable_stream(rs.stream.color,640,480,rs.format.rgb8,15)
    started=False
    try:
        p.start(cfg); started=True
        start=time.monotonic(); frame=None; count=0; first=None; last=None
        while time.monotonic()-start<5:
            fs=p.wait_for_frames(2000); color=fs.get_color_frame()
            if color:
                count+=1; frame=color
                first=first or time.monotonic(); last=time.monotonic()
        if frame is None: raise ValueError('未收到画面')
        if not cv2.imwrite(str(output),cv2.cvtColor(np.asanyarray(frame.get_data()),cv2.COLOR_RGB2BGR)):
            raise ValueError('保存画面失败')
        print(json.dumps({'ok':True,'serial':serial,'frames':count,'fps':round((count-1)/(last-first),1) if count>1 else 0,'captured_at':utc()}))
    finally:
        if started: p.stop()

class Server(ThreadingHTTPServer):
    daemon_threads=True
    allow_reuse_address=True
    def __init__(self,address,bench):
        self.bench=bench; self.token=secrets.token_urlsafe(32)
        super().__init__(address,Handler)

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def setup(self):
        super().setup(); self.connection.settimeout(15)
    def trusted(self):
        return self.headers.get('Host') in {f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}
    def reply(self,data,status=200,mime='application/json; charset=utf-8',extra=None):
        if not isinstance(data,bytes): data=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status)
        for k,v in {'Content-Type':mime,'Content-Length':str(len(data)),'Cache-Control':'no-store',
            'X-Content-Type-Options':'nosniff','Content-Security-Policy':"default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",**(extra or {})}.items():
            self.send_header(k,v)
        self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        if not self.trusted(): return self.reply({'error':'Invalid Host'},403)
        path=urlsplit(self.path).path
        if path=='/api/state': return self.reply(dict(self.server.bench.state(),token=self.server.token))
        if path=='/api/export':
            p=self.server.bench.directory/'resolved_mapping.json'
            if not p.exists(): return self.reply({'error':'请先保存核验结果'},404)
            if json.loads(p.read_text()).get('mapping')!=self.server.bench.mapping:
                return self.reply({'error':'映射已更新，请重新保存核验结果'},409)
            return self.reply(p.read_bytes(),extra={'Content-Disposition':'attachment; filename="piper-hardware-mapping.json"'})
        if re.fullmatch(r'/snapshots/\d{8,20}\.jpg',path):
            p=self.server.bench.run/path.rsplit('/',1)[-1]
            if p.exists(): return self.reply(p.read_bytes(),mime='image/jpeg')
            return self.reply({'error':'No snapshot'},404)
        files={'/':'index.html','/app.js':'app.js','/style.css':'style.css'}
        if path in files:
            p=Path(__file__).with_name('hardware_setup_web')/files[path]
            mime={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8'}[p.suffix]
            return self.reply(p.read_bytes(),mime=mime)
        self.reply({'error':'Not found'},404)
    def do_POST(self):
        origin=self.headers.get('Origin')
        if not self.trusted() or self.headers.get('X-Setup-Token')!=self.server.token or (origin and origin not in {f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'}):
            return self.reply({'error':'请求来源无效，请刷新页面'},403)
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<4096: raise ValueError('请求长度错误')
            data=json.loads(self.rfile.read(length)); b=self.server.bench
            path=urlsplit(self.path).path
            if path=='/api/identify': b.start(data.get('role'))
            elif path=='/api/cancel': b.cancel()
            elif path=='/api/confirm': b.confirm()
            elif path=='/api/clear': b.clear(data.get('role'))
            elif path=='/api/preview': b.capture(data.get('serial'))
            elif path=='/api/camera-confirm': b.confirm_camera(data.get('role'),data.get('serial'))
            elif path=='/api/camera-clear': b.clear_camera(data.get('role'))
            elif path=='/api/save': return self.reply({'ok':True,'report':b.save()})
            else: return self.reply({'error':'Not found'},404)
            self.reply({'ok':True})
        except (ValueError,KeyError,TypeError) as e: self.reply({'error':str(e)},409)
        except Exception as e: self.reply({'error':str(e)},500)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument('--port',type=int,default=8876)
    parser.add_argument('--capture'); parser.add_argument('--output'); parser.add_argument('--resolve',action='store_true')
    args=parser.parse_args(); root=Path(args.root).resolve()
    if args.capture:
        output=Path(args.output).resolve()
        if not output.is_relative_to(root/'runs/hardware_setup'): raise ValueError('Output outside workspace')
        return capture_one(args.capture,output)
    if args.resolve:
        mapping=json.loads((root/'state/hardware_setup/confirmed_mapping.json').read_text())
        resolved=resolve_mapping(mapping,can_inventory())
        for role,row in resolved.items():
            for key,value in [(f'PIPER_{role.upper()}_CAN_NAME',row['interface']),(f'{role.upper()}_CAN_NAME',row['interface']),(f'PIPER_{role.upper()}_CAN_USB_ADDRESS',row['serial'])]:
                print('export '+key+'='+shlex.quote(value))
        return
    b=Workbench(root); server=Server(('127.0.0.1',args.port),b)
    def shutdown(*_):
        threading.Thread(target=server.shutdown,daemon=True).start()
    signal.signal(signal.SIGTERM,shutdown); signal.signal(signal.SIGINT,shutdown)
    print(f'Piper hardware setup: http://127.0.0.1:{args.port}',flush=True)
    try: server.serve_forever()
    finally:
        b.stop.set(); b.worker.join(timeout=3)
        if b.capture_thread: b.capture_thread.join(timeout=16)
        b.release(); server.server_close()

if __name__=='__main__': main()
