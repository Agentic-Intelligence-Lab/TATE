"""Identify target-camera owners; terminate only a UI-confirmed process snapshot."""
import argparse
import json
import os
from pathlib import Path
import signal
import time
from common import read_config

def open_pidfd(pid):
    if hasattr(os,'pidfd_open'):return os.pidfd_open(pid)
    # Some Conda Python builds omit pidfd bindings although Linux/glibc support them.
    import ctypes
    libc=ctypes.CDLL(None,use_errno=True)
    function=libc.pidfd_open
    function.argtypes=[ctypes.c_int,ctypes.c_uint];function.restype=ctypes.c_int
    fd=function(pid,0)
    if fd<0:
        error=ctypes.get_errno();raise OSError(error,os.strerror(error))
    return fd

def send_pidfd(fd,sig):
    if hasattr(signal,'pidfd_send_signal'):return signal.pidfd_send_signal(fd,sig)
    import ctypes
    libc=ctypes.CDLL(None,use_errno=True)
    function=libc.pidfd_send_signal
    function.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_uint]
    function.restype=ctypes.c_int
    if function(fd,sig,None,0)<0:
        error=ctypes.get_errno();raise OSError(error,os.strerror(error))

def camera_nodes(config):
    import pyrealsense2 as rs
    usb=[]
    for dev in rs.context().query_devices():
        if dev.get_info(rs.camera_info.serial_number) not in config['cameras'].values():continue
        port=Path(dev.get_info(rs.camera_info.physical_port)).resolve()
        parent=next((p for p in (port,*port.parents) if (p/'idVendor').is_file()),None)
        if parent is None:raise RuntimeError('Cannot safely identify target-camera USB path')
        usb.append(parent)
    nodes=set()
    for node in Path('/sys/class/video4linux').glob('video*'):
        device=(node/'device').resolve()
        if any(parent in device.parents or parent==device for parent in usb):nodes.add('/dev/'+node.name)
    return nodes

def process_record(pid,nodes):
    p=Path('/proc')/str(pid)
    try:
        stat=p.joinpath('stat').read_text();start=stat[stat.rfind(')')+2:].split()[19]
        command=p.joinpath('cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace').strip()
        held=[]
        for fd in (p/'fd').iterdir():
            try:value=str(fd.readlink())
            except OSError:continue
            if value in nodes:held.append(value)
        if not held:return None
        return {'pid':int(pid),'start_ticks':start,'command':command,'devices':sorted(set(held)),
                'uid':p.stat().st_uid,'killable':p.stat().st_uid==os.getuid() and int(pid)>1}
    except (FileNotFoundError,ProcessLookupError,PermissionError):return None

def owners(config,exclude=()):
    nodes=camera_nodes(config);result=[]
    excluded={os.getpid(),*map(int,exclude)}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name) in excluded:continue
        record=process_record(p.name,nodes)
        if record:result.append(record)
    return result

def terminate_confirmed(config,records):
    nodes=camera_nodes(config);terminated=[]
    for saved in records:
        now=process_record(saved['pid'],nodes)
        if now is None:continue
        if (now['start_ticks']!=saved['start_ticks'] or now['command']!=saved['command']
            or now['devices']!=saved['devices']):
            raise RuntimeError('Camera owner changed; review a new confirmation dialog')
        if not now['killable']:raise RuntimeError('Cannot terminate a camera owner belonging to another account')
        # A pidfd keeps the signal bound to this process even if its PID is reused.
        fd=open_pidfd(now['pid'])
        try:
            fresh=process_record(now['pid'],nodes)
            if fresh is None:continue
            if any(fresh[k]!=saved[k] for k in ('start_ticks','command','devices')):raise RuntimeError('Process identity or ownership changed')
            send_pidfd(fd,signal.SIGTERM)
            end=time.monotonic()+2
            while time.monotonic()<end:
                if process_record(now['pid'],nodes) is None:break
                time.sleep(.05)
            else:
                if process_record(now['pid'],nodes) is not None:send_pidfd(fd,signal.SIGKILL)
            terminated.append(now['pid'])
        except ProcessLookupError:pass
        finally:os.close(fd)
    return {'terminated':terminated}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--exclude',nargs='*',type=int,default=[])
    parser.add_argument('--terminate',action='store_true');args=parser.parse_args()
    config=read_config()
    if args.terminate:
        import sys
        print(json.dumps(terminate_confirmed(config,json.load(sys.stdin))))
    else:print(json.dumps({'owners':owners(config,args.exclude)}))
if __name__=='__main__':main()
