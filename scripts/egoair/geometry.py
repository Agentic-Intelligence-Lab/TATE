"""EgoAir RGB-left pinhole view and timestamped camera poses. Units are m and us."""
import json
import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def read(path):
    return json.loads(path.read_text())


def camera_poses(t, pose, good, queries, extrinsic):
    if len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("invalid SLAM clock")
    good = good & np.isfinite(pose).all(1) & (abs(np.linalg.norm(pose[:, 3:], axis=1)-1) < .01)
    t, pose = t[good], pose[good]
    if len(t) < 2:
        raise ValueError("no tracked poses")
    i = np.searchsorted(t, queries).clip(1, len(t)-1)
    valid = (queries >= t[0]) & (queries <= t[-1]) & (t[i]-t[i-1] <= 10000)
    out = np.full((len(queries), 4, 4), np.nan)
    if valid.any():
        q = queries[valid]
        out[valid] = np.eye(4)
        out[valid, :3, :3] = Slerp(t, Rotation.from_quat(pose[:, 3:]))(q).as_matrix()
        out[valid, :3, 3] = np.stack([np.interp(q, t, x) for x in pose[:, :3].T], 1)
    return out @ extrinsic


class Episode:
    def __init__(self, root):
        self.root = root
        meta = read(root/'metadata.json')
        stream = meta['streams']['rgb_left']
        data = root/'data/states.hdf5'
        if not meta['integrity']['episode_complete'] or data.stat().st_size != meta['files']['hdf5']['size_bytes']:
            raise ValueError("incomplete capture or upload")
        self.files = []
        for seg in stream['segments']:
            path = root/'videos/rgb_left'/f"{seg['file_id']:04d}.h264"
            if path.stat().st_size != seg['size_bytes']:
                raise ValueError("incomplete video")
            self.files.append((path, seg['frame_count']))
        with h5py.File(data) as f:
            self.rgb = f['rgb_left/timestamp_us'][:].astype(np.int64)
            self.t = f['slam/timestamp_us'][:].astype(np.int64)
            self.pose = f['slam/pose'][:]
            self.good = (f['slam/tracking_status'][:] == 2) & (f['slam/confidence'][:] > 0)
            self.status = f['rgb_left/status'][:]
        if len(self.rgb) != stream['frame_count'] or sum(n for _, n in self.files) != len(self.rgb) or np.any(np.diff(self.rgb)<=0):
            raise ValueError("inconsistent RGB timeline")
        c = read(root/'calibration/rgb_left.json')['cameras']['rgb_left']['pdcm']
        a, d, e = c['intrinsics'], c['distortion'], c['extrinsics']
        self.ext = np.eye(4)
        self.ext[:3,:3], self.ext[:3,3] = e['R'], e['T']
        k = np.array([[a['fx'],0,a['cx']],[0,a['fy'],a['cy']],[0,0,1.]])
        self.size = (stream['width'],stream['height'])
        if self.size != (c['resolution']['width'],c['resolution']['height']):
            raise ValueError("calibration resolution mismatch")
        self.K = np.array([[400.,0,480],[0,400.,360],[0,0,1.]])
        self.maps = cv2.initUndistortRectifyMap(k,np.array([d[x] for x in ('k1','k2','p1','p2','k3')]),
                                               None,self.K,(960,720),cv2.CV_32FC1)

    def cameras(self, offset_us=0, axes=np.eye(4)):
        out = camera_poses(self.t,self.pose,self.good,self.rgb+offset_us,axes @ self.ext)
        out[self.status != 0] = np.nan
        return out

    def frames(self, stride):
        i = 0
        for path, count in self.files:
            cap = cv2.VideoCapture(str(path))
            try:
                for _ in range(count):
                    if not cap.grab():
                        raise ValueError(f"truncated video at {i}")
                    if i % stride == 0:
                        ok, img = cap.retrieve()
                        if not ok or img.shape[1::-1] != self.size:
                            raise ValueError("invalid decoded frame")
                        yield i, cv2.remap(img,*self.maps,cv2.INTER_LINEAR)
                    i += 1
                if cap.grab():
                    raise ValueError("extra frames")
            finally:
                cap.release()
