"""Render selected contact frames in the rectified RGB-left view."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scripts.egoair.geometry import Episode
from scripts.egoair.experiment import sides, source


def preview(ep,z,task):
    grid = source(z,'right',3,task)[2]
    t = (z['timestamp_us']-z['timestamp_us'][0])*1e-6
    times = [grid[20],grid[40],grid[50],grid[60]]
    if len(sides(task))==2:
        times[2:] = source(z,'left',3,task)[2][40:61:20]
    rows = [int(np.argmin(abs(t-time))) for time in times]
    frames = {}
    for i,img in ep.frames(int(z['frame_index'][1])):
        if i not in z['frame_index'][rows]:
            continue
        j = int(np.searchsorted(z['frame_index'],i))
        for k,color in enumerate([(255,185,20),(45,255,90)]):
            if not z['valid'][j,k]:
                continue
            q = z['joints_camera'][j,k] @ ep.K.T
            uv = np.round(q[:,:2]/q[:,2:]).astype(np.int32)
            for first in range(1,21,4):
                cv2.polylines(img,[uv[[0,*range(first,first+4)]]],False,color,3,cv2.LINE_AA)
            for tip in (4,8):
                cv2.circle(img,tuple(uv[tip]),6,(55,35,250),-1)
        thumb = cv2.resize(img,(320,240),interpolation=cv2.INTER_AREA)
        cv2.putText(thumb,f'{task}  {t[j]:.2f}s',(8,20),0,.5,(20,20,20),2,cv2.LINE_AA)
        cv2.putText(thumb,f'{task}  {t[j]:.2f}s',(8,20),0,.5,(255,255,255),1,cv2.LINE_AA)
        frames[j] = thumb
    return np.hstack([frames[j] for j in rows])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('root','manifest','cache','out'):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    tiles = []
    for task,names in json.loads(args.manifest.read_text()).items():
        for name in names:
            path = args.cache/(name+'.npz')
            if path.exists():
                with np.load(path) as z:
                    tiles.append(preview(Episode(args.root/name),z,task))
                break
    if not cv2.imwrite(str(args.out),np.vstack(tiles)):
        raise OSError(args.out)
