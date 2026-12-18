"""Initial object displacement in a rectified left view, scaled by target size."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scripts.egoair.geometry import Episode, read


def detect(task, image):
    h,s,v = cv2.split(cv2.cvtColor(image,cv2.COLOR_BGR2HSV))
    y,x = np.indices(h.shape)

    def blob(mask, lower=240, upper=18000):
        mask = mask & (x>210) & (x<730) & (y>215) & (y<590)
        clean = cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),'uint8'))
        _,_,stats,centers = cv2.connectedComponentsWithStats(clean)
        candidates = [(a,*centers[i],w,b) for i,(_,_,w,b,a) in enumerate(stats)
                      if i and lower<a<upper and .35<w/b<2.5 and a>.28*w*b]
        if not candidates:
            raise ValueError('landmark missing')
        return np.array(max(candidates)[1:])

    if task=='cola':
        ref = blob((h>=6)&(h<23)&(s>45)&(v>25)&(v<140)&(y<428)&(x>390)&(x<595),1800)
        blue = (h>=105)&(h<=135)&(s>32)&(v>24)&(abs(y-ref[1])<125)
        obj = dict(left=blob(blue&(x<ref[0]-50),65), right=blob(blue&(x>ref[0]+50),65))
    if task=='drawer':
        ref = blob((h>=90)&(h<120)&(s>25)&(v>44)&(v<128)&(x>345)&(x<650),1800,26000)
        obj = dict(left=blob((h>=40)&(h<86)&(s>48)&(v>38)&(x<ref[0]),170,3600))
        obj['right'] = obj['left']
    if task=='cube':
        ref = blob((h>=92)&(h<120)&(s>85)&(v>65),1500)
        obj = dict(right=blob(((h>168)|(h<4))&(s>100)&(v>60)&(x>ref[0]),550,5600))
    if task=='bowl':
        yellow = blob((h>=18)&(h<=36)&(s>70)&(v>95),600,8000)
        ref = blob(((h>164)|(h<6))&(s>34)&(v>95)&(x<yellow[0]-28)&(abs(y-yellow[1])<130),650,7500)
        obj = dict(right=yellow)
    return dict(target=ref,**obj)


def measure(ep,task):
    frames = []
    for i,im in ep.frames(5):
        if not frames:
            first = im.copy()
        frames.append(detect(task,im))
        if i==10:
            break
    marks = {k:np.median([f[k] for f in frames],0) for k in frames[0]}
    ref = marks['target']
    result = {}
    for k,box in marks.items():
        if k!='target':
            delta = (box[:2]-ref[:2])/ref[2:]
            shifts = [(f[k][:2]-f['target'][:2])/f['target'][2:] for f in frames]
            if np.max(np.linalg.norm(shifts-delta,axis=1))>.3:
                raise ValueError('unstable landmark')
            result[k] = delta.tolist()
        cv2.circle(first,tuple(box[:2].round().astype(int)),8,(0,255,255) if k=='target' else (255,0,255),-1)
    return result,cv2.resize(first[200:600,190:750],(168,120))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ['root','manifest','out']:
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    features,issues,tiles = {},{},[]
    for task,names in read(args.manifest).items():
        for name in names:
            try:
                features[name],tile = measure(Episode(args.root/name),task)
            except ValueError as e:
                issues[name] = str(e)
                tile = np.zeros((120,168,3),np.uint8)
            cv2.putText(tile,name[-6:],(4,15),0,.45,(255,255,255),1)
            tiles.append(tile)
    args.out.mkdir(exist_ok=True,parents=True)
    for key,data in [('landmarks',features),('issues',issues)]:
        (args.out/(key+'.json')).write_text(json.dumps(data,indent=2))
    while len(tiles)%8:
        tiles.append(tiles[0]*0)
    cv2.imwrite(str(args.out/'landmarks.jpg'),np.vstack([np.hstack(tiles[i:i+8]) for i in range(0,len(tiles),8)]))
    print(len(features),issues)
