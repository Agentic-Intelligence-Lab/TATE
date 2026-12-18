"""Check SLAM conventions by matching observed flow to possible static-scene flow."""
import sys
from pathlib import Path
import cv2
import numpy as np
from scripts.egoair.geometry import Episode


def audit(ep):
    prev = None
    pairs = []
    for i,img in ep.frames(8):
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        if prev is not None and i > 24:
            x = cv2.goodFeaturesToTrack(prev,100,.01,25)
            if x is not None:
                y,ok,err = cv2.calcOpticalFlowPyrLK(prev,gray,x,None)
                mask = ((ok>0)&(err<15)).ravel()
                a,b = x[mask,0],y[mask,0]
                if len(a)>15:
                    pairs.append((i-8,i,a,b))
        prev = gray
    u,v,a,b = zip(*pairs)
    u,v = [np.repeat(ids,list(map(len,a))) for ids in (u,v)]
    rays = np.c_[np.vstack(a),np.ones(len(u))] @ np.linalg.inv(ep.K).T
    y = np.vstack(b)
    print('observed px',np.median(np.linalg.norm(y-np.vstack(a),axis=1)))
    for signs in [(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)]:
        scores = []
        for ms in range(-100,211,10):
            c = ep.cameras(ms*1000,np.diag([*signs,1]))
            r = c[v,:3,:3].transpose(0,2,1)
            q = (r @ c[u,:3,:3] @ rays[...,None])[...,0]
            t = (r @ (c[u,:3,3]-c[v,:3,3])[...,None])[...,0]
            def residual(z):
                return z[:,:2]*400 + z[:,2:] * (ep.K[:2,2]-y)
            h,j = residual(q),residual(t)
            inv = (-np.sum(h*j,1)/(np.sum(j*j,1)+1e-10)).clip(.1,4)
            scores.append((round(float(np.nanmedian(np.linalg.norm(h+inv[:,None]*j,axis=1))),3),ms))
        print(signs,min(scores),'zero',scores[10])


if __name__ == '__main__':
    cv2.setNumThreads(2)
    for path in sys.argv[1:]:
        print(path)
        audit(Episode(Path(path)))
