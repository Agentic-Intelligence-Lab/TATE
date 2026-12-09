"""Image-only, task-specific reference-scale scene features across cameras."""
import cv2
import numpy as np


def region(mask,rect):
    height,width=mask.shape;x0,y0,x1,y1=rect
    out=np.zeros_like(mask,np.uint8)
    out[int(y0*height):int(y1*height),int(x0*width):int(x1*width)]=mask[int(y0*height):int(y1*height),int(x0*width):int(x1*width)]
    return out


def largest(mask,minimum=100):
    mask=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask,8)
    ids=[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=minimum]
    if not ids:raise ValueError('No qualifying color component')
    i=max(ids,key=lambda j:stats[j,cv2.CC_STAT_AREA])
    return dict(uv=centers[i].tolist(),bbox=stats[i,:4].astype(float).tolist(),area=int(stats[i,4])),(labels==i).astype(np.uint8)


def union(mask,minimum=100):
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    ids=[i for i in range(1,n) if stats[i,4]>=25]
    ys,xs=np.where(np.isin(labels,ids))
    if len(xs)<minimum:raise ValueError('Missing can color area')
    return dict(uv=[float(xs.mean()),float(ys.mean())],bbox=[float(xs.min()),float(ys.min()),float(np.ptp(xs)+1),float(np.ptp(ys)+1)],area=len(xs))


def rack_base(mask):
    whole,component=largest(mask,500)
    x,y,w,h=whole['bbox'];component[:int(y+.55*h)]=0
    extents=[]
    for yy in range(component.shape[0]):
        xs=np.flatnonzero(component[yy])
        if len(xs)>3:extents.append((yy,int(xs.min()),int(xs.max()),int(np.ptp(xs)+1)))
    maximum=max(r[3] for r in extents)
    rows=[r for r in extents if r[3]>=.55*maximum]
    yy=np.array([r[0] for r in rows]);cx=float(np.median([(r[1]+r[2])/2 for r in rows]));cy=float((yy.min()+yy.max())/2)
    # Recover the ellipse height from the central band width threshold.
    height=float((np.ptp(yy)+1)/np.sqrt(1-.55**2))
    if maximum<30 or height<12:raise ValueError('Unstable rack-base ellipse')
    return dict(uv=[cx,cy],bbox=[cx-maximum/2,cy-height/2,float(maximum),height],area=int(component.sum()),definition='rack base ellipse estimated from wide rows in lower 45% of wood component')


def detect(task,im):
    h,s,v=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2HSV))
    if task=='drawer':
        target,_=largest(region(((h>=65)&(h<=115)&(s>35)&(v>20)&(v<210)).astype(np.uint8),(.30,.15,.78,.85)),700)
        obj,_=largest(region(((h>=35)&(h<=85)&(s>65)&(v>25)).astype(np.uint8),(.08,.25,.42,.90)),150)
        return dict(target=target,left=obj,right=obj)
    if task in ['bowl','bowl_1118']:
        target,_=largest(region((((h>160)|(h<8))&(s>25)&(v>45)).astype(np.uint8),(.10,.25,.65,.86)),150)
        obj,_=largest(region(((h>=18)&(h<=40)&(s>65)&(v>40)).astype(np.uint8),(.20,.20,.92,.90)),150)
        return dict(target=target,right=obj)
    wood=region(((h>=5)&(h<=38)&(s>45)&(v>30)).astype(np.uint8),(.10,.04,.65,.90))
    if task=='hanging':
        target=rack_base(wood)
        obj,_=largest(region(((h>=110)&(h<=175)&(s>20)&(v>20)&(v<230)).astype(np.uint8),(.34,.20,.93,.90)),150)
        x,y,w,hh=obj['bbox'];obj['centroid_uv']=obj['uv'];obj['uv']=[x+w/2,y+hh]
        obj['definition']='cup bottom-center anchor to reduce height parallax'
        return dict(target=target,right=obj)
    target,_=largest(region(wood,(.28,.25,.72,.88)),600)
    blue=region(((h>=88)&(h<=132)&(s>65)&(v>30)).astype(np.uint8),(.08,.20,.95,.82))
    center=int(target['uv'][0]);left=blue.copy();left[:,center:]=0;right=blue.copy();right[:,:center]=0
    result=dict(target=target)
    for side,mask in [('left',left),('right',right)]:
        obj=union(mask,150);x,y,w,hh=obj['bbox'];obj['centroid_uv']=obj['uv'];obj['uv']=[x+w/2,y+hh]
        obj['definition']='can bottom-center anchor; arm role by image side'
        result[side]=obj
    return result


def scene(video,task):
    cap=cv2.VideoCapture(str(video));frames=[];preview=None
    try:
        for k in [0,5,10]:
            cap.set(cv2.CAP_PROP_POS_FRAMES,k);ok,im=cap.read()
            if not ok:raise ValueError(f'Missing initial frame {k}')
            if k==0:preview=im.copy()
            frames.append(detect(task,im))
    finally:cap.release()
    merged={}
    for key in frames[0]:
        points=np.asarray([r[key]['uv'] for r in frames]);uv=np.median(points,axis=0)
        jitter=float(np.linalg.norm(points-uv,axis=1).max())
        if jitter>5:raise ValueError(f'Unstable {key} initial landmark: {jitter:.2f} px')
        bbox=np.median([r[key]['bbox'] for r in frames],axis=0)
        merged[key]=dict(uv=uv.tolist(),bbox=bbox.tolist(),jitter_px=jitter)
        x,y,w,h=np.rint(bbox).astype(int);cv2.rectangle(preview,(x,y),(x+w,y+h),(0,255,0),1)
        cv2.circle(preview,tuple(np.rint(uv).astype(int)),4,(0,0,255),-1)
        cv2.putText(preview,key,tuple(np.rint(uv).astype(int)),0,.45,(0,0,255),1)
    scale=np.asarray(merged['target']['bbox'][2:]);features={}
    if np.any(scale<10):raise ValueError('Invalid reference dimensions')
    for side in [k for k in merged if k!='target']:
        delta=np.asarray(merged[side]['uv'])-merged['target']['uv']
        features[side]=dict(pixel=(delta/100).tolist(),normalized=(delta/scale).tolist())
    return dict(landmarks=merged,features=features,scale_px=scale.tolist()),preview
