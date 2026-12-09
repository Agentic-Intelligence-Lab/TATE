"""Read-only schema, arm-motion, gripper and image audit for new Piper tasks."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT=Path('/mnt/data/xule/TATE')
DATA=Path('/mnt/data/xule/Data_TATE_1103')
OUT=ROOT/'outputs/piper_tasks_1112/audit'


def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')


def episode_tables(root,info):
    for path in sorted((root/'data').rglob('*.parquet')):
        tab=pq.read_table(path)
        ids=np.asarray(tab['episode_index'].to_pylist(),int)
        for ep in np.unique(ids):
            yield int(ep),path,tab.filter(__import__('pyarrow').compute.equal(tab['episode_index'],int(ep)))


def video(root,info,key,ep):
    template=info.get('video_path')
    options=[]
    if template:
        try:options.append(root/template.format(video_key=key,episode_index=ep,episode_chunk=ep//1000,chunk_index=0,file_index=ep))
        except (KeyError,ValueError):pass
    options.extend([root/f'videos/chunk-000/{key}/episode_{ep:06d}.mp4',root/f'videos/{key}/chunk-000/file-{ep:03d}.mp4'])
    for path in options:
        if path.is_file():return path
    raise FileNotFoundError(str(options))


def picture(path,label):
    cap=cv2.VideoCapture(str(path));ok,im=cap.read();cap.release()
    if not ok:raise ValueError(f'Cannot decode {path}')
    im=cv2.resize(im,(640,480));cv2.rectangle(im,(0,0),(640,30),(245,245,245),-1)
    cv2.putText(im,label,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),1)
    return im


def main():
    OUT.mkdir(parents=True,exist_ok=True);results=[]
    for task in ['bowl','cola','hanging']:
        base=DATA/f'piper_{task}';candidates=[base/'meta/info.json'] if (base/'meta/info.json').exists() else list(base.rglob('meta/info.json'))
        result=dict(task=task,requested_piper_root=str(base),metadata_candidates=[str(p) for p in candidates])
        candidates=[p for p in candidates if 'observation.ee_pose' in read(p).get('features',{})]
        result['native_eef_metadata_candidates']=[str(p) for p in candidates]
        if len(candidates)!=1:
            result['error']='Expected exactly one Piper dataset; inspect metadata candidates';results.append(result);continue
        root=candidates[0].parent.parent;info=read(candidates[0]);records=[];samples={};poses=[];states=[]
        for ep,path,tab in episode_tables(root,info):
            state=np.asarray(tab['observation.state'].to_pylist(),float)
            eef=np.asarray(tab['observation.ee_pose'].to_pylist(),float)
            n=len(tab);record=dict(episode=ep,parquet=str(path),frames=n,state_dim=state.shape[1],eef_dim=eef.shape[1])
            record['joint_span_90pct']=np.ptp(np.quantile(state,[.05,.95],axis=0),axis=0).tolist()
            record['eef_span_90pct']=np.ptp(np.quantile(eef,[.05,.95],axis=0),axis=0).tolist()
            grippers=[('left',6),('right',13)] if state.shape[1]==14 else [('single',6)]
            record['grippers']={}
            for side,col in grippers:
                width=state[:,col];thresholds={}
                for threshold in [.025,.04,.055,.065,.07,.075,.08,.085,.09,.095]:
                    g=(width<threshold).astype(int);switch=np.flatnonzero(np.diff(g)!=0)+1
                    thresholds[str(threshold)]=dict(sequence=g[switch].tolist(),frames=switch.tolist())
                record['grippers'][side]=dict(quantiles=np.quantile(width,[0,.05,.25,.5,.75,.95,1]).tolist(),thresholds=thresholds)
            if 'real_observation_timestamp_s' in tab.column_names:
                t=np.asarray(tab['real_observation_timestamp_s'].to_pylist(),float)
                record['timestamps']=dict(strict_increasing=bool(np.all(np.diff(t)>0)),duration_s=float(t[-1]-t[0]),dt_quantiles=np.quantile(np.diff(t),[0,.5,1]).tolist())
            records.append(record);samples[ep]=dict(state=state,eef=eef);poses.append(eef);states.append(state)
        result.update(piper_root=str(root),info=info,episodes=records,total_frames=sum(r['frames'] for r in records),episode_count=len(records),columns=tab.column_names)
        for name,values in [('state',states),('eef',poses)]:
            a=np.concatenate(values);result[name+'_quantiles']=np.quantile(a,[0,.05,.5,.95,1],axis=0).tolist()
        ids=sorted(samples);selected=[ids[i] for i in sorted(set(np.rint(np.linspace(0,len(ids)-1,min(6,len(ids)))).astype(int)))]
        oldcache=ROOT/('outputs/scenebridge_1103/cola' if task=='cola' else f'outputs/scenebridge_1106/{task}')
        label='cola_1103' if task=='cola' else f'{task}_1106'
        ego_root=DATA/label
        if not ego_root.exists() and task=='cola':ego_root=DATA/'cola1103'
        result.update(ego_root=str(ego_root),ego_cache=str(oldcache))
        audit=oldcache/'ego_audit.json';result['ego_audit_exists']=audit.exists()
        ego_records=read(audit) if audit.exists() else [];ego_ids=sorted(r['episode'] for r in ego_records)
        result['ego_audit_count']=len(ego_records)
        result['ego_audit_sample']=ego_records[:2]
        write(OUT/f'{task}_audit.json',result)
        images=[]
        for j,ep in enumerate(selected):
            im=picture(video(root,info,'observation.images.head',ep),f'Piper {task} episode {ep}')
            images.append(im)
            if ego_ids:
                egoep=ego_ids[round(j*(len(ego_ids)-1)/max(len(selected)-1,1))]
                ego_info=read(ego_root/'meta/info.json')
                images.append(picture(video(ego_root,ego_info,'observation.images.head',egoep),f'ARX ego {label} episode {egoep}'))
        columns=2 if ego_ids else 1
        montage=np.vstack([np.hstack(images[i:i+columns]) for i in range(0,len(images),columns)])
        cv2.imwrite(str(OUT/f'{task}_initial_scenes.jpg'),montage)
        np.savez_compressed(OUT/f'{task}_sample_arrays.npz',**{f'episode_{ep}_{k}':v for ep in selected for k,v in samples[ep].items()})
        write(OUT/f'{task}_audit.json',result);results.append({k:v for k,v in result.items() if k not in ['episodes','info','ego_audit_sample']})
        print('AUDITED',task,len(records),result['total_frames'],flush=True)
    write(OUT/'summary.json',results)


if __name__=='__main__':main()
