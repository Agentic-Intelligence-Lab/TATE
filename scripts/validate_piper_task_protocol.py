"""Independent URDF FK audit of new Piper recorded end-pose conventions."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as R
from scripts.run_piper_three_tasks import AUDIT,BASE,TASKS,read,write,sha

urdf=Path('/mnt/data/xule/LifEgo/thirdparty/agx_arm_urdf/piper/urdf/piper_description.urdf')
tree=ET.parse(urdf).getroot();joints=[]
for i in range(1,7):
    joint=next(j for j in tree.findall('joint') if j.attrib['name']==f'joint{i}')
    origin=joint.find('origin');axis=np.fromstring(joint.find('axis').attrib['xyz'],sep=' ')
    t=np.eye(4);t[:3,3]=np.fromstring(origin.attrib['xyz'],sep=' ');t[:3,:3]=R.from_euler('xyz',np.fromstring(origin.attrib['rpy'],sep=' ')).as_matrix()
    joints.append((t,axis))
summaries=[]
for task,spec in TASKS.items():
    audit=read(AUDIT/f'{task}_audit.json');records=audit['episodes']
    selection=np.rint(np.linspace(0,len(records)-1,min(25,len(records)))).astype(int)
    for side in spec['sides']:
        pos=[];rot=[]
        for k in selection:
            table=pq.read_table(records[k]['parquet']);q=np.asarray(table['observation.state'].to_pylist(),float);eef=np.asarray(table['observation.ee_pose'].to_pylist(),float)
            qo=0 if side=='left' else 7;po=0 if side=='left' else 6
            for frame in np.rint(np.linspace(0,len(q)-1,10)).astype(int):
                transform=np.eye(4)
                for j,(origin,axis) in enumerate(joints):
                    motion=np.eye(4);motion[:3,:3]=R.from_rotvec(axis*q[frame,qo+j]).as_matrix();transform=transform@origin@motion
                pos.append(float(np.linalg.norm(transform[:3,3]-eef[frame,po:po+3])*1000))
                rot.append(float(np.degrees((R.from_matrix(transform[:3,:3]).inv()*R.from_euler('xyz',eef[frame,po+3:po+6])).magnitude())))
        summary=dict(task=task,side=side,samples=len(pos),quantiles=[.5,.9,1],position_difference_mm=np.quantile(pos,[.5,.9,1]).tolist(),rotation_difference_deg=np.quantile(rot,[.5,.9,1]).tolist())
        summary['status']='passed' if np.median(pos)<5 and np.median(rot)<2 else 'needs_investigation'
        summaries.append(summary);print(summary,flush=True)
write(BASE/'piper_protocol_validation.json',dict(status='passed' if all(r['status']=='passed' for r in summaries) else 'needs_investigation',urdf=str(urdf),urdf_sha256=sha(urdf),recorded_pose_interpretation='per-arm base, xyz meters, extrinsic xyz Euler radians, original flange before TCP translation',runs=summaries))
assert all(r['status']=='passed' for r in summaries)
