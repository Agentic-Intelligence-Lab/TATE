"""Read-only descriptive audit of cube1021, cube1027 and expanded_fix."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np
import pyarrow.parquet as pq
from scipy.spatial import ConvexHull,Delaunay
from scipy.spatial.transform import Rotation as R,Slerp
from scipy.signal import savgol_filter
from scipy.cluster.vq import kmeans2
from training.build_cube_1021_datasets import phase
from scripts.paired_redcube_extract import detect
ROOT=Path('/mnt/data/xule/TATE');OUT=ROOT/'outputs/cube_batch_comparison_20261028';OUT.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
scenes={}
for f in [ROOT/'outputs/cube_scenebridge_20261026/scene_features.json',ROOT/'outputs/cube_scenebridge_20261026/overlap_reference_scene_audit.json',ROOT/'outputs/cube_1027/all_scene_audit.json',ROOT/'outputs/cube_expanded_fix_1027/all_scene_audit.json']:
 if f.exists():
  for x in read(f):
   uv=x.get('uv') or {c:v['uv'] for c,v in x['landmarks'].items()};scenes[x['video']]=uv

def scene(root,ep):
 p=root/f'videos/observation.images.head/chunk-000/file-{ep:03d}.mp4';key=str(p)
 if key not in scenes:
  cap=cv2.VideoCapture(key);points={c:[] for c in ['red','blue']}
  for j in [0,5,10]:
   cap.set(cv2.CAP_PROP_POS_FRAMES,j);ok,im=cap.read();assert ok,p
   for c in points:
    xy=detect(im,c)
    if xy is not None:points[c].append(xy)
  cap.release();assert all(len(x)==3 for x in points.values()),p;scenes[key]={c:np.median(x,axis=0).tolist() for c,x in points.items()}
 uv=scenes[key];return np.array(uv['red'])-uv['blue']

def load_dataset(name):
 ds=ROOT/'outputs/lerobot/local'/name;manifest=next(ds.glob('cube_*manifest.json'));m=read(manifest);rows=[]
 for i,rec in enumerate(m['sources']):
  t=pq.read_table(ds/f'data/chunk-000/file-{i:03d}.parquet');v=np.vstack([np.array(t['observation.state'].to_pylist()),np.array(t['action'].to_pylist())[-1]]);root=Path(rec['root']);eef=rec.get('eef_path');camera=None
  if rec['domain']=='ego':
   d=read(Path(eef));assert len(d['frames'])==len(v);assert all(f.get('hand_r') and f['hand_r'].get('valid',True) for f in d['frames'])
   for j,f in enumerate(d['frames']):
    h=f['hand_r'];T=np.array(h['tcp_pose_eef_frame']);v[j,8:11]=T[:3,3];v[j,11:15]=R.from_matrix(T[:3,:3]).as_quat();v[j,15]=h['grasp_state']
   camera={k:d[k] for k in ['k','d']};camera['T_cam_in_output_frame']=d['arm_transforms']['T_cam_in_output_frame']['right']
  times=np.arange(len(v))/30;native,p=phase(v,np.ones(len(v),bool),times);rot=Slerp(native,R.from_quat(v[:,11:15]))(np.linspace(0,4,81)).as_matrix();events=np.flatnonzero(np.diff(v[:,15]))+1;knots=times[[0,*events,len(v)-1]];xyz=v[:,8:11];smooth=savgol_filter(xyz,9,2,axis=0);step=np.linalg.norm(np.diff(xyz,axis=0),axis=1);angle=(R.from_quat(v[:-1,11:15]).inv()*R.from_quat(v[1:,11:15])).magnitude();fps=30
  row=dict(root=str(root),episode=rec['episode'],domain=rec['domain'],frames=len(v),duration_s=(len(v)-1)/fps,phase_durations_s=np.diff(knots).tolist(),closed_fraction=float(v[:,15].mean()),path_length_m=float(step.sum()),smoothed_path_length_m=float(np.linalg.norm(np.diff(smooth,axis=0),axis=1).sum()),speed_p95_m_s=float(np.quantile(step*fps,.95)),acceleration_p95_m_s2=float(np.quantile(np.linalg.norm(np.diff(xyz,n=2,axis=0),axis=1)*fps**2,.95)),angular_speed_p95_deg_s=float(np.quantile(np.degrees(angle)*fps,.95)),position_jumps_over_5cm=int((step>.05).sum()),rotation_jumps_over_30deg=int((np.degrees(angle)>30).sum()),scene_px=scene(root,rec['episode']).tolist(),grasp_xyz_m=p[40].tolist(),release_xyz_m=p[60].tolist(),p=p,r=rot,camera=camera)
  rows.append(row)
 return rows,read(ds/'meta/info.json'),read(ds/'cotrain_provenance.json')

def summarise(rows):
 scalar=['frames','duration_s','closed_fraction','path_length_m','smoothed_path_length_m','speed_p95_m_s','acceleration_p95_m_s2','angular_speed_p95_deg_s','position_jumps_over_5cm','rotation_jumps_over_30deg'];out={}
 for k in scalar:
  x=np.array([r[k] for r in rows]);out[k]=dict(mean=float(x.mean()),median=float(np.median(x)),min=float(x.min()),max=float(x.max()),p95=float(np.quantile(x,.95)))
 out['n']=len(rows);out['total_frames']=sum(r['frames'] for r in rows);out['phase_duration_mean_s']=np.mean([r['phase_durations_s'] for r in rows],axis=0).tolist();out['scene_xy_bounds_px']=np.array([r['scene_px'] for r in rows]).T.tolist();out['scene_xy_bounds_px']=[[float(min(x)),float(max(x))] for x in out['scene_xy_bounds_px']]
 for k in ['grasp_xyz_m','release_xyz_m']:
  x=np.array([r[k] for r in rows]);out[k]=dict(mean=x.mean(0).tolist(),std=x.std(0).tolist(),min=x.min(0).tolist(),max=x.max(0).tolist(),xy_hull_cm2=float(ConvexHull(x[:,:2]).volume*10000))
 grasp=R.from_matrix(np.array([r['r'][40] for r in rows]));mu=grasp.mean();out['grasp_orientation_dispersion_deg']=dict(mean=float(np.degrees((mu.inv()*grasp).magnitude()).mean()),p95=float(np.quantile(np.degrees((mu.inv()*grasp).magnitude()),.95)),mean_quat_xyzw=mu.as_quat().tolist())
 out['scene_hull_area_px2']=float(ConvexHull(np.array([r['scene_px'] for r in rows])).volume)
 return out

def coverage(rows,basis):
 x=np.array([r['scene_px'] for r in rows]);z=np.array([r['scene_px'] for r in basis]);h=ConvexHull(z);dist=x@h.equations[:,:2].T+h.equations[:,2];return dict(hull_ratio=float(ConvexHull(x).volume/h.volume),outside_fraction_strict=float((dist.max(1)>1e-8).mean()),outside_fraction_with_3px_tolerance=float((dist.max(1)>3).mean()),nearest_basis_center_distance_px=dict(mean=float(np.linalg.norm(x[:,None]-z[None],axis=2).min(1).mean()),max=float(np.linalg.norm(x[:,None]-z[None],axis=2).min(1).max())))

allrows={};results={};specs=[('cube','overlap','cube_overlap_e50r20_none','cube_overlap_r70'),('cube','expanded','cube_expanded_e50r20_none','cube_expanded_r70'),('cube1','overlap','cube_1_overlap_e50r20_none','cube_1_overlap_r70'),('cube1','expanded','cube_1_expanded_e50r20_none','cube_1_expanded_r70'),('cube1_fix','expanded','cube_1_expanded_fix_e50r20_bridge_all81','cube_1_expanded_fix_r70')]
for batch,group,ego_ds,real_ds in specs:
 mixed,info,prov=load_dataset(ego_ds);real,_,_=load_dataset(real_ds);ego=[r for r in mixed if r['domain']=='ego'];basis=real[:20];gt=real[20:];assert len(ego)==len(gt)==50 and all('basis' in r['root'] for r in basis);key=batch+'_'+group;allrows[key]=dict(ego=ego,basis=basis,gt=gt);out=dict(ego=summarise(ego),basis=summarise(basis),gt=summarise(gt),coverage_ego=coverage(ego,basis),coverage_gt=coverage(gt,basis),training_frames=info['total_frames'],training_ego_frame_fraction=float(sum(r['frames']-1 for r in ego)/info['total_frames']),schema=dict(fps=info['fps'],arx_eef=info['arx_eef'],video_features={k:v for k,v in info['features'].items() if k.startswith('observation.images')}),basis_episode_ids=[r['episode'] for r in basis],gripper_threshold=prov.get('gripper_binary_threshold_raw'))
 ds=np.linalg.norm(np.array([r['scene_px'] for r in ego])-np.array([r['scene_px'] for r in gt]),axis=1);out['index_pair_scene_distance_px']=dict(mean=float(ds.mean()),median=float(np.median(ds)),p95=float(np.quantile(ds,.95)),max=float(ds.max()),top5=[dict(ego_episode=ego[i]['episode'],real_episode=gt[i]['episode'],distance_px=float(ds[i])) for i in np.argsort(ds)[-5:][::-1]])
 if group=='overlap':
  centers,labels=kmeans2(np.array([r['scene_px'] for r in gt]),5,minit='++',seed=1027);eg=np.linalg.norm(np.array([r['scene_px'] for r in ego])[:,None]-centers[None],axis=2).argmin(1);out['initial_placement_groups']=dict(real_counts=np.bincount(labels).tolist(),ego_counts=np.bincount(eg,minlength=5).tolist(),same_index_placement_mismatches=[ego[i]['episode'] for i in range(50) if eg[i]!=labels[i]])
 if group=='expanded' and batch!='cube1_fix':
  out['orientation_groups']={}
  means={}
  for role,rows in [('ego',ego),('gt',gt)]:
   means[role]=[R.from_matrix(np.array([r['r'][40] for r in rows[ix]])).mean() for ix in [slice(0,25),slice(25,50)]];out['orientation_groups'][role]=dict(horizontal=summarise(rows[:25]),rotated45=summarise(rows[25:]),grasp_mean_separation_deg=float(np.degrees((means[role][0].inv()*means[role][1]).magnitude())),relative_mode_rotvec_deg=np.degrees((means[role][0].inv()*means[role][1]).as_rotvec()).tolist())
  # A common right rotation preserves this geodesic separation exactly.
  out['orientation_groups']['mean_mode_separation_gap_deg']=out['orientation_groups']['gt']['grasp_mean_separation_deg']-out['orientation_groups']['ego']['grasp_mean_separation_deg']
 results[key]=out;print('ANALYSED',key,flush=True)
# Embedded calibration identities, distinct from physical mounting verification.
calibrations={}
for key,groups in allrows.items():
 cams=[r['camera'] for r in groups['ego']];base=cams[0];calibrations[key]=dict(camera=base,max_internal_difference={k:float(max(np.max(abs(np.array(c[k])-np.array(base[k]))) for c in cams)) for k in base},sha256=hashlib.sha256(json.dumps(base,sort_keys=True).encode()).hexdigest())
write(OUT/'calibrations.json',calibrations);write(OUT/'results.json',results)
write(OUT/'episodes.json',{key:{role:[{k:v for k,v in r.items() if k not in ['p','r','camera']} for r in rows] for role,rows in groups.items()} for key,groups in allrows.items()})
write(OUT/'scene_audit.json',[dict(video=k,uv=v) for k,v in scenes.items()])
# Publication-style static figures, no external data.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,3,figsize=(15,4.6),layout='constrained')
for ax,key,title in zip(axs,['cube_expanded','cube1_expanded','cube1_fix_expanded'],['Cube / 1021 expanded','Cube1 / 1027 expanded','Cube1 / expanded_fix']):
 groups=allrows[key]
 for role,marker,label in [('basis','x','Basis20'),('ego','o','Ego50'),('gt','+','GT50')]:
  x=np.array([r['scene_px'] for r in groups[role]]);ax.scatter(x[:,0],x[:,1],marker=marker,label=label,s=25,alpha=.7)
 z=np.array([r['scene_px'] for r in groups['basis']]);h=ConvexHull(z);poly=z[np.r_[h.vertices,h.vertices[0]]];ax.plot(poly[:,0],poly[:,1],'k--',lw=1);ax.set(title=title,xlabel='Red minus blue u (px)',ylabel='Red minus blue v (px)');ax.grid(alpha=.2);ax.legend(fontsize=8);ax.set_aspect('equal',adjustable='datalim')
fig.savefig(OUT/'spatial_coverage.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained');names=list(allrows);labels=['1021 overlap','1021 expanded','1027 overlap','1027 expanded','1027 fix']
for ax,role,title in zip(axs,['ego','gt'],['Ego duration by phase','Robot reference duration by phase']):
 values=np.array([results[k][role]['phase_duration_mean_s'] for k in names]);bottom=np.zeros(len(names))
 for j,label in enumerate(['Before opening','Reach / open','Transport / closed','After release']):ax.bar(np.arange(len(names)),values[:,j],bottom=bottom,label=label);bottom+=values[:,j]
 ax.set(xticks=np.arange(len(names)),xticklabels=labels,ylabel='Seconds',title=title);ax.tick_params(axis='x',rotation=25);ax.legend(fontsize=8)
fig.savefig(OUT/'phase_durations.png',dpi=180);plt.close(fig)
print('COMPLETE',flush=True)
if __name__=='__main__':pass
