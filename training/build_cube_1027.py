"""Fit cube1027 corrections without paired GT, evaluate, export nine datasets."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,cv2
import pyarrow.parquet as pq
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R,Slerp,RotationSpline
from scipy.cluster.vq import kmeans2
from training import build_arx_cotrain_datasets as b
from training.build_cube_1021_datasets import phase
from correction.unpaired_scene_bridge import SceneBridge
from scripts.paired_redcube_extract import detect
from scripts.paired_redcube_experiment import errors
ROOT=Path('/mnt/data/xule/TATE');DATA=Path('/mnt/data/xule/Data_TATE_1027');OUT=ROOT/'outputs/cube_1027';GRID=np.linspace(0,4,81)
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
audit=[];cache={}
def scene(root,ep):
 p=root/f'videos/observation.images.head/chunk-000/file-{ep:03d}.mp4';cap=cv2.VideoCapture(str(p));pts={c:[] for c in ['red','blue']}
 for ix in [0,5,10]:
  cap.set(cv2.CAP_PROP_POS_FRAMES,ix);ok,im=cap.read();assert ok,p
  for c in pts:
   v=detect(im,c)
   if v is not None:pts[c].append(v)
 cap.release();uv={}
 for c,x in pts.items():
  assert len(x)==3,(p,c,x)
  uv[c]=np.median(x,axis=0);assert np.max(np.linalg.norm(x-uv[c],axis=1))<5,(p,c,x)
 audit.append(dict(video=str(p),uv={c:v.tolist() for c,v in uv.items()}))
 return (uv['red']-uv['blue'])/100,uv
fk=None;mask=b.eef_mask(('right',))
def load(name,ep,ego=False):
 global fk
 key=(name,ep,ego)
 if key in cache:return cache[key]
 root=DATA/name;p=root/f'data/chunk-000/file-{ep:03d}.parquet';tab=pq.read_table(p);n=len(tab)
 if ego:
  group='overlap' if 'overlap' in name else 'expanded';paths=list((OUT/'preprocess').glob(f'{group}_w*/artifacts/eef/*/episode_{ep:06d}/eef_raw.json'));assert len(paths)==1,(group,ep,paths)
  p=paths[0];raw=json.loads(p.read_text());assert len(raw['frames'])==n
  v=np.tile(np.r_[b.CANONICAL_ARM,b.CANONICAL_ARM],(n,1));valid=np.zeros(n,bool)
  for i,f in enumerate(raw['frames']):
   h=f.get('hand_r')
   if h is None or not h.get('valid',True):continue
   T=np.array(h['tcp_pose_eef_frame']);v[i,8:11]=T[:3,3];v[i,11:15]=R.from_matrix(T[:3,:3]).as_quat();v[i,15]=h['grasp_state'];valid[i]=True
 else:
  if fk is None:fk=b.ArxForwardKinematics(b.DEFAULT_SCENE,b.DEFAULT_CALIBRATION)
  v=b.apply_arm_mask(b.joints_to_eef(np.array(tab['observation.state'].to_pylist()),fk),mask);valid=np.ones(n,bool);raw=None
 v[:,11:15]=b.continuous_quaternions(v[:,11:15]);times=np.array(tab['timestamp'].to_pylist());native,pp=phase(v,valid,times);ix=np.flatnonzero(valid);rr=Slerp(native[ix],R.from_quat(v[ix,11:15]))(GRID).as_matrix();gridt=np.interp(GRID,native[ix],times[ix]);sc,uv=scene(root,ep)
 row=dict(root=root,episode=ep,domain='ego' if ego else 'real',values=v,valid=valid,times=times,frames=np.array(tab['frame_index'].to_pylist()),phase=native,p=pp,r=rr,gridt=gridt,scene=sc,uv=uv,input_sha256=sha(p),eef_path=str(p) if ego else None,raw=raw)
 cache[key]=row;return row

def rotation_fit(er,br):
 # Use source grasp modes only. Match a well-separated mode to the basis mean.
 ref=R.from_matrix(br[:,40]).mean();x=(ref.inv()*R.from_matrix(er[:,40])).as_rotvec();cent,labels=kmeans2(x,2,minit='++',seed=1027);sep=float(np.degrees((R.from_rotvec(cent[0]).inv()*R.from_rotvec(cent[1])).magnitude()));selected=np.arange(len(er))
 if sep>20 and min(np.bincount(labels))>=5:selected=np.flatnonzero(labels==np.argmin(np.linalg.norm(cent,axis=1)))
 quat=np.array([(R.from_matrix(er[selected,j]).mean().inv()*R.from_matrix(br[:,j]).mean()).as_quat() for j in range(81)])
 return quat,dict(method='mode_matched_81_node_angular_velocity_continuous',source_mode_separation_deg=sep,source_mode_labels=labels.tolist(),fit_source_indices=selected.tolist(),bias_xyzw=quat.tolist(),selection='source-only kmeans; separation >20deg and both modes >=5; closest to basis grasp mean')

def contacts(basis,rows):
 raw=rows[0]['raw'];K=np.array(raw['k']);dist=np.array(raw['d']);T=np.array(raw['arm_transforms']['T_cam_in_output_frame']['right']);o=T[:3,3]
 def rays(records,c):
  uv=np.array([r['uv'][c] for r in records]);xy=cv2.undistortPoints(uv[:,None,:],K,dist).reshape(-1,2);ray=np.c_[xy,np.ones(len(xy))]@T[:3,:3].T;return ray/ray[:,2,None]
 def fit(a,y,mode):
  h=float(np.median(y[:,2]));bb=o[:2]-a[:,:2]*o[2]
  if mode=='heightfit':
   ac=a[:,:2]-a[:,:2].mean(0);yc=y[:,:2]-bb;yc-=yc.mean(0);h=float(np.clip(np.sum(ac*yc)/max(np.sum(ac*ac),1e-12),h-.1,h+.1))
  return dict(height=h,z=float(np.median(y[:,2])),offset=np.median(y[:,:2]-(bb+a[:,:2]*h),axis=0).tolist())
 def pred(m,a):return np.c_[o[:2]+a[:,:2]*(m['height']-o[2])+m['offset'],np.full(len(a),m['z'])]
 models={};targets={}
 for mode in ['fixed','heightfit']:
  params=[];ys=[];cv=[]
  for c,j in [('red',40),('blue',60)]:
   a=rays(basis,c);y=np.array([r['p'][j] for r in basis]);m=fit(a,y,mode);params.append(m);ys.append(pred(m,rays(rows,c)));loo=[]
   for i in range(len(basis)):
    ix=np.arange(len(basis))!=i;loo.append(np.linalg.norm(pred(fit(a[ix],y[ix],mode),a[i:i+1])[0]-y[i]))
   cv.append(float(np.mean(loo)))
  models[mode]=dict(params=params,basis_loo_m=cv);targets[mode]=ys
 selected=min(models,key=lambda k:sum(models[k]['basis_loo_m']))
 return targets[selected],dict(selected=selected,models=models,camera=T.tolist(),description='basis-derived effective contact planes; no object dimensions or independently supplied plane')

def export(name,rows,method,models):
 dest=ROOT/'outputs/lerobot/local'/name
 if dest.exists():
  old=json.loads((dest/'cube_1027_manifest.json').read_text());assert old['status']=='validated';return old['summary']
 staging=dest.with_name(dest.name+'.building');info=b.read_json(rows[0]['root']/'meta/info.json');spec=b.TaskSpec(name,'direct_eef',method,'pick the cube and stack it on the blue plate',('right',),DATA/'cube_arx_basis_1');writer=b.DatasetWriter(staging,info,spec,'train','nodropout','head',[r['episode'] for r in rows if r['domain']=='ego'],[r['episode'] for r in rows if r['domain']=='real'],mask,'1027 explicit selection; all train',False)
 provenance=[]
 for row in rows:
  v=row['corrected'][method] if row['domain']=='ego' and method!='none' else row['values'];runs=b.contiguous_runs(np.flatnonzero(row['valid'][:-1]&row['valid'][1:]));assert len(runs)==1,(name,row['episode'],'invalid runs')
  for run in runs:
   writer.add(source=row['domain'],source_root=row['root'],source_episode=row['episode'],selected=run,source_length=len(v),state=v[run],action=v[run+1],source_frame_index=row['frames'][run],image_mask=np.tile([1,0,0] if row['domain']=='ego' else [1,1,1],(len(run),1)).astype(bool))
   provenance.append(dict(root=str(row['root']),episode=row['episode'],domain=row['domain'],input_sha256=row['input_sha256'],eef_path=row['eef_path']))
 summary=writer.finish();summary['dataset']=str(dest);info=b.read_json(staging/'meta/info.json');info['total_videos']=3*len(rows);write(staging/'meta/info.json',info)
 for i,row in enumerate(rows):
  tab=pq.read_table(staging/f'data/chunk-000/file-{i:03d}.parquet');s=np.array(tab['observation.state'].to_pylist(),dtype=np.float32);a=np.array(tab['action'].to_pylist(),dtype=np.float32);assert np.array_equal(a[:-1],s[1:]);assert np.isfinite(s).all() and np.isfinite(a).all();assert np.max(abs(np.linalg.norm(s[:,11:15],axis=1)-1))<1e-6
  original=row['corrected'][method] if row['domain']=='ego' and method!='none' else row['values'];run=b.contiguous_runs(np.flatnonzero(row['valid'][:-1]&row['valid'][1:]))[0];assert np.array_equal(s,original[run].astype(np.float32));assert np.array_equal(a,original[run+1].astype(np.float32))
  for key in b.VIDEO_KEYS:
   p=staging/'videos'/key/'chunk-000'/f'file-{i:03d}.mp4';assert p.stat().st_size>0
 assert len(list((staging/'videos').rglob('*.mp4')))==3*len(rows)
 cp=b.read_json(staging/'cotrain_provenance.json');cp.update(correction=method,correction_models=str(OUT/'models.json') if method!='none' else None,orientation_correction='mode_matched_all81' if method!='none' else False,gt_used_for_fit=False);write(staging/'cotrain_provenance.json',cp)
 write(staging/'cube_1027_manifest.json',dict(status='validated',summary=summary,sources=provenance,method=method,model_sha256=sha(OUT/'models.json') if method!='none' else None,checks=['persisted state/action equal requested source labels','unit quaternions','finite labels','next frame actions','videos complete','stats recomputed']))
 staging.rename(dest);print('EXPORTED',json.dumps(summary),flush=True);return summary

def main():
 basis=[load('cube_arx_basis_1',i) for i in range(20)];bp=np.array([r['p'] for r in basis]);br=np.array([r['r'] for r in basis]);bs=np.array([r['scene'] for r in basis]);groups={};models={};preds={}
 for group,name,ids in [('overlap','cube_ego_overlap_1',range(50)),('expanded','cube_arxego_expanded_1',range(0,100,2))]:
  rows=[load(name,i,True) for i in ids];groups[group]=rows;ep=np.array([r['p'] for r in rows]);er=np.array([r['r'] for r in rows]);es=np.array([r['scene'] for r in rows]);shift=np.median(bp,axis=0)-np.median(ep,axis=0);shared=ep+shift
  bridge=SceneBridge().fit(ep,er,es,bp,br,bs);pp,rr=bridge.predict(ep,er,es);quat,rm=rotation_fit(er,br);targets,cm=contacts(basis,rows);cp=shared.copy()
  for i,row in enumerate(rows):
   off=np.zeros((5,3));off[2]=targets[0][i]-shared[i,40];off[3]=targets[1][i]-shared[i,60];cp[i]+=CubicSpline(np.arange(5),off,bc_type='natural')(GRID)
   source=RotationSpline(row['gridt'],R.from_matrix(er[i]));bias=RotationSpline(row['gridt'],R.from_quat(quat));newr=source(row['times'])*bias(row['times']);row['corrected']={}
   for method,pg in [('shared_phase',shared),('bridge',pp),('contact',cp)]:
    v=row['values'].copy()
    if method=='shared_phase':v[:,8:11]+=np.column_stack([np.interp(row['phase'],GRID,shift[:,j]) for j in range(3)])
    else:v[:,8:11]=CubicSpline(GRID,pg[i],bc_type='natural')(row['phase'])
    v[:,11:15]=b.continuous_quaternions(newr.as_quat());row['corrected'][method]=v
  cr=np.array([(R.from_matrix(x)*R.from_quat(quat)).as_matrix() for x in er]);preds[group]=dict(raw_p=ep,raw_r=er,shared_phase_p=shared,bridge_p=pp,contact_p=cp,all81_r=cr,bridge_r=rr)
  models[group]=dict(basis_ids=list(range(20)),ego_ids=list(ids),translation=shift.tolist(),bridge=bridge.artifact(),contact=cm,orientation=rm,source_fingerprints=[r['input_sha256'] for r in basis+rows],gt_used_for_fit=False)
  np.savez_compressed(OUT/f'{group}_predictions.npz',**preds[group]);print(group,'FITTED',flush=True)
 write(OUT/'models.json',models);write(OUT/'training_scene_audit.json',audit);write(OUT/'seal.json',{p.name:sha(p) for p in [OUT/'models.json',OUT/'overlap_predictions.npz',OUT/'expanded_predictions.npz']})
 # Only now load reference robot demonstrations; never used to select the fit.
 references={'overlap':[load('cube_arx_overlap_1',i) for i in range(50)],'expanded':[load('cube_arxego_expanded_1',i) for i in range(1,100,2)]};results={}
 for group,rows in groups.items():
  refs=references[group];z=preds[group];labels=np.array(models[group]['orientation']['source_mode_labels']);report={}
  if group=='overlap':
   scenes=np.array([r['scene'] for r in refs]);cent,rg=kmeans2(scenes,5,minit='++',seed=1027);eg=np.linalg.norm(np.array([r['scene'] for r in rows])[:,None]-cent[None],axis=2).argmin(1);choices=[np.flatnonzero(rg==g) for g in eg];pairaudit=dict(protocol='same-placement groups, not assumed one-to-one',real_groups=rg.tolist(),ego_groups=eg.tolist(),counts=np.bincount(rg).tolist(),centers_px=(cent*100).tolist())
  else:
   choices=[np.array([i]) for i in range(50)];pairaudit=dict(protocol='adjacent real GT',scene_distance_px=[float(np.linalg.norm(r['scene']-g['scene'])*100) for r,g in zip(rows,refs)])
  for method in ['raw','shared_phase_position_only','shared_phase','bridge','contact','full_bridge']:
   p=z['bridge_p' if method=='full_bridge' else 'shared_phase_p' if method=='shared_phase_position_only' else method+'_p'];r=z['raw_r'] if method in ['raw','shared_phase_position_only'] else z['bridge_r'] if method=='full_bridge' else z['all81_r'];values=[]
   for i,ix in enumerate(choices):
    e=errors(np.repeat(p[i:i+1],len(ix),axis=0),np.repeat(r[i:i+1],len(ix),axis=0),np.array([refs[j]['p'] for j in ix]),np.array([refs[j]['r'] for j in ix]));values.append(dict(ego_episode=rows[i]['episode'],**{k:float(v.mean()) for k,v in e.items()}))
   report[method]={}
   for label,ix in [('all',np.arange(50)),('source_mode_0',np.flatnonzero(labels==0)),('source_mode_1',np.flatnonzero(labels==1))]:report[method][label]=dict(n=len(ix),**{k:float(np.mean([values[i][k] for i in ix])) for k in values[0] if k!='ego_episode'})
   report[method]['per_episode']=values
  results[group]=dict(pairing=pairaudit,metrics=report)
 write(OUT/'results.json',results);write(OUT/'all_scene_audit.json',audit);summaries=[]
 datasets=[('cube_1_basis_r20',basis,'none'),('cube_1_overlap_r70',basis+references['overlap'],'none'),('cube_1_expanded_r70',basis+references['expanded'],'none')]
 for g in groups:
  for m in ['none','bridge','contact']:datasets.append((f'cube_1_{g}_e50r20_{m}',groups[g]+basis,m))
 for name,rows,m in datasets:summaries.append(export(name,rows,m,models))
 write(OUT/'datasets_summary.json',summaries);print('COMPLETE',flush=True)
if __name__=='__main__':main()
