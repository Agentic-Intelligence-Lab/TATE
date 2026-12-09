"""Evaluate actual exported labels on all 50 expanded pairs; no fitting."""
import json, hashlib
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as R, Slerp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/mnt/data/xule/TATE')
OUT=ROOT/'outputs/cube_all81_eval_20261026';OUT.mkdir(exist_ok=True)
DS=ROOT/'outputs/lerobot/local/cube_expanded_e50r20_tate_all81'
manifest=json.loads((DS/'cube_1021_manifest.json').read_text())
grid=np.linspace(0,4,801)
def sample(p,r,t,g):
 events=np.flatnonzero(np.diff(g)!=0)+1
 assert g[events].tolist()==[0,1,0]
 knots=t[[0,*events,len(t)-1]];assert np.all(np.diff(knots)>0)
 query=np.interp(grid,np.arange(5),knots)
 return np.column_stack([np.interp(query,t,p[:,j]) for j in range(3)]),Slerp(t,R.from_matrix(r))(query)
def load(path,real):
 d=json.loads(path.read_text());p=[];r=[];t=[];g=[]
 for i,f in enumerate(d['frames']):
  h=f['arms']['right'] if real else f['hand_r'];assert h and h.get('valid',True)
  T=np.array(h['T_tcp_in_output_frame' if real else 'tcp_pose_eef_frame'])
  p.append(T[:3,3]);r.append(T[:3,:3]);t.append(f.get('timestamp_s',i/d['fps']));g.append(h['gripper']['binary'] if real else h['grasp_state'])
 return np.array(p),np.array(r),np.array(t),np.array(g)
rows=[];curves={};hashes={}
for i,record in enumerate(manifest['sources'][:50]):
 assert record['domain']=='ego'
 ep=int(record['episode']);assert ep==2*i
 rawpath=Path(record['eef_path']);p,r,t,g=load(rawpath,False)
 rp,rr=sample(p,r,t,g)
 path=DS/f'data/chunk-000/file-{i:03d}.parquet';tab=pq.read_table(path)
 s=np.array(tab['observation.state'].to_pylist());a=np.array(tab['action'].to_pylist());assert np.array_equal(a[:-1],s[1:])
 v=np.vstack([s,a[-1]]);assert len(v)==len(t)
 cp,cr=sample(v[:,8:11],R.from_quat(v[:,11:15]).as_matrix(),t,v[:,15])
 gtpath=ROOT/'outputs/expanded_cube_20261023/real_fk'/f'episode_{ep+1:06d}.json'
 gp,gr=sample(*load(gtpath,True))
 pe=np.linalg.norm(cp-gp,axis=1)*100;re=np.degrees((gr.inv()*cr).magnitude())
 pre=np.linalg.norm(rp-gp,axis=1)*100;rre=np.degrees((gr.inv()*rr).magnitude())
 row=dict(pair=i,ego_episode=ep,gt_episode=ep+1,mode='aligned' if i<25 else 'rotated45')
 for label,x in [('position_cm',pe),('rotation_deg',re),('raw_position_cm',pre),('raw_rotation_deg',rre)]:
  row[label]=float(x.mean());row[label+'_max']=float(x.max());row[label+'_grasp']=float(x[400]);row[label+'_release']=float(x[600])
 rows.append(row);curves[i]=(rp,cp,gp,pre,pe,rre,re,rr,cr,gr)
 hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
summary={}
for mode in ['all','aligned','rotated45']:
 selected=[r for r in rows if mode=='all' or r['mode']==mode]
 summary[mode]={k:float(np.mean([r[k] for r in selected])) for k in rows[0] if k.startswith(('position_','rotation_','raw_'))}
top={k:sorted(rows,key=lambda r:r[k],reverse=True)[:5] for k in ['position_cm','rotation_deg']}
report=dict(protocol='Actual exported float32 state plus terminal action; 801 event-phase points; linear position and Slerp between native frames for all streams; all frames valid; equal episode weights; rankings by mean corrected path error; no refitting; development evaluation.',dataset=str(DS),summary=summary,top5=top,rows=rows,input_sha256=hashes)
(OUT/'results.json').write_text(json.dumps(report,indent=2))
def mark_path(ax, trajectories, dimensions):
 for series, color in zip(trajectories, colors):
  for index, marker, name in [(400,'o','Grasp'),(600,'s','Release')]:
   point=series[index,:dimensions]
   ax.scatter(*point,color=color,marker=marker,s=65,edgecolors='black',linewidths=.8,zorder=10)
 from matplotlib.lines import Line2D
 handles, names=ax.get_legend_handles_labels()
 for marker,name in [('o','Grasp'),('s','Release')]:
  handles.append(Line2D([],[],color='black',marker=marker,linestyle='None',markerfacecolor='white',markersize=7));names.append(name)
 ax.legend(handles,names,fontsize=8,ncol=2)

def mark_events(ax):
 lines=list(ax.lines)
 for phase,index,marker in [(2,400,'o'),(3,600,'s')]:
  ax.axvline(phase,color='#444444',linestyle='--',alpha=.6,linewidth=1)
  for line in lines:
   if len(line.get_ydata())==801:
    ax.scatter(phase,line.get_ydata()[index],color=line.get_color(),marker=marker,s=40,edgecolors='black',linewidths=.5,zorder=10)

colors=['#888888','#0072B2','#D55E00'];labels=['Raw','Corrected','GT']
for pair in sorted({r['pair'] for rs in top.values() for r in rs}):
 rp,cp,gp,pre,pe,rre,re,rr,cr,gr=curves[pair];row=rows[pair]
 fig=plt.figure(figsize=(16,10));ax=fig.add_subplot(231,projection='3d')
 for p,c,l in zip([rp,cp,gp],colors,labels):ax.plot(*p.T,color=c,label=l)
 mark_path(ax,[rp,cp,gp],3)
 ax.set(xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)',title='TCP path: circle=Grasp, square=Release')
 ax=fig.add_subplot(232)
 for x,c,l in zip([pre,pe],colors,labels):ax.plot(grid,x,color=c,label=l)
 ax.set(title='Position error to GT',ylabel='cm');ax.legend()
 ax=fig.add_subplot(233)
 for x,c,l in zip([rre,re],colors,labels):ax.plot(grid,x,color=c,label=l)
 ax.set(title='Orientation geodesic error to GT',ylabel='degrees');ax.legend()
 # Relative rotation vectors use a common GT-start reference; geodesic errors above are authoritative.
 for j in range(3):
  ax=fig.add_subplot(2,3,4+j)
  for rot,c,l in zip([rr,cr,gr],colors,labels):ax.plot(grid,np.degrees((gr[0].inv()*rot).as_rotvec())[:,j],color=c,label=l)
  ax.set(title=f'Orientation relative to GT start: {"XYZ"[j]}',ylabel='rotation vector (degrees)');ax.legend()
 for ax in fig.axes[1:]:
  mark_events(ax)
  ax.set_xticks(range(5),['Start','Open','Grasp','Release','End']);ax.grid(alpha=.25)
 fig.suptitle(f'Ego {2*pair:06d} / GT {2*pair+1:06d} | {row["mode"]} | corrected mean: {row["position_cm"]:.2f} cm, {row["rotation_deg"]:.2f} deg',fontsize=16)
 fig.tight_layout(rect=[0,0,1,.96]);fig.savefig(OUT/f'episode_{2*pair:06d}.png',dpi=140);plt.close(fig)
for metric,entries in top.items():
 fig,axes=plt.subplots(5,2,figsize=(14,18))
 for row,axs in zip(entries,axes):
  pair=row['pair'];rp,cp,gp,pre,pe,rre,re,*_=curves[pair]
  for p,c,l in zip([rp,cp,gp],colors,labels):axs[0].plot(p[:,0],p[:,1],color=c,label=l)
  mark_path(axs[0],[rp,cp,gp],2)
  axs[0].set_aspect('equal',adjustable='datalim');axs[0].set(xlabel='Base X (m)',ylabel='Base Y (m)',title=f'Ego {2*pair:06d} / GT {2*pair+1:06d} : XY (circle=Grasp, square=Release)')
  x,y=(pre,pe) if metric=='position_cm' else (rre,re)
  axs[1].plot(grid,x,color=colors[0],label='Raw error');axs[1].plot(grid,y,color=colors[1],label='Corrected error')
  mark_events(axs[1])
  axs[1].set(title=f'{row[metric]:.3f} mean / {row[metric+"_max"]:.3f} peak',ylabel='cm' if metric=='position_cm' else 'degrees');axs[1].set_xticks(range(5),['Start','Open','Grasp','Release','End']);axs[1].legend();axs[1].grid(alpha=.25)
 fig.suptitle('Top 5 by corrected mean '+metric,fontsize=18);fig.tight_layout(rect=[0,0,1,.97]);fig.savefig(OUT/f'top5_{metric}.png',dpi=120);plt.close(fig)
print(json.dumps(dict(summary=summary,top5=top)))
