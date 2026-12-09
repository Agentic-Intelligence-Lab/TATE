"""Evaluate overlap by independently verified initial placement groups."""
from pathlib import Path
exec(Path('/mnt/data/xule/TATE/scripts/try_cube_scenebridge.py').read_text().split('\naudits=[];prepared={}')[0])
audits=[]
train=np.load(OUT/'overlap_training.npz');es=train['source_scene'];rs=train['target_scene']
root=ROOT/'outputs/lerobot/local/cube_overlap_r70';man=json.loads((root/'cube_1021_manifest.json').read_text());gp=[];gr=[];gs=[]
for i,rec in enumerate(man['sources']):
 if not rec['root'].endswith('cube_arx_overlap'):continue
 tab=pq.read_table(root/f'data/chunk-000/file-{i:03d}.parquet');s=np.array(tab['observation.state'].to_pylist());a=np.array(tab['action'].to_pylist());v=np.vstack([s,a[-1]])
 native,p=phase(v,np.ones(len(v),bool),np.arange(len(v))/30);gp.append(p);gr.append(Slerp(native,R.from_quat(v[:,11:15]))(np.linspace(0,4,81)).as_matrix());gs.append(scene(rec['root'],rec['episode']))
gp=np.array(gp);gr=np.array(gr);gs=np.array(gs)
from scipy.cluster.vq import kmeans2
seeds=[gs[0]]
for _ in range(4):seeds.append(gs[np.linalg.norm(gs[:,None]-np.array(seeds)[None],axis=2).min(1).argmax()])
centers,rg=kmeans2(gs,np.array(seeds),minit='matrix',iter=50)
eg=np.linalg.norm(es[:,None]-centers[None],axis=2).argmin(1)
print('GROUPS',eg.tolist(),rg.tolist(),flush=True)
print('group counts',np.bincount(eg),np.bincount(rg),'same-index scene distance px',np.linalg.norm(es-gs,axis=1)*100,flush=True)
np.savez_compressed(OUT/'overlap_gt.npz',p=gp,r=gr,scene=gs,ego_group=eg,real_group=rg)
assert np.all(np.bincount(rg,minlength=5)>0) and np.all(np.bincount(eg,minlength=5)>0)
print('centers px',centers*100,'ego centers px',np.array([np.median(es[eg==j],axis=0) for j in range(5)])*100,flush=True)
z=np.load(OUT/'overlap_predictions.npz');ap,ar=dataset('overlap','tate_all81');methods={'raw':(z['raw_p'],z['raw_r']),'shared_phase_all81':(ap,ar),'SceneBridge':(z['bridge_p'],z['bridge_r'])}
report={}
for name,(p,r) in methods.items():
 values=[]
 for i in range(50):
  ix=np.flatnonzero(rg==eg[i]);e=errors(np.repeat(p[i:i+1],len(ix),axis=0),np.repeat(r[i:i+1],len(ix),axis=0),gp[ix],gr[ix]);values.append({k:float(x.mean()) for k,x in e.items()})
 report[name]=dict(all={k:float(np.mean([v[k] for v in values])) for k in values[0]},per_episode=values)
results=json.loads((OUT/'results.json').read_text());results['overlap']=dict(protocol='Same-placement all pairs: 5 image-clustered placement groups; every ego compared with every real in its group. No exact trajectory pairing assumed; 81 phase nodes, equal ego weights.',scene_centers_real_px=(centers*100).tolist(),scene_centers_ego_px=(np.array([np.median(es[eg==j],axis=0) for j in range(5)])*100).tolist(),metrics=report)
write(OUT/'results.json',results);write(OUT/'overlap_reference_scene_audit.json',audits)
# Coverage and orientation mode plots.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
for ax,group in zip(axs,['expanded','overlap']):
 t=np.load(OUT/f'{group}_training.npz');ax.scatter(*t['source_scene'].T*100,label='Ego50',s=35);ax.scatter(*t['target_scene'].T*100,label='Basis20',marker='x',s=55);ax.set(title=group,xlabel='Red-blue image dx (px)',ylabel='Red-blue image dy (px)');ax.legend();ax.grid(alpha=.2)
fig.savefig(OUT/'scene_coverage.png',dpi=160);plt.close(fig)
print(json.dumps({k:v['all'] for k,v in report.items()}),flush=True)
