"""Plot fixed random development examples from saved pilot predictions."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'outputs/expanded_cube_visualization'
data = json.loads((ROOT / 'data.json').read_text())
colors = dict(raw='#d97706', corrected='#2563eb', gt='#15803d')
labels = dict(raw='Raw ego', corrected='Corrected', gt='Adjacent robot GT')
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white'})
summary=[]
fig = plt.figure(figsize=(16, 10), layout='constrained')
for column, row in enumerate(data['rows']):
    curves = {key: np.asarray(row[key])*100 for key in colors}
    errors = {key: np.linalg.norm(curves[key]-curves['gt'],axis=1) for key in ['raw','corrected']}
    mask=np.asarray(row['gt_valid'])
    stats=dict(ego=row['ego_episode'],gt=row['gt_episode'],
               **{key:dict(path_cm=float(errors[key][mask].mean()),grasp_cm=float(errors[key][40]),release_cm=float(errors[key][60])) for key in errors})
    summary.append(stats)

    def draw3(ax):
        for key,p in curves.items():
            ax.plot(*p.T,color=colors[key],lw=2,label=labels[key],alpha=.9)
            ax.scatter(*p[40],color=colors[key],marker='o',s=45,edgecolors='white',linewidths=.7)
            ax.scatter(*p[60],color=colors[key],marker='^',s=55,edgecolors='white',linewidths=.7)
        points=np.concatenate(list(curves.values()));center=(points.max(0)+points.min(0))/2
        radius=max(np.ptp(points,axis=0))/2*1.08
        ax.set(xlim=(center[0]-radius,center[0]+radius),ylim=(center[1]-radius,center[1]+radius),zlim=(center[2]-radius,center[2]+radius),xlabel='X (cm)',ylabel='Y (cm)',zlabel='Z (cm)')
        ax.set_box_aspect([1,1,1]);ax.view_init(elev=24,azim=-62)
        ax.set_title(f"Ego {row['ego_episode']:03d} / GT {row['gt_episode']:03d}\n3D trajectory (equal axis scale)")

    def drawerror(ax):
        x=np.linspace(0,4,81)
        for key,e in errors.items():
            ax.plot(x,np.where(mask,e,np.nan),color=colors[key],lw=2,label=labels[key])
        ax.axvline(2,color='#777',ls=':',lw=1);ax.axvline(3,color='#777',ls=':',lw=1)
        ax.set(xticks=range(5),xticklabels=['Start','Open','Grasp','Release','End'],ylabel='Position error to GT (cm)',ylim=(0,None))
        ax.grid(alpha=.2)
        ax.set_title(f"Mean path: {stats['raw']['path_cm']:.2f} → {stats['corrected']['path_cm']:.2f} cm\nGrasp: {stats['raw']['grasp_cm']:.2f} → {stats['corrected']['grasp_cm']:.2f} | Release: {stats['raw']['release_cm']:.2f} → {stats['corrected']['release_cm']:.2f}")

    draw3(fig.add_subplot(2,3,column+1,projection='3d'))
    drawerror(fig.add_subplot(2,3,column+4))
    detail=plt.figure(figsize=(12,10),layout='constrained')
    draw3(detail.add_subplot(2,2,1,projection='3d'))
    for index,axes in [(2,(0,1)),(3,(0,2))]:
        ax=detail.add_subplot(2,2,index)
        for key,p in curves.items():
            ax.plot(p[:,axes[0]],p[:,axes[1]],color=colors[key],lw=2,label=labels[key])
            ax.scatter(p[40,axes[0]],p[40,axes[1]],color=colors[key],marker='o',s=45)
            ax.scatter(p[60,axes[0]],p[60,axes[1]],color=colors[key],marker='^',s=55)
        ax.set_aspect('equal',adjustable='datalim');ax.set(xlabel='XYZ'[axes[0]]+' (cm)',ylabel='XYZ'[axes[1]]+' (cm)',title='XY projection' if index==2 else 'XZ projection');ax.grid(alpha=.2)
        if index==2:ax.legend()
    drawerror(detail.add_subplot(2,2,4))
    detail.suptitle(f"Shared phase translation | Ego {row['ego_episode']:03d}, adjacent GT {row['gt_episode']:03d}\n81 phase samples; circles = grasp, triangles = release; position only",fontsize=14)
    detail.savefig(ROOT/f"ego_{row['ego_episode']:03d}.png",dpi=160)
    plt.close(detail)
fig.legend([plt.Line2D([],[],color=colors[k],lw=3) for k in colors],[labels[k] for k in colors],loc='outside lower center',ncol=3,frameon=False)
fig.suptitle('Shared phase translation — 3 random development examples\nSeed 2026102303 | 81 phase samples | circles: grasp; triangles: release | position only',fontsize=16)
fig.savefig(ROOT/'overview.png',dpi=160)
fig.savefig(ROOT/'overview.pdf')
(ROOT/'metrics.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
