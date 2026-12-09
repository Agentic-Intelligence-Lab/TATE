"""Independent label, cohort, temporal and video checks for 1021 exports."""
import json
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT=Path('/mnt/data/xule/TATE/outputs/lerobot/local')
NAMES=['cube_basis_r20','cube_overlap_r70','cube_overlap_e50r20_tate','cube_overlap_e50r20_none',
       'cube_expanded_e50r20_tate','cube_expanded_e50r20_none','cube_expanded_r70']
excluded={4,9,14,19,24}
reports=[]
for name in NAMES:
    root=ROOT/name;manifest=json.loads((root/'cube_1021_manifest.json').read_text())
    sources=manifest['sources'];expected=20 if name=='cube_basis_r20' else 70
    assert len(sources)==expected,(name,'episode count',len(sources))
    assert manifest['summary']['episodes']==expected
    basis=[r['episode'] for r in sources if Path(r['root']).name=='cube_arx_basis']
    assert sorted(basis)==[i for i in range(25) if i not in excluded]
    ego=[r for r in sources if r['domain']=='ego']
    assert len(ego)==(50 if '_e50' in name else 0)
    if ego: assert {Path(r['root']).name for r in ego}==({'cube_ego_overlap'} if 'overlap' in name else {'cube_arxego_expanded'})
    if name=='cube_expanded_r70':
        assert sorted(r['episode'] for r in sources if Path(r['root']).name=='cube_arxego_expanded')==list(range(1,100,2))
    total=0
    for i,source in enumerate(sources):
        t=pq.read_table(root/f'data/chunk-000/file-{i:03d}.parquet');n=len(t);total+=n
        s=np.asarray(t['observation.state'].to_pylist());a=np.asarray(t['action'].to_pylist())
        domain=np.asarray(t['policy.domain']);assert np.all(domain==(0 if source['domain']=='ego' else 1))
        image=np.asarray(t['policy.image_mask'].to_pylist());assert np.all(image==([1,0,0] if source['domain']=='ego' else [1,1,1]))
        assert np.array_equal(a[:-1],s[1:])
        assert np.array_equal(np.asarray(t['frame_index']),np.arange(n))
        assert np.allclose(np.asarray(t['timestamp']),np.arange(n)/30,atol=1e-6)
        assert np.array_equal(np.asarray(t['policy.source_episode_index']),np.full(n,source['episode']))
        for side in ['head','left','right']:
            p=root/f'videos/observation.images.{side}/chunk-000/file-{i:03d}.mp4'
            cap=cv2.VideoCapture(str(p));assert cap.isOpened(),str(p)
            count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
            ok,frame=cap.read();cap.release();assert ok and frame is not None
            assert count==n+1,(str(p),count,n);assert abs(fps-30)<.01
        if name.endswith('_tate'):
            other=ROOT/name.replace('_tate','_none')
            u=pq.read_table(other/f'data/chunk-000/file-{i:03d}.parquet')
            us=np.asarray(u['observation.state'].to_pylist());ua=np.asarray(u['action'].to_pylist())
            assert len(u)==n
            for key in ['policy.source_frame_index','policy.image_mask','policy.state_mask','policy.action_mask']:
                assert t[key].to_pylist()==u[key].to_pylist()
            if source['domain']=='real':assert np.array_equal(s,us) and np.array_equal(a,ua)
            else:
                assert np.array_equal(s[:,11:],us[:,11:]) and np.array_equal(a[:,11:],ua[:,11:])
                assert np.array_equal(s[:,:8],us[:,:8])
                assert np.max(np.abs(s[:,8:11]-us[:,8:11]))>1e-5
    assert total==manifest['summary']['frames']
    reports.append(dict(dataset=name,episodes=expected,frames=total,ego=len(ego),real=expected-len(ego),videos_checked=expected*3))
output=Path('/mnt/data/xule/TATE/outputs/cube_cotrain_1021/verification.json')
output.write_text(json.dumps(dict(status='passed',datasets=reports),indent=2));print(output.read_text())
