"""Build seven 1021 cube datasets using the existing cotrain DatasetWriter.

Ego labels are native-frame EEF (no IK/FK roundtrip). Calibration uses only the
20 requested basis episodes; per-phase coordinate medians match the pilot.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import hashlib
import json
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from training import build_arx_cotrain_datasets as builder

BASIS_IDS = [i for i in range(25) if i not in [4,9,14,19,24]]


def phase(values, valid, times):
    indices=np.flatnonzero(valid);events=[];previous=None
    if len(indices)<2: raise ValueError('Too few valid observations')
    for i in indices:
        state=int(values[i,15])
        if previous is not None and state!=int(values[previous,15]):
            if times[i]-times[previous]>.25: raise ValueError('Ambiguous gripper event')
            events.append(i)
        previous=i
    if [int(values[i,15]) for i in events]!=[0,1,0]:
        raise ValueError(f'Expected open-close-open, got {[(int(i),int(values[i,15])) for i in events]}')
    knots=times[[indices[0],*events,indices[-1]]]
    if np.any(np.diff(knots)<=0):raise ValueError('Invalid phase boundaries')
    native=np.interp(times,knots,np.arange(5))
    grid_times=np.interp(np.linspace(0,4,81),np.arange(5),knots)
    points=np.column_stack([np.interp(grid_times,times[indices],values[indices,k]) for k in [8,9,10]])
    return native,points


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data-root',type=Path,default=Path('/mnt/data/xule/Data_TATE_1021'))
    parser.add_argument('--work-root',type=Path,default=builder.REPO_ROOT/'outputs/cube_cotrain_1021')
    parser.add_argument('--output-root',type=Path,default=builder.OUTPUT_ROOT/'local')
    args=parser.parse_args();work=args.work_root;work.mkdir(parents=True,exist_ok=True)
    fk=builder.ArxForwardKinematics(builder.DEFAULT_SCENE,builder.DEFAULT_CALIBRATION)
    mask=builder.eef_mask(('right',));cache={}

    def real(name,episode):
        key=(name,episode)
        if key in cache:return cache[key]
        root=args.data_root/name;p=root/f'data/chunk-000/file-{episode:03d}.parquet'
        table=pq.read_table(p);assert builder.source_episode_index(table,p)==episode
        state=builder.apply_arm_mask(builder.joints_to_eef(np.asarray(table['observation.state'].to_pylist()),fk),mask)
        row=dict(domain='real',root=root,episode=episode,values=state,valid=np.ones(len(state),bool),
                 times=np.asarray(table['timestamp'].to_pylist()),frames=np.asarray(table['frame_index'].to_pylist()),
                 input_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        cache[key]=row;return row

    def ego(group,episode):
        raw_name='cube_ego_overlap' if group=='overlap' else 'cube_arxego_expanded'
        search=work/'preprocess' if group=='overlap' else builder.REPO_ROOT/'outputs/expanded_cube_20261023/preprocess'
        paths=list(search.glob(f'*/artifacts/eef/*/episode_{episode:06d}/eef_raw.json'))
        if len(paths)!=1:raise ValueError(f'{group}/{episode}: expected one EEF, got {len(paths)}')
        path=paths[0];data=json.loads(path.read_text());root=args.data_root/raw_name
        table=pq.read_table(root/f'data/chunk-000/file-{episode:03d}.parquet')
        assert len(table)==len(data['frames'])
        values=np.tile(np.r_[builder.CANONICAL_ARM,builder.CANONICAL_ARM],(len(table),1));valid=np.zeros(len(table),bool)
        for i,f in enumerate(data['frames']):
            h=f.get('hand_r')
            if h is None or not h.get('valid',True):continue
            pose=np.asarray(h['tcp_pose_eef_frame']);values[i,8:11]=pose[:3,3];values[i,11:15]=Rotation.from_matrix(pose[:3,:3]).as_quat();values[i,15]=h['grasp_state'];valid[i]=True
        values[:,11:15]=builder.continuous_quaternions(values[:,11:15])
        row=dict(domain='ego',root=root,episode=episode,values=values,valid=valid,
                 times=np.asarray(table['timestamp'].to_pylist()),frames=np.asarray(table['frame_index'].to_pylist()),
                 eef_path=str(path),input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        row['phase'],row['grid']=phase(values,valid,row['times'])
        return row

    basis=[real('cube_arx_basis',i) for i in BASIS_IDS]
    basis_grid=np.array([phase(r['values'],r['valid'],r['times'])[1] for r in basis])
    groups={name:[ego(name,i) for i in (range(50) if name=='overlap' else range(0,100,2))] for name in ['overlap','expanded']}
    models={}
    for group,rows in groups.items():
        shift=np.median(basis_grid,axis=0)-np.median(np.array([r['grid'] for r in rows]),axis=0)
        models[group]=dict(method='shared_phase_coordinate_median_translation',basis_episode_ids=BASIS_IDS,
                           ego_episode_ids=[r['episode'] for r in rows],translation_m=shift.tolist(),
                           phase_grid=np.linspace(0,4,81).tolist(),orientation='unchanged',native_interpolation='linear offset',
                           source_fingerprints=[r['input_sha256'] for r in basis+rows])
        builder.write_json(work/f'{group}_r20_translation.json',models[group])
        for row in rows:
            corrected=row['values'].copy()
            corrected[:,8:11]+=np.column_stack([np.interp(row['phase'],np.linspace(0,4,81),shift[:,j]) for j in range(3)])
            row['corrected']=corrected
    datasets=[('cube_basis_r20',basis,None),
              ('cube_overlap_r70',basis+[real('cube_arx_overlap',i) for i in range(50)],None),
              ('cube_overlap_e50r20_tate',groups['overlap']+basis,'overlap'),
              ('cube_overlap_e50r20_none',groups['overlap']+basis,None),
              ('cube_expanded_e50r20_tate',groups['expanded']+basis,'expanded'),
              ('cube_expanded_e50r20_none',groups['expanded']+basis,None),
              ('cube_expanded_r70',basis+[real('cube_arxego_expanded',i) for i in range(1,100,2)],None)]
    # Preserve invalid masks and existing contiguous-run policy; do not invent labels.
    preflight={name:[dict(episode=r['episode'],root=str(r['root']),valid_frames=int(r['valid'].sum()),
                         frames=len(r['valid']),runs=len(builder.contiguous_runs(np.flatnonzero(r['valid'][:-1]&r['valid'][1:])))) for r in rows] for name,rows,_ in datasets}
    builder.write_json(work/'preflight.json',preflight)
    summaries=[]
    for name,rows,correction in datasets:
        output=args.output_root/name
        if output.exists():
            provenance=builder.read_json(output/'cube_1021_manifest.json')
            if provenance['status']!='validated':raise ValueError(f'Unvalidated existing output {output}')
            summaries.append(provenance['summary']);continue
        staging=output.with_name(output.name+'.building')
        info=builder.read_json(rows[0]['root']/'meta/info.json')
        assert all(builder.read_json(r['root']/'meta/info.json')['fps']==info['fps'] for r in rows)
        spec=builder.TaskSpec(name,'direct_eef','phase_translation' if correction else 'none',
                             'pick the cube and stack it on the blue plate',('right',),args.data_root/'cube_arx_basis')
        writer=builder.DatasetWriter(staging,info,spec,'train','nodropout','head',
             [r['episode'] for r in rows if r['domain']=='ego'],[r['episode'] for r in rows if r['domain']=='real'],mask,
             'explicit 1021 source selection; all train',False)
        provenance=[]
        for row in rows:
            values=row['corrected'] if correction and row['domain']=='ego' else row['values']
            for run in builder.contiguous_runs(np.flatnonzero(row['valid'][:-1]&row['valid'][1:])):
                writer.add(source=row['domain'],source_root=row['root'],source_episode=row['episode'],selected=run,
                    source_length=len(values),state=values[run],action=values[run+1],source_frame_index=row['frames'][run],
                    image_mask=np.tile([1,0,0] if row['domain']=='ego' else [1,1,1],(len(run),1)).astype(bool))
                provenance.append(dict(root=str(row['root']),episode=row['episode'],domain=row['domain'],input_sha256=row['input_sha256'],eef_path=row.get('eef_path')))
        summary=writer.finish();summary['dataset']=str(output)
        meta=builder.read_json(staging/'meta/info.json');meta['total_videos']=3*meta['total_episodes'];builder.write_json(staging/'meta/info.json',meta)
        cp=builder.read_json(staging/'cotrain_provenance.json');cp.update(correction=str(work/f'{correction}_r20_translation.json') if correction else None,
            cube_1021_sources=provenance,ego_label_source='direct WiLoR EEF without IK',orientation_correction=False)
        builder.write_json(staging/'cotrain_provenance.json',cp)
        for episode,p in enumerate(sorted((staging/'data').rglob('*.parquet'))):
            tab=pq.read_table(p);s=np.asarray(tab['observation.state'].to_pylist());a=np.asarray(tab['action'].to_pylist())
            assert np.isfinite(s).all() and np.isfinite(a).all()
            assert np.array_equal(a[:-1],s[1:])
            assert np.allclose(np.linalg.norm(s[:,11:15],axis=1),1,atol=1e-5)
            assert set(np.unique(s[:,15])).issubset({0.,1.})
            assert not np.asarray(tab['policy.state_mask'].to_pylist())[:,:8].any()
            assert len(np.unique(tab['episode_index'].to_pylist()))==1
            for key in builder.VIDEO_KEYS:
                video=staging/'videos'/key/'chunk-000'/f'file-{episode:03d}.mp4';assert video.is_file() and video.stat().st_size>0
        manifest=dict(status='validated',summary=summary,requested_source_episodes=len(rows),basis_episode_ids=BASIS_IDS,
                      correction=models[correction] if correction else None,sources=provenance)
        builder.write_json(staging/'cube_1021_manifest.json',manifest)
        staging.rename(output);summaries.append(summary);print(json.dumps(summary),flush=True)
    builder.write_json(work/'datasets_summary.json',summaries)


if __name__=='__main__':main()
