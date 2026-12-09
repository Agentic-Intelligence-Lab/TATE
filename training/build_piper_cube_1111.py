"""Generate the nine nested Piper cube 1111 recipes using the measured TCP."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq
from correction.piper_tcp import tool_config
from training import build_piper_cube_cotrain as build

ROOT=Path('/mnt/data/xule/TATE')
WORK=ROOT/'outputs/piper_cube_1106_tcp145'
RECIPES=[(100,0,False),(50,50,False),(20,80,False),(0,100,False),
         (50,50,True),(20,80,True),(0,100,True),(50,0,False),(20,0,False)]


def validate_relationships():
    selection=build.read(WORK/'cotrain_selection.json')
    ro,eo=selection['real_order'],selection['ego_order']
    assert set(ro[:20])<set(ro[:50])<set(ro[:100])
    assert set(eo[:50])<set(eo[:80])<set(eo[:100])
    assert ro[:50]==build.read(WORK/'split.json')['target']['50']['train_episodes']
    manifests={};shared_payload={};checked=0
    for nr,ne,none in RECIPES:
        name=build.dataset_name(nr,ne,none);root=build.OUT/name
        manifest=build.read(root/'dataset_manifest.json');manifests[name]=manifest
        assert manifest['status']=='validated' and manifest['recipe']==dict(real=nr,ego=ne)
        records=manifest['sources']
        assert [r['episode'] for r in records if r['domain']=='real']==ro[:nr]
        assert [r['episode'] for r in records if r['domain']=='ego']==eo[:ne]
        info=build.read(root/'meta/info.json')
        assert info['total_episodes']==nr+ne and info['splits']=={'train':f'0:{nr+ne}'}
        assert info['cross_embodiment']['tool_transform']==tool_config()
        assert info['cross_embodiment']['reference_point']=='grasp_center_tcp'
        for i,rec in enumerate(records):
            table=pq.read_table(root/f'data/chunk-000/file-{i:03d}.parquet')
            state=np.asarray(table['observation.state'].to_pylist(),np.float32)
            action=np.asarray(table['action'].to_pylist(),np.float32)
            key=(rec['domain'],rec['episode'],'raw' if none and rec['domain']=='ego' else 'standard')
            digest=hashlib.sha256(state.tobytes()+action.tobytes()).hexdigest()
            if key in shared_payload:assert digest==shared_payload[key],(name,key)
            else:shared_payload[key]=digest
            if rec['domain']=='real':assert rec['coordinate_frame']=='piper_right_base'
            checked+=1
    result=dict(status='passed',datasets=len(manifests),episode_payloads_checked=checked,
                real20_subset_real50_subset_real100=True,ego50_subset_ego80_subset_ego100=True,
                matched_real_selection_for_mixed_and_real_only=True,
                none_and_corrected_same_source_ids=True,shared_source_labels_identical=True,
                real20=ro[:20],real50=ro[:50],real100=ro[:100],ego50=eo[:50],ego80=eo[:80],ego100=eo[:100])
    build.write(WORK/'recipe_relationship_validation.json',result)
    for name in manifests:build.write(build.OUT/name/'recipe_relationship_validation.json',result)
    print('RELATIONSHIPS PASSED',checked,flush=True)


def main():
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    build.WORK=WORK
    build.RECIPES=RECIPES
    build.MAX_EGO=100
    build.DATASET_LABEL='piper_cube_1111'
    build.EGO_FIRST_NAMING=True
    build.VIDEO_WORK=ROOT/'outputs/piper_cube_1106'
    build.EXPECTED_TOOL_CONFIG=tool_config()
    build.run()
    try:
        validate_relationships()
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        command=[str(ROOT/'thirdparty/openpi/.venv/bin/python'),'-u','scripts/validate_piper_cotrain_loader.py','--work-dir',str(WORK)]
        with (WORK/'cotrain_loader.log').open('a') as log:
            subprocess.run(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,check=True)
        status=build.read(WORK/'cotrain_status.json');assert status['state']=='complete'
        status.update(recipe_relationship_validation='passed',reference_point='grasp_center_tcp',tool_offset_m=.145)
        build.write(WORK/'cotrain_status.json',status)
        print('ALL NINE DATASETS COMPLETE',flush=True)
    except Exception:
        build.write(WORK/'cotrain_status.json',dict(state='failed',traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
