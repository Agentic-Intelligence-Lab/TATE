"""Rebuild only cola phase caches after diagnosing a compressed recording tail."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.run_piper_three_tasks import BASE,read,write,sha,pack

work=BASE/'cola';geo=read(work/'geometry.json')
backup=work/'phase4_diagnostic_backup';backup.mkdir(exist_ok=True)
for name in ['results.json','kinematic_diagnostics.json','model_validation.json','independent_validation.json']:
    path=work/name
    if path.exists() and not (backup/name).exists():(backup/name).write_bytes(path.read_bytes())
for rec in geo['records']:
    for side,a in rec['arms'].items():
        path=Path(a['native']);old=np.load(path);values={key:old[key] for key in old.files}
        row=pack('cola',side,rec['episode'],values['times'],values['pose_xyzw'],values['valid'],values['gripper_binary'],a['frame'])
        assert len(row['events'])==3 and len(row['all_events'])==4
        values.update(phase=row['phase'],gridt=row['gridt'],p=row['p'],r=row['r'])
        np.savez_compressed(path,**values);a['sha256']=sha(path)
geo['spec']['phase_anchor_policy']='first open, first close, first release; final recording-end close is retained but not an anchor'
write(work/'geometry.json',geo)
write(work/'phase_policy.json',dict(task='cola',source_and_target_same_policy=True,task_events_used=[0,1,2],recording_end_close_retained_in_gripper=True,reason='Fourth close can be 1-3 frames before EOF; using it as an anchor compresses the return phase',source_and_target_ids_unchanged=True))
(work/'results.json').unlink()
print('COLA PHASE CACHES UPDATED',len(geo['records']),flush=True)
