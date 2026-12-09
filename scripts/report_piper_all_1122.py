"""Collect current per-arm r50 diagnostics across all Piper task batches."""
import csv
import json
from pathlib import Path

ROOT=Path('/mnt/data/xule/TATE');OUT=ROOT/'outputs/piper_tasks_1122'
sources=[('cube',ROOT/'outputs/piper_cube_1106_tcp145/results.json'),('bowl',ROOT/'outputs/piper_tasks_1112/bowl/results.json'),('hanging',ROOT/'outputs/piper_tasks_1112/hanging/results.json'),('cola',ROOT/'outputs/piper_tasks_1112/cola/results.json'),('drawer',OUT/'drawer/results.json'),('bowl_1118',OUT/'bowl_1118/results.json')]
rows=[]
for task,path in sources:
    result=json.loads(path.read_text())
    for r in result['runs']:
        if r['real_count']!=50 or r['cohort']!='all_scene_neighbors' or r['method'] not in ['normalized','tray_normalized']:continue
        row=dict(task=task,side=r.get('side','right'),ego_count=r['n'],calibration_real_count=50,healthy_real_count=result['healthy_piper'],independent_holdout_references=r.get('unique_real_references',r.get('unique_heldout_references')),dtw_pos_mm=r['dtw_pos_mm'],dtw_rot_deg=r['dtw_rot_deg'],grasp_pos_mm=r['grasp_pos_mm'],grasp_rot_deg=r['grasp_rot_deg'],paired_ground_truth=False,source=str(path))
        rows.append(row)
with (OUT/'all_tasks_r50.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(OUT/'all_tasks_r50.json').write_text(json.dumps(dict(reference_point='grasp_center_tcp',tool_offset_m=.145,warning='Unpaired heldout scene-neighbor diagnostics, not ground-truth accuracy; batches have different scene coverage and reference sets',rows=rows),indent=2)+'\n')
print(json.dumps(rows,indent=2))
