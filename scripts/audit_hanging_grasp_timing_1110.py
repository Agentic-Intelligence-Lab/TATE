"""Measure command/feedback/exported grasp timing and capture frame strips."""
import json
import sys
from pathlib import Path
ROOT = Path('/mnt/data/xule/TATE')
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluation.loaders.eef_json import load_eef_json

OUT = ROOT/'outputs/hanging_1106_diagnosis_1110'


def close_frame(gripper, threshold):
    indices = np.flatnonzero(np.diff((gripper > threshold).astype(int)) > 0)
    return int(indices[0]+1) if len(indices) else None


def first_sustained_lift(z, start, stop, height=.01):
    bottom = start+int(np.argmin(z[start:stop]))
    candidates = np.flatnonzero(z[bottom:stop] > z[bottom]+height)+bottom
    for idx in candidates:
        if idx+3 <= stop and np.all(z[idx:idx+3] > z[bottom]+height):
            return bottom, int(idx)
    return bottom, None


def summarize(rows):
    result = {}
    for key in rows[0]:
        if key in ['episode', 'domain']:
            continue
        x = np.asarray([r[key] for r in rows if r.get(key) is not None], float)
        if not len(x):
            result[key] = None
            continue
        result[key] = dict(mean=float(x.mean()), min=float(x.min()), median=float(np.median(x)),
                           p10=float(np.quantile(x, .1)), p90=float(np.quantile(x, .9)), max=float(x.max()))
    return result


def main():
    summaries = {}
    for task, batch in [('hanging', '1106'), ('hanging', '1103'), ('cube', '1106'), ('bowl', '1106')]:
        src = ROOT.parent/'Data_TATE_1103'/(task+'_'+batch if batch=='1106' else task+batch)
        cal = ROOT/f'outputs/scenebridge_{batch}'/task
        if (cal/'pairing.json').exists():
            pairs = json.loads((cal/'pairing.json').read_text())['pairs']
        else:
            pairs = [dict(real_episode=i*2, ego_episode=i*2+1) for i in range(120)]
        rows, ego_rows = [], []
        aligned = []
        for pair in pairs:
            ep = pair['real_episode']
            tab = pq.read_table(src/f'data/chunk-000/file-{ep:03d}.parquet')
            state = np.asarray(tab['observation.state'].to_pylist())
            action = np.asarray(tab['action'].to_pylist())
            values = np.load(cal/f'real_native/episode_{ep:06d}.npz')['values']
            th = -2.6 if task=='cube' else -1.65
            c = close_frame(state[:, 13], th)
            command = close_frame(action[:, 13], th)
            c26 = close_frame(state[:, 13], -2.6)
            opening = int(np.flatnonzero(np.diff((state[:, 13] > th).astype(int)) < 0)[0]+1)
            start, stop = max(0, c-24), min(len(values), c+45)
            bottom, lift = first_sustained_lift(values[:, 10], start, stop)
            row = dict(episode=ep, close_frame=c, command_close_frame=command,
                       feedback_minus_command_frames=None if command is None else c-command,
                       export_next_state_minus_raw_command_frames=None if command is None else c-1-command,
                       close_threshold_minus_deploy_frames=None if c26 is None else c-c26,
                       no_close_transition_at_deploy_threshold=int(c26 is None),
                       pregrasp_open_min_raw=float(state[opening:c, 13].min()),
                       source_action_matches_next_feedback=bool(np.array_equal(action[:-1], state[1:])),
                       grasp_bottom_frame=bottom, lift_10mm_frame=lift,
                       lift_minus_close_frames=None if lift is None else lift-c,
                       close_height_above_bottom_mm=float((values[c, 10]-values[bottom, 10])*1000),
                       close_raw_grip=float(state[c, 13]))
            for offset in [-6, 0, 6, 12]:
                idx = min(max(c+offset, 0), len(values)-1)
                row[f'z_relative_bottom_at_close{offset:+}_mm'] = float((values[idx, 10]-values[bottom, 10])*1000)
            rows.append(row)
            if start <= c-24 and stop >= c+44:
                aligned.append((values[c-24:c+44, 10]-values[bottom, 10])*1000)
            arm = load_eef_json(cal/f"r50/corrected_eef/episode_{pair['ego_episode']:06d}.json", pair['ego_episode']).sides['right']
            ec = close_frame(arm.gripper_binary, .5)
            eb, el = first_sustained_lift(arm.position[:, 2], max(0, ec-24), min(len(arm.position), ec+45))
            ego_rows.append(dict(episode=pair['ego_episode'], close_height_above_bottom_mm=float((arm.position[ec, 2]-arm.position[eb, 2])*1000), lift_minus_close_frames=None if el is None else el-ec))
        label = task+'_'+batch
        summaries[label] = dict(real=summarize(rows), ego_corrected=summarize(ego_rows),
                               real_lift_before_or_at_close=sum(r['lift_minus_close_frames'] is not None and r['lift_minus_close_frames']<=0 for r in rows),
                               ego_lift_before_or_at_close=sum(r['lift_minus_close_frames'] is not None and r['lift_minus_close_frames']<=0 for r in ego_rows))
        (OUT/(label+'_grasp_timing.json')).write_text(json.dumps(dict(real=rows, ego_corrected=ego_rows), indent=2)+'\n')
        (OUT/'grasp_timing_summary.json').write_text(json.dumps(summaries, indent=2)+'\n')
        x = np.arange(-24, 44)/30
        array = np.array(aligned)
        plt.plot(x, np.median(array, axis=0), label=label)
        if label=='hanging_1106':
            plt.fill_between(x, np.quantile(array, .1, axis=0), np.quantile(array, .9, axis=0), alpha=.15)
            strips = []
            for ep in [0, 50, 100, 150]:
                row = next(r for r in rows if r['episode']==ep)
                c = row['close_frame']
                images = []
                cap = cv2.VideoCapture(str(src/f'videos/observation.images.head/chunk-000/file-{ep:03d}.mp4'))
                for offset in [-12, -6, 0, 6, 12, 18]:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, c+offset)
                    ok, im = cap.read()
                    assert ok
                    cv2.putText(im, f'ep{ep} close{offset:+} f{c+offset}', (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .62, (0, 0, 255), 2)
                    images.append(cv2.resize(im, (320, 240)))
                cap.release()
                strips.append(np.hstack(images))
            cv2.imwrite(str(OUT/'hanging_grasp_frame_strip.jpg'), np.vstack(strips))
        print('TIMING', label, summaries[label]['real_lift_before_or_at_close'], summaries[label]['ego_lift_before_or_at_close'], flush=True)
    plt.axvline(0, color='black', linestyle='--', label='exported grasp close event')
    plt.xlabel('Time relative to feedback close label (s)')
    plt.ylabel('TCP height above local grasp minimum (mm)')
    plt.legend();plt.grid(alpha=.2);plt.tight_layout();plt.savefig(OUT/'grasp_lift_timing.png', dpi=160)


if __name__ == '__main__':
    main()
