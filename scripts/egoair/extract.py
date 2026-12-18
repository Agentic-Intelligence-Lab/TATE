"""Reconstruct both hands from EgoAir RGB-left without changing source files."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from preprocess.Hand2Gripper import FingerCenter, debounce_grasp
from scripts.egoair.geometry import Episode


def reconstruct(ep, model, stride):
    ids = np.arange(0,len(ep.rgb),stride)
    cameras = ep.cameras()[ids]
    hands = np.full((len(ids),2,4,4),np.nan)
    joints = np.full((len(ids),2,21,3),np.nan)
    ratios = np.full((len(ids),2),np.nan)
    states = np.full((len(ids),2),-1,dtype=np.int8)
    converters = [FingerCenter(.85,.90) for _ in range(2)]
    for j,(i,img) in enumerate(ep.frames(stride)):
        seen = set()
        for det in model.predict(img,hand_conf=.3):
            side = int(det['is_right'] >= .5)
            pred = det.get('wilor_preds')
            if side in seen or pred is None:
                continue
            xyz = np.asarray(pred['pred_keypoints_3d'][0],float) + pred['pred_cam_t_full'][0]
            if not .05 < xyz[0,2] < 3:
                continue
            # MANO to the aria_humanego_21 order used by Hand2Gripper.
            points = xyz[[4,8,12,16,20,0,2,3,5,6,7,9,10,11,13,14,15,17,18,19,0]]
            points[20] = xyz[[0,5,9]].mean(0)
            target = converters[side].from_hand_record({'keypoints_3d_cam':points},bool(side))
            if target is None:
                continue
            hands[j,side] = target.T_hand_in_cam
            joints[j,side] = xyz
            states[j,side] = target.grasp_state
            ratios[j,side] = target.grasp_ratio
            seen.add(side)
    for side in range(2):
        seq = [None if v<0 else int(v) for v in states[:,side]]
        smooth,_ = debounce_grasp(seq,max(2,round(20/stride)))
        states[:,side] = [-1 if v is None else v for v in smooth]
    world = cameras[:,None] @ hands
    return dict(frame_index=ids,timestamp_us=ep.rgb[ids],T_world_camera=cameras,
                T_camera_hand=hands,T_world_hand=world,joints_camera=joints,
                valid=np.isfinite(world).all((2,3)),grasp=states,ratio=ratios)


def eef_sidecar(result):
    """Express the reconstructed gripper TCP in one fixed frame per recording."""
    ts = result["timestamp_us"]
    cameras = result["T_world_camera"]
    tracked = np.flatnonzero(np.isfinite(cameras).all(axis=(1, 2)))
    if len(ts) < 2 or not len(tracked):
        raise ValueError("Need two sampled frames and a tracked camera pose")
    initial = np.linalg.inv(cameras[tracked[0]])
    poses = initial @ result["T_world_hand"]
    frames = []
    for j, t in enumerate(ts):
        frame = {"timestamp_s": float(t - ts[0]) * 1e-6,
                 "frame_index": int(result["frame_index"][j])}
        for k, key in enumerate(("hand_l", "hand_r")):
            if result["valid"][j, k]:
                frame[key] = {"tcp_pose_eef_frame": poses[j, k].tolist(),
                              "eef_frame": "egoair_initial_camera",
                              "pose_semantics": "robot_tcp",
                              "grasp_state": int(result["grasp"][j, k])}
        frames.append(frame)
    return {"schema": "tate.dual_arm_eef", "schema_version": 2,
            "eef_coordinate_convention": {"pose_semantics": "robot_tcp"},
            "fps": float(1e6 / np.median(np.diff(ts))), "frames": frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episodes', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--weights', default='models/wilor_mini')
    parser.add_argument('--stride', type=int, default=2)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error('stride must be positive')
    if len({p.name for p in args.episodes}) != len(args.episodes):
        parser.error('episode directory names must be unique')
    import torch
    from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline
    cv2.setNumThreads(2)
    model = WiLorHandPose3dEstimationPipeline(device=torch.device('cuda'),dtype=torch.float16,
        verbose=False,focal_length=400*256/960,wilor_pretrained_dir=args.weights)
    args.out.mkdir(parents=True,exist_ok=True)
    for root in args.episodes:
        result = reconstruct(Episode(root),model,args.stride)
        eef = eef_sidecar(result)
        dest = args.out/(root.name+'.npz')
        temp = dest.with_suffix('.part.npz')
        np.savez_compressed(temp,**result)
        temp.replace(dest)
        (args.out / (root.name + '.json')).write_text(json.dumps(eef, allow_nan=False))
        print(root.name,len(result['valid']),result['valid'].sum(0),flush=True)


if __name__ == '__main__':
    main()
