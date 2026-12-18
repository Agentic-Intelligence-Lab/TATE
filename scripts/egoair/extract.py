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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('episodes',nargs='*',type=Path)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--root',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--weights',required=True)
    parser.add_argument('--stride',type=int,default=2)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error('stride must be positive')
    if args.manifest:
        if args.episodes or not args.root:
            parser.error('use --root and --manifest together without positional episodes')
        groups = json.loads(args.manifest.read_text())
        names = [name for group in groups.values() for name in group]
        if any(Path(n).name!=n or not n.startswith('episode_') for n in names):
            parser.error('expected episode directory names')
        args.episodes = [args.root/name for name in names]
    if not args.episodes:
        parser.error('no episodes')
    import torch
    from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline
    cv2.setNumThreads(2)
    model = WiLorHandPose3dEstimationPipeline(device=torch.device('cuda'),dtype=torch.float16,
        verbose=False,focal_length=400*256/960,wilor_pretrained_dir=args.weights)
    args.out.mkdir(parents=True,exist_ok=True)
    for root in args.episodes:
        result = reconstruct(Episode(root),model,args.stride)
        dest = args.out/(root.name+'.npz')
        temp = dest.with_suffix('.part.npz')
        np.savez_compressed(temp,**result)
        temp.replace(dest)
        print(root.name,len(result['valid']),result['valid'].sum(0),flush=True)


if __name__ == '__main__':
    main()
