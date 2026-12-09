"""Reconstruct WiLoR trajectories from RGB video and optionally render the cache."""

import os
from typing import Optional

import cv2
import numpy as np
import yaml

from preprocess.video_types import AriaCam, AriaCamData
from preprocess.PipelineIO import build_wilor_cache, select_intrinsics, write_json
from preprocess.WiLoRHands import WiLoRHandsGenerator
from utils.utils_math import time_it


def _load_master_cfg(cfg_path: str) -> dict:
    if not cfg_path or not os.path.exists(cfg_path):
        return {}
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve_cfg_path(master_cfg: dict, key: str, fallback: str) -> str:
    path = master_cfg.get(key, fallback)
    if os.path.exists(path):
        return path
    candidate = os.path.normpath(os.path.join(os.path.dirname(fallback), os.path.basename(path)))
    return candidate if os.path.exists(candidate) else path


def _cfg_get(cfg: dict, *keys):
    value = cfg
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _first_cfg_value(cfg: dict, paths):
    for path in paths:
        value = _cfg_get(cfg, *path)
        if value is not None and value != "":
            return value
    return None


def _cfg_matrix(value, shape, name: str):
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0:
        return None
    if arr.shape != shape:
        if arr.size == int(np.prod(shape)):
            arr = arr.reshape(shape)
        else:
            raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    return arr


class Preprocess:
    """Runs WiLoR hand reconstruction and exports HumanEgo-style hand products."""

    def __init__(
        self,
        mps_path,
        cfg_path,
        video_path: Optional[str] = None,
        start_frame: int = 0,
        max_frames: Optional[int] = None,
        wilor_pretrained_dir: Optional[str] = None,
        hand2gripper_mode: Optional[str] = None,
    ):
        self.mps_path = mps_path
        self.cfg_path = cfg_path
        self.video_path = video_path
        self.start_frame = int(start_frame)
        self.max_frames = None if max_frames is None else int(max_frames)
        self.wilor_pretrained_dir = wilor_pretrained_dir
        self.hand2gripper_mode = hand2gripper_mode
        if self.start_frame < 0:
            raise ValueError("start_frame must be >= 0")
        if self.max_frames is not None and self.max_frames <= 0:
            raise ValueError("max_frames must be > 0")

        self.master_cfg = _load_master_cfg(cfg_path)
        self.wilor_cfg_path = _resolve_cfg_path(
            {**self.master_cfg, "WiLoR_path": self.master_cfg.get("WiLoR_path")
             or self.master_cfg.get("AriaHands_path", "./cfg/preprocess/base/WiLoR.yaml")},
            "WiLoR_path",
            "./cfg/preprocess/base/WiLoR.yaml",
        )
        self.camera_calibration_cfg_path = _resolve_cfg_path(
            self.master_cfg,
            "CameraCalibration_path",
            "./cfg/preprocess/base/RealSenseD405.yaml",
        )
        self.eef_export_cfg_path = _resolve_cfg_path(
            self.master_cfg,
            "EEFExport_path",
            "./cfg/preprocess/base/EEFExport.yaml",
        )
        self.camera_calibration_cfg = _load_master_cfg(self.camera_calibration_cfg_path)
        self.camera_calibration_meta = {
            "path": self.camera_calibration_cfg_path,
            "camera_model": self.camera_calibration_cfg.get("camera_model"),
            "used_fields": [],
            "fallback_fields": ["K", "d", "c2w"],
        }
        self.arm_root_camera_c2w = {"right": None, "left": None}
        self.arm_camera_c2w = {"right": None, "left": None}
        self.arm_eef_frame_in_arm_base = {"right": np.eye(4, dtype=np.float64), "left": np.eye(4, dtype=np.float64)}
        self.arm_eef_frame_in_scene = {"right": None, "left": None}
        self.arm_frame_names = {"right": "right_flange_zero", "left": "left_flange_zero"}

    def _camera_params_from_video_defaults(self, w: int, h: int):
        focal = float(self.master_cfg.get("video_focal_px", 500.0))
        k = np.array([[focal, 0.0, w / 2.0], [0.0, focal, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        d = np.zeros(8, dtype=np.float64)
        c2w = np.eye(4, dtype=np.float64)
        return k, d, c2w

    def _load_video_camera_params(self, w: int, h: int):
        k, d, c2w = self._camera_params_from_video_defaults(w, h)
        cfg = self.camera_calibration_cfg or {}
        used_fields = []

        if not cfg:
            self.camera_calibration_meta["used_fields"] = used_fields
            print("[Camera] No calibration YAML loaded; using video default intrinsics/extrinsics.")
            return k, d, c2w

        k_cfg, d_cfg, profile_name = select_intrinsics(cfg, w, h)
        c2w_cfg = _cfg_matrix(
            _first_cfg_value(cfg, [("extrinsics", "c2w"), ("c2w",)]),
            (4, 4),
            "camera extrinsics c2w",
        )

        k = k_cfg
        d = d_cfg
        used_fields.extend(["K", "d"])
        self.camera_calibration_meta["intrinsics_profile"] = profile_name
        self.camera_calibration_meta["video_resolution"] = [int(w), int(h)]
        if c2w_cfg is not None:
            c2w = c2w_cfg
            used_fields.append("c2w")

        self._load_arm_camera_extrinsics(c2w)
        self.camera_calibration_meta["used_fields"] = used_fields
        self.camera_calibration_meta["fallback_fields"] = [name for name in ("K", "d", "c2w") if name not in used_fields]
        if used_fields:
            print(f"[Camera] Using calibration fields from {self.camera_calibration_cfg_path}: {', '.join(used_fields)}")
        else:
            print(f"[Camera] Calibration YAML has no numeric K/d/c2w yet; using video defaults.")
        return k, d, c2w

    def _load_arm_camera_extrinsics(self, default_c2w: np.ndarray) -> None:
        cfg = self.camera_calibration_cfg or {}
        arm_cfg = cfg.get("arm_extrinsics") if isinstance(cfg, dict) else {}
        used = []

        right_c2w = _cfg_matrix(
            _first_cfg_value(
                arm_cfg or {},
                [("right", "T_cam_in_right_arm_base"), ("right", "c2w")],
            ),
            (4, 4),
            "right arm camera extrinsics",
        )
        left_c2w = _cfg_matrix(
            _first_cfg_value(
                arm_cfg or {},
                [("left", "T_cam_in_left_arm_base"), ("left", "c2w")],
            ),
            (4, 4),
            "left arm camera extrinsics",
        )
        right_eef_in_arm = _cfg_matrix(
            _first_cfg_value(
                arm_cfg or {},
                [("right", "T_eef_frame_in_arm_base")],
            ),
            (4, 4),
            "right EEF frame in arm base",
        )
        left_eef_in_arm = _cfg_matrix(
            _first_cfg_value(
                arm_cfg or {},
                [("left", "T_eef_frame_in_arm_base")],
            ),
            (4, 4),
            "left EEF frame in arm base",
        )
        right_eef_in_scene = _cfg_matrix(
            _first_cfg_value(
                arm_cfg or {},
                [("right", "T_eef_frame_in_scene")],
            ),
            (4, 4),
            "right EEF frame in scene",
        )
        left_eef_in_scene = _cfg_matrix(
            _first_cfg_value(
                arm_cfg or {},
                [("left", "T_eef_frame_in_scene")],
            ),
            (4, 4),
            "left EEF frame in scene",
        )

        # Remember which per-arm camera poses were actually configured before
        # applying fallbacks.  A measured T_cam_in_*_arm_base must take
        # precedence over the legacy global camera-to-scene pose.
        has_measured_c2w = {"right": right_c2w is not None, "left": left_c2w is not None}
        if right_c2w is None:
            right_c2w = default_c2w
        else:
            used.append("right")
        if left_c2w is None:
            left_c2w = default_c2w
        else:
            used.append("left")
        if right_eef_in_arm is None:
            right_eef_in_arm = np.eye(4, dtype=np.float64)
        if left_eef_in_arm is None:
            left_eef_in_arm = np.eye(4, dtype=np.float64)

        self.arm_root_camera_c2w = {"right": right_c2w, "left": left_c2w}
        self.arm_eef_frame_in_arm_base = {"right": right_eef_in_arm, "left": left_eef_in_arm}
        self.arm_eef_frame_in_scene = {"right": right_eef_in_scene, "left": left_eef_in_scene}
        self.arm_camera_c2w = {}
        for side, arm_base_c2w, eef_in_arm, eef_in_scene in (
            ("right", right_c2w, right_eef_in_arm, right_eef_in_scene),
            ("left", left_c2w, left_eef_in_arm, left_eef_in_scene),
        ):
            if has_measured_c2w[side] or eef_in_scene is None:
                self.arm_camera_c2w[side] = np.linalg.inv(eef_in_arm) @ arm_base_c2w
            else:
                self.arm_camera_c2w[side] = np.linalg.inv(eef_in_scene) @ default_c2w
        for side in ("right", "left"):
            frame_name = _cfg_get(arm_cfg or {}, side, "eef_frame")
            if frame_name:
                self.arm_frame_names[side] = str(frame_name)
        self.camera_calibration_meta["arm_extrinsics_used"] = used

    def _build_aria_cam_from_video(self, video_path: str) -> AriaCam:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or float(self.master_cfg.get("video_fps", 30))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        k, d, c2w = self._load_video_camera_params(w, h)

        aria_cam = AriaCam(mps_path=self.mps_path)
        aria_cam.fps = fps
        aria_cam.h = h
        aria_cam.w = w
        aria_cam.k = k
        aria_cam.d = d
        aria_cam.c2d = np.eye(4, dtype=np.float64)

        if self.start_frame:
            cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
        idx = self.start_frame
        loaded = 0
        while True:
            if self.max_frames is not None and loaded >= self.max_frames:
                break
            ret, frame = cap.read()
            if not ret:
                break
            ts = int(round(idx * 1e9 / fps))
            aria_cam.tss.append(ts)
            aria_cam.cam.append(
                AriaCamData(
                    idx=idx,
                    ts=ts,
                    img=frame,
                    fov=0.0,
                    h=h,
                    w=w,
                    k=k,
                    d=d,
                    c2w=c2w,
                    c2d=np.eye(4, dtype=np.float64),
                    d2w=c2w,
                )
            )
            idx += 1
            loaded += 1
        cap.release()

        if not aria_cam.cam:
            raise RuntimeError(f"No frames read from video: {video_path}")
        return aria_cam


    @time_it
    def run_wilor(self) -> str:
        aria_cam = self._build_aria_cam_from_video(self.video_path)
        print(f"[Input] Loaded {len(aria_cam.cam)} frames ({aria_cam.w}x{aria_cam.h}, {float(aria_cam.fps):.3f} FPS)")

        generator = WiLoRHandsGenerator(
            self.mps_path,
            self.wilor_cfg_path,
            aria_cam,
            wilor_pretrained_dir=self.wilor_pretrained_dir,
            gripper_config=_load_master_cfg(self.eef_export_cfg_path),
        )
        aria_hands = generator.get_aria_hands()

        output_dir = os.path.join(self.mps_path, "preprocess")
        cache_path = os.path.join(output_dir, "wilor_hands.json")
        cache = build_wilor_cache(
            aria_cam,
            aria_hands,
            source_video=self.video_path,
            calibration_meta=self.camera_calibration_meta,
            wilor_meta={
                "model_focal_length": float(generator.wilor_focal_length),
                "hand_detector_confidence": float(getattr(generator.cfg, "wilor_hand_conf", 0.3)),
                "swap_handedness": bool(getattr(generator.cfg, "swap_handedness", False)),
                "pretrained_dir": self.wilor_pretrained_dir,
            },
            linear_speed_limit=float(getattr(generator.cfg, "opt_v_limit", 0.0)),
            angular_speed_limit=float(getattr(generator.cfg, "opt_w_limit", 0.0)),
        )
        write_json(cache, cache_path)
        print(f"[Output] WiLoR cache saved to: {cache_path}")
        return cache_path

    def run_cache_visualization(
        self, cache_path: str, eef_path: Optional[str] = None
    ) -> str:
        if not self.video_path:
            raise ValueError("Cache visualization requires an RGB --video_path")
        from preprocess.visualize_wilor_cache import visualize_wilor_cache

        output_path = os.path.join(
            self.mps_path, "preprocess", "hand_keypoints_eef_vis.mp4"
        )
        visualize_wilor_cache(
            self.video_path,
            cache_path,
            output_path,
            eef_path=eef_path,
            eef_config_path=self.eef_export_cfg_path,
            hand2gripper_mode=self.hand2gripper_mode,
        )
        return output_path
