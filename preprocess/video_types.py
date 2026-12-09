"""In-memory data used by WiLoR RGB reconstruction."""

import numpy as np

from dataclasses import dataclass, field
from typing import List



@dataclass
class AriaCamData:
    """
    Represents the spatial and visual state of a single camera frame.

    Attributes:
        idx (int): Global frame index within the sequence.
        ts (int): Corrected capture timestamp in nanoseconds.
        img (np.ndarray): Processed image array (H, W, 3) in BGR format.
        fov (float): Vertical Field of View in degrees.
        h (int): Image height in pixels.
        w (int): Image width in pixels.
        k (np.ndarray): 3x3 Intrinsic matrix.
        d (np.ndarray): Distortion coefficients (usually zeroed for pinhole).
        c2w (np.ndarray): 4x4 Extrinsic matrix: Camera-to-World (T_c2w).
        c2d (np.ndarray): 4x4 Extrinsic matrix: Camera-to-Device (T_c2d).
        d2w (np.ndarray): 4x4 Extrinsic matrix: Device-to-World (T_d2w).
    """
    idx: int = 0
    ts: int = 0
    img: np.ndarray = None
    fov: float = 0.0
    h: int = 0
    w: int = 0
    k: np.ndarray = None
    d: np.ndarray = None
    c2w: np.ndarray = None
    c2d: np.ndarray = None
    d2w: np.ndarray = None


@dataclass
class AriaCam:
    """
    In-memory sequence of camera frames.

    Attributes:
        tss (List[int]): List of timestamps for all frames.
        cam (List[AriaCamData]): List of per-frame data objects.
        fps (int): Calculated average frames per second.
        first_ts (int): Timestamp of the first frame.
        fov (float): Vertical FOV.
        h (int): Global image height.
        w (int): Global image width.
        k (np.ndarray): Global intrinsic matrix (from first frame).
        d (np.ndarray): Global distortion coefficients.
        c2d (np.ndarray): Camera-to-Device transformation.
        mps_path (str): Root directory path for the MPS data.
    """
    tss: List[int] = field(default_factory=list)
    cam: List[AriaCamData] = field(default_factory=list)

    fps: int = 0
    first_ts: int = 0
    fov: float = 0.0
    h: int = 0
    w: int = 0
    k: np.ndarray = None
    d: np.ndarray = None
    c2d: np.ndarray = None

    mps_path: str = None


    def __len__(self) -> int:
        """Returns the number of frames stored."""
        return len(self.tss)
