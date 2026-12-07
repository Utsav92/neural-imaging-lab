"""Image registration: ECC (burst), MTB (exposure brackets), optical flow (dense motion)."""
from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np

from .common import luminance, to_u8


def _gray_small(img: np.ndarray, max_side: int = 640):
    y = luminance(img)
    s = min(1.0, max_side / max(y.shape))
    if s < 1:
        y = cv2.resize(y, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(y, (0, 0), 1.0), s


def ecc_align(ref: np.ndarray, img: np.ndarray, euclidean: bool = True) -> Tuple[np.ndarray, Dict]:
    """Align ``img`` to ``ref`` with ECC maximisation (translation+rotation). Falls back to phase correlation."""
    # normalise brightness so ECC works on dark/noisy frames
    gr, s = _gray_small(ref)
    gi, _ = _gray_small(img)
    gr = gr / max(gr.mean(), 1e-6)
    gi = gi / max(gi.mean(), 1e-6)
    warp = np.eye(2, 3, dtype=np.float32)
    method = "ecc"
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
        mode = cv2.MOTION_EUCLIDEAN if euclidean else cv2.MOTION_TRANSLATION
        cc, warp = cv2.findTransformECC(gr.astype(np.float32), gi.astype(np.float32), warp, mode, crit, None, 5)
    except cv2.error:
        (dx, dy), _ = cv2.phaseCorrelate(gr.astype(np.float32), gi.astype(np.float32))
        warp = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
        cc, method = float("nan"), "phase"
    warp = warp.copy()
    warp[:, 2] /= s  # back to full resolution
    h, w = ref.shape[:2]
    out = cv2.warpAffine(img, warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
    return out, {"method": method, "cc": float(cc), "dx": float(warp[0, 2]), "dy": float(warp[1, 2]),
                 "rot_deg": float(np.degrees(np.arctan2(warp[1, 0], warp[0, 0])))}


def mtb_align(images: List[np.ndarray]) -> Tuple[List[np.ndarray], List[Dict]]:
    """Ward's median-threshold-bitmap alignment, robust to exposure differences."""
    u8 = [to_u8(i) for i in images]
    bgr = [cv2.cvtColor(i, cv2.COLOR_RGB2GRAY) for i in u8]  # MTB works on single-channel images
    mtb = cv2.createAlignMTB(max_bits=6, exclude_range=4, cut=True)
    ref_i = len(images) // 2
    h, w = images[0].shape[:2]
    out, info = [], []
    for k, im in enumerate(images):
        if k == ref_i:
            out.append(im)
            info.append({"dx": 0, "dy": 0})
            continue
        sh = mtb.calculateShift(bgr[ref_i], bgr[k])
        M = np.float32([[1, 0, float(sh[0])], [0, 1, float(sh[1])]])
        out.append(cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
        info.append({"dx": int(sh[0]), "dy": int(sh[1])})
    return out, info


def dense_flow(a: np.ndarray, b: np.ndarray, method: str = "dis") -> np.ndarray:
    """Dense optical flow a->b (H,W,2). ``method``: dis | farneback | raft."""
    if method == "raft":
        from .neural import raft_flow

        return raft_flow(a, b)
    ga, gb = to_u8(luminance(a)), to_u8(luminance(b))
    if method == "farneback":
        return cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 5, 21, 5, 7, 1.5, 0)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return dis.calc(ga, gb, None)


def warp_with_flow(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Backward-warp ``img`` (which is frame b) into frame a's geometry using flow a->b."""
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def flow_to_rgb(flow: np.ndarray, max_mag: float = None) -> np.ndarray:
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros(flow.shape[:2] + (3,), np.uint8)
    hsv[..., 0] = (ang * 90 / np.pi).astype(np.uint8)
    hsv[..., 1] = 255
    m = max_mag or max(float(np.percentile(mag, 99)), 1e-3)
    hsv[..., 2] = np.clip(mag / m * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
