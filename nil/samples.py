"""Sample content with KNOWN ground truth.

Photographs come from ``skimage.data`` (public-domain / CC0 images shipped with scikit-image). Degraded inputs are produced
by physically-motivated simulators (noise, exposure bracketing, motion blur, Bayer sensor); they are labelled as simulations
in every API response. Nothing here is a "result" – results are always computed by the pipelines.
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .common import limit_size, linear_to_srgb, srgb_to_linear, to_float

warnings.filterwarnings("ignore")

# X-Rite ColorChecker Classic (24 patches) sRGB D65 reference values (8-bit), row-major from top-left.
COLORCHECKER_SRGB = np.array([
    [115, 82, 68], [194, 150, 130], [98, 122, 157], [87, 108, 67], [133, 128, 177], [103, 189, 170],
    [214, 126, 44], [80, 91, 166], [193, 90, 99], [94, 60, 108], [157, 188, 64], [224, 163, 46],
    [56, 61, 150], [70, 148, 73], [175, 54, 60], [231, 199, 31], [187, 86, 149], [8, 133, 161],
    [243, 243, 242], [200, 200, 200], [160, 160, 160], [122, 122, 121], [85, 85, 85], [52, 52, 52],
], dtype=np.float32) / 255.0

PHOTOS = {
    "astronaut": ("Astronaut (NASA, public domain)", "astronaut"),
    "coffee": ("Coffee (CC0)", "coffee"),
    "rocket": ("Rocket (public domain)", "rocket"),
    "cat": ("Chelsea the cat (CC0)", "chelsea"),
}


def list_samples() -> List[Dict]:
    out = [{"id": k, "label": v[0], "kind": "photo"} for k, v in PHOTOS.items()]
    out += [{"id": "colorchecker", "label": "ColorChecker chart (procedural, exact reference values)", "kind": "target"},
            {"id": "slanted_edge", "label": "Slanted-edge MTF target (procedural, 5 deg)", "kind": "target"}]
    return out


def colorchecker_chart(width: int = 720, height: int = 480, border: float = 0.06) -> Tuple[np.ndarray, np.ndarray]:
    """Return (image, patch_centres[24,2]) of a 6x4 Macbeth chart."""
    img = np.full((height, width, 3), 0.1, np.float32)
    bw, bh = int(width * border), int(height * border * 1.4)
    cw, ch = (width - 2 * bw) / 6, (height - 2 * bh) / 4
    centres = []
    for i in range(24):
        r, c = divmod(i, 6)
        x0, y0 = int(bw + c * cw + cw * 0.06), int(bh + r * ch + ch * 0.06)
        x1, y1 = int(bw + (c + 1) * cw - cw * 0.06), int(bh + (r + 1) * ch - ch * 0.06)
        img[y0:y1, x0:x1] = COLORCHECKER_SRGB[i]
        centres.append(((x0 + x1) / 2, (y0 + y1) / 2))
    return img, np.array(centres, np.float32)


def slanted_edge(size: int = 384, angle_deg: float = 5.0, lo: float = 0.12, hi: float = 0.88, blur_sigma: float = 0.0) -> np.ndarray:
    """Synthetic slanted edge, analytically rendered with 8x supersampling (ideal step, optional Gaussian blur)."""
    ss = 8
    n = size * ss
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    t = np.tan(np.radians(angle_deg))
    d = (xx - n / 2) - t * (yy - n / 2)
    big = np.where(d > 0, hi, lo).astype(np.float32)
    img = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    if blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    return np.stack([img] * 3, -1)


def get_sample(name: str, max_side: int = 800) -> np.ndarray:
    import skimage.data as sd

    if name == "colorchecker":
        return colorchecker_chart()[0]
    if name == "slanted_edge":
        return slanted_edge()
    if name not in PHOTOS:
        raise KeyError(f"unknown sample '{name}'")
    arr = getattr(sd, PHOTOS[name][1])()
    return limit_size(to_float(arr[..., :3]), max_side)


# --------------------------------------------------------------------------- #
# HDR: exposure bracket simulator with known radiance
# --------------------------------------------------------------------------- #
def synth_radiance(base: np.ndarray, stops: float = 11.0, seed: int = 0) -> np.ndarray:
    """Scene radiance = reflectance (the photo) x smooth illumination spanning ~``stops`` stops (bright window + dark corner)."""
    h, w = base.shape[:2]
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn, yn = xx / w, yy / h
    cx, cy = rng.uniform(0.65, 0.85), rng.uniform(0.2, 0.45)
    blob = np.exp(-(((xn - cx) / 0.28) ** 2 + ((yn - cy) / 0.32) ** 2))
    grad = 1 - xn
    f = 0.65 * blob - 0.55 * grad * (1 - blob) - 0.1 * yn  # roughly in [-0.65, 0.65]
    f = (f - f.min()) / (f.max() - f.min()) - 0.5
    illum = 2.0 ** (stops * f)
    refl = 0.04 + 0.92 * srgb_to_linear(base)
    return (refl * illum[..., None] * 0.35).astype(np.float32)


def render_exposure(radiance: np.ndarray, ev: float, rng: np.random.Generator, noise: bool = True, full_well: float = 4000.0) -> np.ndarray:
    """Camera model: scale -> Poisson-Gaussian noise -> clip (saturation) -> sRGB response -> 8-bit."""
    x = radiance * 2.0**ev
    if noise:
        e = rng.poisson(np.clip(x, 0, 1.5) * full_well).astype(np.float32) + rng.normal(0, 2.0, x.shape).astype(np.float32)
        x = e / full_well
    return (np.round(linear_to_srgb(np.clip(x, 0, 1)) * 255) / 255).astype(np.float32)


def hdr_bracket(name: str = "astronaut", evs=(-3, 0, 3), stops: float = 11.0, ghost: bool = False, shake_px: float = 0.0, seed: int = 0) -> Dict:
    base = get_sample(name, 640)
    rad = synth_radiance(base, stops, seed)
    h, w = rad.shape[:2]
    rng = np.random.default_rng(seed + 1)
    frames, ghost_gt = [], np.zeros((h, w), bool)
    disc_masks, frame_rads = [], []
    ref_i = len(evs) // 2
    rad_ref = rad
    for i, ev in enumerate(evs):
        r = rad.copy()
        if ghost:  # a bright moving disc, physically present in the radiance of each frame at a different position
            cx = int(w * (0.52 + 0.22 * i / max(len(evs) - 1, 1)))
            cy = int(h * 0.45)
            rr = int(min(h, w) * 0.09)
            m = np.zeros((h, w), np.uint8)
            cv2.circle(m, (cx, cy), rr, 1, -1)
            r[m > 0] = np.array([0.40, 0.16, 0.07], np.float32)  # well-exposed in the reference frame
            ghost_gt |= m > 0
            disc_masks.append(m > 0)
            if i == ref_i:
                rad_ref = r.copy()  # ground truth = the scene as seen in the reference (middle) frame
        frame_rads.append(r.copy())
        if shake_px > 0 and i != len(evs) // 2:
            M_ = np.float32([[1, 0, rng.normal(0, shake_px)], [0, 1, rng.normal(0, shake_px)]])
            r = cv2.warpAffine(r, M_, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        frames.append(render_exposure(r, ev, rng))
    # exact region where the scene radiance of some frame differs from the reference by > 0.45 stops (the detector's threshold).
    # Overlapping disc positions, or a disc over a background of similar radiance, are NOT inconsistent and are excluded.
    inconsistent = np.zeros((h, w), bool)
    if ghost:
        lum = lambda x: np.maximum(x @ np.array([0.2126, 0.7152, 0.0722], np.float32), 1e-6)
        for i, rr_ in enumerate(frame_rads):
            if i != ref_i:
                inconsistent |= np.abs(np.log2(lum(rr_)) - np.log2(lum(frame_rads[ref_i]))) > 0.45
    return {"frames": frames, "evs": list(evs), "radiance": rad_ref, "ghost_mask": ghost_gt, "ghost_inconsistent": inconsistent, "base": base}


# --------------------------------------------------------------------------- #
# Video for stabilisation tests
# --------------------------------------------------------------------------- #
def shaky_video(name: str = "rocket", n: int = 48, size: Tuple[int, int] = (480, 320), shake: float = 10.0, seed: int = 0) -> Dict:
    """Pan across a large photo with smooth intended motion + hand-shake jitter. Returns frames and the TRUE shake path."""
    base = get_sample(name, 1400)
    base = cv2.resize(base, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC).clip(0, 1) if max(base.shape[:2]) < 900 else base
    H, W = base.shape[:2]
    w, h = size
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    px = (W - w) * (0.25 + 0.35 * t)  # intended pan
    py = (H - h) * (0.5 + 0.1 * np.sin(2 * np.pi * t * 0.5))
    jx = np.cumsum(rng.normal(0, shake * 0.35, n)) * 0.3 + rng.normal(0, shake * 0.5, n)
    jy = np.cumsum(rng.normal(0, shake * 0.35, n)) * 0.3 + rng.normal(0, shake * 0.5, n)
    frames = []
    for i in range(n):
        cx, cy = px[i] + jx[i], py[i] + jy[i]
        M_ = np.float32([[1, 0, -cx], [0, 1, -cy]])
        frames.append(cv2.warpAffine(base, M_, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
    return {"frames": frames, "true_shake": np.stack([jx, jy], 1), "intended": np.stack([px, py], 1)}
