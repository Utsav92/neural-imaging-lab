"""Tone mapping and local-contrast tools (global + local), shared by Night Mode, HDR and ISP."""
from __future__ import annotations

import cv2
import numpy as np

from .common import linear_to_srgb, luminance, to_u8


def guided(src: np.ndarray, guide: np.ndarray, radius: int, eps: float) -> np.ndarray:
    try:
        return cv2.ximgproc.guidedFilter(guide.astype(np.float32), src.astype(np.float32), radius, eps)
    except Exception:  # ximgproc missing -> bilateral
        return cv2.bilateralFilter(src.astype(np.float32), 0, 0.1, radius)


def apply_luma_gain(rgb: np.ndarray, new_y: np.ndarray, old_y: np.ndarray, sat: float = 1.0) -> np.ndarray:
    """Re-light an RGB image so its luminance becomes new_y, preserving chromaticity (ratio method)."""
    ratio = new_y / np.maximum(old_y, 1e-6)
    out = rgb * ratio[..., None]
    if sat != 1.0:
        out = new_y[..., None] + (out - new_y[..., None]) * sat
    return out


def local_tonemap(lin: np.ndarray, compression: float = 0.6, detail: float = 1.2, sat: float = 1.0, radius: int = 0, eps: float = 0.02) -> np.ndarray:
    """Durand-style base/detail local tone mapping on linear RGB. Returns linear RGB in ~[0,1].

    compression in [0,1]: how much the base layer's dynamic range is squeezed.
    detail > 1 boosts the detail layer (local contrast).
    """
    y = np.maximum(luminance(lin), 1e-6)
    logy = np.log2(y)
    r = radius or max(8, int(min(y.shape) * 0.02))
    base = guided(logy, logy, r, eps)
    det = logy - base
    lo, hi = np.percentile(base, 0.5), np.percentile(base, 99.5)
    rng = max(hi - lo, 1e-3)
    target_range = np.log2(1 + 30 * (1 - compression)) + 1.5  # stops of base range kept
    scale = min(1.0, target_range / rng) if compression > 0 else 1.0
    nb = (base - hi) * scale
    ny = 2 ** (nb + det * detail)
    out = apply_luma_gain(lin, ny, y, sat)
    return np.clip(out, 0, None)


def reinhard(lin: np.ndarray, intensity: float = 0.0, light_adapt: float = 1.0, color_adapt: float = 0.0, gamma: float = 2.2) -> np.ndarray:
    tm = cv2.createTonemapReinhard(gamma=gamma, intensity=intensity, light_adapt=light_adapt, color_adapt=color_adapt)
    return np.clip(tm.process(lin.astype(np.float32).copy()), 0, 1)


def drago(lin: np.ndarray, bias: float = 0.85, saturation: float = 1.0, gamma: float = 2.2) -> np.ndarray:
    tm = cv2.createTonemapDrago(gamma=gamma, saturation=saturation, bias=bias)
    return np.clip(tm.process(lin.astype(np.float32).copy()), 0, 1)


def mantiuk(lin: np.ndarray, scale: float = 0.8, saturation: float = 1.0, gamma: float = 2.2) -> np.ndarray:
    tm = cv2.createTonemapMantiuk(gamma=gamma, scale=scale, saturation=saturation)
    return np.clip(tm.process(lin.astype(np.float32).copy()), 0, 1)


def filmic(lin: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """ACES-style filmic curve (Narkowicz fit) -> sRGB-encoded."""
    x = lin * exposure
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return linear_to_srgb(np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0, 1))


def shadows_highlights(img: np.ndarray, shadows: float = 0.0, highlights: float = 0.0) -> np.ndarray:
    """Display-referred shadow lift / highlight recovery, positive values = stronger recovery. ~[-1,1]."""
    y = luminance(img)
    yb = cv2.GaussianBlur(y, (0, 0), max(4, min(y.shape) * 0.01))  # smooth mask avoids halos
    sm = (1 - np.clip(yb / 0.5, 0, 1)) ** 2
    hm = np.clip((yb - 0.5) / 0.5, 0, 1) ** 2
    gain = 1 + shadows * 1.6 * sm - highlights * 0.55 * hm
    return np.clip(img * gain[..., None], 0, 1.5)


def contrast_curve(img: np.ndarray, amount: float) -> np.ndarray:
    """Smooth S-curve around mid-grey; amount in [-1,1]."""
    if abs(amount) < 1e-4:
        return img
    x = np.clip(img, 0, 1)
    s = x * x * (3 - 2 * x)
    return np.clip(x + (s - x) * amount * 1.5, 0, 1)


def unsharp_luma(img: np.ndarray, amount: float, radius: float = 1.2, threshold: float = 0.004) -> np.ndarray:
    if amount <= 0:
        return img
    y = luminance(img)
    blur = cv2.GaussianBlur(y, (0, 0), radius)
    d = y - blur
    d = np.where(np.abs(d) < threshold, 0, d)  # do not amplify noise floor
    return np.clip(img + (d * amount)[..., None], 0, 1)


def saturation_adjust(img: np.ndarray, s: float) -> np.ndarray:
    y = luminance(img)[..., None]
    return np.clip(y + (img - y) * s, 0, 1)


def clahe(img: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(to_u8(img), cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0


def kelvin_to_gains(kelvin: float, ref_kelvin: float = 6500.0) -> np.ndarray:
    """Approximate RGB gains that shift white from ``ref_kelvin`` toward ``kelvin`` (Tanner Helland approx.)."""
    def rgb(k):
        t = k / 100.0
        r = 255 if t <= 66 else 329.698727446 * ((t - 60) ** -0.1332047592)
        g = 99.4708025861 * np.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * ((t - 60) ** -0.0755148492)
        b = 255 if t >= 66 else (0 if t <= 19 else 138.5177312231 * np.log(t - 10) - 305.0447927307)
        return np.clip(np.array([r, g, b]) / 255.0, 0.05, 1.0)

    # scene illuminant at `kelvin` -> gains that neutralise it relative to reference
    gains = rgb(ref_kelvin) / rgb(kelvin)
    return (gains / gains[1]).astype(np.float32)


def local_contrast(img: np.ndarray, amount: float, radius: int = 0) -> np.ndarray:
    """Detail boost on luminance (base/detail via guided filter). amount in [-1, 2]."""
    if abs(amount) < 1e-3:
        return img
    y = luminance(img)
    r = radius or max(6, int(min(y.shape) * 0.015))
    base = guided(y, y, r, 0.01)
    ny = np.maximum(base + (y - base) * (1 + amount), 0)
    return np.clip(apply_luma_gain(img, ny, np.maximum(y, 1e-6)), 0, 1)


def highlight_compress(lin: np.ndarray, amount: float) -> np.ndarray:
    """Soft-knee shoulder on linear luminance above the 85th percentile. amount in [0,1]."""
    if amount <= 1e-3:
        return lin
    y = np.maximum(luminance(lin), 1e-6)
    knee = float(np.percentile(y, 85))
    top = max(float(y.max()), knee * 1.01)
    over = np.maximum(y - knee, 0)
    span = top - knee
    comp = knee + span * (1 - np.exp(-over / max(span, 1e-6) * (1 + 3 * amount))) / (1 + 3 * amount) * (1 + 0 * amount) * 1.0
    ny = np.where(y > knee, (1 - amount) * y + amount * comp, y)
    return apply_luma_gain(lin, ny, y)
