"""Scientific image-quality metrics. Every value is computed from pixel data.

A metric that cannot be computed returns ``{"available": False, "reason": ...}`` – never a made-up number.
"""
from __future__ import annotations

import threading
from typing import Dict, Optional

import cv2
import numpy as np
from scipy import ndimage
from skimage.color import deltaE_ciede2000
from skimage.metrics import structural_similarity

from .common import luminance, srgb_to_lab


def na(reason: str) -> Dict:
    return {"available": False, "reason": reason}


def _match(a: np.ndarray, b: np.ndarray):
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA if b.shape[0] > a.shape[0] else cv2.INTER_CUBIC)
    return a, np.clip(b, 0, 1)


# ------------------------------ full reference ------------------------------ #
def psnr(x: np.ndarray, ref: np.ndarray) -> float:
    x, ref = _match(x, ref)
    mse = float(np.mean((x.astype(np.float64) - ref.astype(np.float64)) ** 2))
    return float("inf") if mse < 1e-14 else float(10 * np.log10(1.0 / mse))


def ssim(x: np.ndarray, ref: np.ndarray) -> float:
    x, ref = _match(x, ref)
    return float(structural_similarity(x, ref, channel_axis=2, data_range=1.0))


_LPIPS = {"model": None, "err": None}
_LPIPS_LOCK = threading.Lock()


def _get_lpips():
    with _LPIPS_LOCK:
        if _LPIPS["model"] is None and _LPIPS["err"] is None:
            try:
                import lpips

                m = lpips.LPIPS(net="alex", verbose=False)  # needs torchvision AlexNet weights (downloaded once)
                m.eval()
                _LPIPS["model"] = m
            except Exception as e:  # network blocked, etc.
                _LPIPS["err"] = f"{type(e).__name__}: {str(e)[:160]}"
    return _LPIPS["model"], _LPIPS["err"]


def lpips_metric(x: np.ndarray, ref: np.ndarray) -> Dict:
    m, err = _get_lpips()
    if m is None:
        return na(f"LPIPS backbone unavailable ({err}). Run scripts/download_models.py with network access.")
    import torch

    x, ref = _match(x, ref)

    def t(a):
        return torch.from_numpy(a.transpose(2, 0, 1)[None].astype(np.float32)) * 2 - 1

    with torch.no_grad():
        # downscale very large inputs to bound memory
        tx, tr = t(x), t(ref)
        if max(tx.shape[-2:]) > 1024:
            s = 1024 / max(tx.shape[-2:])
            tx = torch.nn.functional.interpolate(tx, scale_factor=s, mode="area")
            tr = torch.nn.functional.interpolate(tr, scale_factor=s, mode="area")
        v = float(m(tx, tr).item())
    return {"available": True, "value": v, "net": "alex"}


def delta_e_2000(x: np.ndarray, ref: np.ndarray) -> Dict:
    x, ref = _match(x, ref)
    de = deltaE_ciede2000(srgb_to_lab(ref), srgb_to_lab(x))
    return {"mean": float(de.mean()), "median": float(np.median(de)), "p95": float(np.percentile(de, 95)), "max": float(de.max())}


def snr_db(x: np.ndarray, ref: np.ndarray) -> float:
    x, ref = _match(x, ref)
    noise = x.astype(np.float64) - ref.astype(np.float64)
    p = float(np.mean(ref.astype(np.float64) ** 2))
    n = float(np.mean(noise**2))
    return float("inf") if n < 1e-14 else float(10 * np.log10(max(p, 1e-14) / n))


def full_reference(x: np.ndarray, ref: np.ndarray, with_lpips: bool = True) -> Dict:
    out = {
        "psnr_db": psnr(x, ref),
        "ssim": ssim(x, ref),
        "snr_db": snr_db(x, ref),
        "delta_e_2000": delta_e_2000(x, ref),
    }
    out["lpips"] = lpips_metric(x, ref) if with_lpips else na("skipped by request")
    return out


# ------------------------------ no reference -------------------------------- #
def noise_sigma(img: np.ndarray) -> float:
    """Immerkaer fast noise-variance estimator (on luminance). Returns std-dev in [0,1] units."""
    y = luminance(img).astype(np.float64)
    h, w = y.shape
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    s = np.abs(ndimage.convolve(y, k, mode="reflect")[1:-1, 1:-1]).sum()
    return float(np.sqrt(np.pi / 2) * s / (6.0 * (w - 2) * (h - 2)))


def sharpness_laplacian(img: np.ndarray) -> float:
    return float(cv2.Laplacian(luminance(img), cv2.CV_32F).var())


def entropy(img: np.ndarray) -> float:
    y = (np.clip(luminance(img), 0, 1) * 255).astype(np.uint8)
    p = np.bincount(y.ravel(), minlength=256).astype(np.float64)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum())


def colorfulness(img: np.ndarray) -> float:
    """Hasler & Süsstrunk colourfulness."""
    r, g, b = [img[..., i].astype(np.float64) * 255 for i in range(3)]
    rg, yb = r - g, 0.5 * (r + g) - b
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


_PYIQA = {}


def _pyiqa(name: str):
    if name in _PYIQA:
        return _PYIQA[name]
    try:
        import pyiqa  # optional dependency, downloads weights on first use

        _PYIQA[name] = (pyiqa.create_metric(name, device="cpu"), None)
    except Exception as e:
        _PYIQA[name] = (None, f"{type(e).__name__}: {str(e)[:140]}")
    return _PYIQA[name]


def no_reference(img: np.ndarray) -> Dict:
    out = {
        "noise_sigma": noise_sigma(img),
        "sharpness_laplacian_var": sharpness_laplacian(img),
        "entropy_bits": entropy(img),
        "colorfulness": colorfulness(img),
        "mean_luminance": float(luminance(img).mean()),
        "rms_contrast": float(luminance(img).std()),
    }
    import torch

    for name in ("niqe", "brisque"):
        m, err = _pyiqa(name)
        if m is None:
            out[name] = na(f"pyiqa not installed or weights unavailable ({err}). `pip install pyiqa` to enable.")
        else:
            try:
                t = torch.from_numpy(np.clip(img, 0, 1).transpose(2, 0, 1)[None].astype(np.float32))
                out[name] = {"available": True, "value": float(m(t).item()), "lower_is_better": True}
            except Exception as e:
                out[name] = na(f"{type(e).__name__}: {str(e)[:120]}")
    return out


# ------------------------------ histograms ---------------------------------- #
def histograms(img: np.ndarray, bins: int = 64) -> Dict:
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    edges = np.linspace(0, 256, bins + 1)
    out = {"bins": bins}
    for i, c in enumerate("rgb"):
        out[c] = np.histogram(u8[..., i], bins=edges)[0].tolist()
    y = (np.clip(luminance(img), 0, 1) * 255).astype(np.uint8)
    out["luma"] = np.histogram(y, bins=edges)[0].tolist()
    return out


def noise_distribution(x: np.ndarray, ref: Optional[np.ndarray], bins: int = 61) -> Dict:
    """Distribution of per-pixel luminance error (needs reference) or high-pass residual (no reference)."""
    if ref is not None:
        x, ref = _match(x, ref)
        e = (luminance(x) - luminance(ref)).ravel()
        src = "error vs reference"
    else:
        y = luminance(x)
        e = (y - cv2.GaussianBlur(y, (0, 0), 1.5)).ravel()
        src = "high-pass residual (no reference)"
    lim = max(float(np.percentile(np.abs(e), 99.5)), 1e-4)
    hist, edges = np.histogram(e, bins=bins, range=(-lim, lim))
    return {"source": src, "hist": hist.tolist(), "edges": edges.tolist(), "mean": float(e.mean()), "std": float(e.std()),
            "skew": float(((e - e.mean()) ** 3).mean() / max(e.std() ** 3, 1e-12))}


def error_heatmap(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per-pixel SSIM-error map in [0,1] (0 = identical)."""
    x, ref = _match(x, ref)
    _, full = structural_similarity(x, ref, channel_axis=2, data_range=1.0, full=True)
    return np.clip(1 - full.mean(-1), 0, 1).astype(np.float32)


def spectrum(img: np.ndarray, size: int = 256) -> np.ndarray:
    """Log-magnitude centred 2-D FFT of luminance, normalised to [0,1]."""
    y = cv2.resize(luminance(img), (size, size), interpolation=cv2.INTER_AREA)
    win = np.outer(np.hanning(size), np.hanning(size)).astype(np.float32)
    f = np.fft.fftshift(np.fft.fft2((y - y.mean()) * win))
    m = np.log1p(np.abs(f))
    return (m / max(m.max(), 1e-9)).astype(np.float32)


def radial_spectrum(img: np.ndarray, n: int = 64) -> Dict:
    s = spectrum(img, 256)
    yy, xx = np.indices(s.shape)
    r = np.hypot(yy - 128, xx - 128)
    rb = np.minimum((r / 128 * n).astype(int), n - 1)
    prof = np.bincount(rb.ravel(), s.ravel(), minlength=n) / np.maximum(np.bincount(rb.ravel(), minlength=n), 1)
    return {"freq": (np.arange(n) / n).tolist(), "power": prof.tolist()}


# ------------------------------ edge / MTF ---------------------------------- #
def edge_sharpness(img: np.ndarray) -> float:
    """Mean gradient magnitude at the strongest 5 % of edges (higher = sharper)."""
    y = luminance(img)
    gx, gy = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    g = np.hypot(gx, gy).ravel()
    k = max(1, int(len(g) * 0.05))
    return float(np.partition(g, -k)[-k:].mean())


def mtf50(img: np.ndarray, roi: Optional[tuple] = None) -> Dict:
    """Slanted-edge style MTF50 (cycles/pixel) from the dominant near-vertical or near-horizontal edge.

    Uses an oversampled edge-spread function (4x binning on the signed distance to the fitted edge),
    differentiates to an LSF, windows, FFT, and finds the 0.5 crossing. Needs a high-contrast edge.
    """
    y = luminance(img).astype(np.float64)
    if roi:
        x0, y0, x1, y1 = roi
        y = y[y0:y1, x0:x1]
    if min(y.shape) < 24:
        return na("ROI too small")
    gx, gy = ndimage.sobel(y, axis=1), ndimage.sobel(y, axis=0)
    g = np.hypot(gx, gy)
    if g.max() < 0.15:
        return na("no high-contrast edge found (need a slanted-edge / sharp step target)")
    # fit a line through the strongest edge pixels
    thr = np.percentile(g, 99.0)
    ys, xs = np.nonzero(g >= thr)
    if len(xs) < 30:
        return na("insufficient edge pixels")
    pts = np.stack([xs, ys], 1).astype(np.float64)
    c = pts.mean(0)
    u, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    d = vt[0]  # edge direction
    n = np.array([-d[1], d[0]])  # normal
    H, W = y.shape
    yy, xx = np.mgrid[0:H, 0:W]
    dist = (xx - c[0]) * n[0] + (yy - c[1]) * n[1]
    m = np.abs(dist) < 12
    if m.sum() < 200:
        return na("edge too short")
    ov = 4
    idx = np.round((dist[m] + 12) * ov).astype(int)
    sums = np.bincount(idx, y[m], minlength=24 * ov + 1)
    cnt = np.bincount(idx, minlength=24 * ov + 1)
    ok = cnt > 0
    esf = np.interp(np.arange(len(sums)), np.nonzero(ok)[0], (sums[ok] / cnt[ok]))
    if esf[0] > esf[-1]:
        esf = esf[::-1]
    lsf = np.gradient(esf)
    lsf = lsf * np.hamming(len(lsf))
    if lsf.sum() <= 1e-9:
        return na("degenerate LSF")
    mtf = np.abs(np.fft.rfft(lsf, 1024))
    mtf /= mtf[0]
    f = np.fft.rfftfreq(1024, d=1.0 / ov)  # cycles / pixel
    below = np.nonzero(mtf < 0.5)[0]
    if len(below) == 0 or below[0] == 0:
        return na("MTF never drops below 0.5")
    i = below[0]
    f50 = float(np.interp(0.5, [mtf[i], mtf[i - 1]], [f[i], f[i - 1]]))
    return {"available": True, "mtf50_cycles_per_pixel": f50, "mtf": mtf[: len(mtf) // 4].tolist(), "freq": f[: len(mtf) // 4].tolist()}


def residual_blur(restored: np.ndarray, sharp: Optional[np.ndarray] = None) -> Dict:
    """Ratio of high-frequency energy retained. With a sharp reference: restored/sharp (1.0 = fully recovered)."""
    def hf(a):
        y = luminance(a)
        return float(np.mean((y - cv2.GaussianBlur(y, (0, 0), 2.0)) ** 2))

    if sharp is None:
        return {"hf_energy": hf(restored), "ratio_to_sharp": na("no sharp reference supplied")}
    restored, sharp = _match(restored, sharp)
    return {"hf_energy": hf(restored), "ratio_to_sharp": hf(restored) / max(hf(sharp), 1e-12)}


# ------------------------------ colour accuracy ----------------------------- #
def wb_angular_error(est_rgb_gain_or_illum, true_illum) -> float:
    a = np.asarray(est_rgb_gain_or_illum, np.float64)
    b = np.asarray(true_illum, np.float64)
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


# ------------------------------ HDR ----------------------------------------- #
def dynamic_range_stops(radiance: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.5) -> float:
    y = luminance(radiance)
    y = y[y > 1e-8]
    if y.size == 0:
        return 0.0
    return float(np.log2(np.percentile(y, hi_pct) / max(np.percentile(y, lo_pct), 1e-8)))


def clipping_masks(img: np.ndarray, hi: float = 0.985, lo: float = 0.015):
    y = img.max(-1) if img.ndim == 3 else img
    return (y >= hi), (luminance(img) <= lo)


def clipping_pct(img: np.ndarray) -> Dict:
    h, s = clipping_masks(img)
    return {"highlight_pct": float(h.mean() * 100), "shadow_pct": float(s.mean() * 100)}


def shadow_detail(img: np.ndarray, thr: float = 0.25) -> float:
    """Local contrast (std of Laplacian) inside dark regions – proxy for recovered shadow detail."""
    y = luminance(img)
    m = y < thr
    if m.sum() < 100:
        return 0.0
    lap = cv2.Laplacian(cv2.GaussianBlur(y, (0, 0), 0.8), cv2.CV_32F)
    return float(lap[m].std())


def temporal_stability(frames) -> Dict:
    """Frame-to-frame global motion statistics via phase correlation.

    ``jitter_px`` = mean || s_t - s_{t-1} || of the inter-frame shift vectors s_t: a steady intended pan has constant s_t
    (jitter 0), hand-shake makes s_t fluctuate. Lower is more stable. ``mean_shift_px`` includes the intended pan.
    """
    if len(frames) < 3:
        return na("need >= 3 frames")
    shifts, diffs = [], []
    for a, b in zip(frames[:-1], frames[1:]):
        ya, yb = luminance(a), luminance(b)
        (dx, dy), _ = cv2.phaseCorrelate(ya.astype(np.float32), yb.astype(np.float32))
        shifts.append((dx, dy))
        diffs.append(float(np.mean(np.abs(ya - yb))))
    s = np.array(shifts)
    jitter = float(np.linalg.norm(np.diff(s, axis=0), axis=1).mean())
    return {"available": True, "mean_shift_px": float(np.linalg.norm(s, axis=1).mean()), "jitter_px": jitter, "mean_abs_diff": float(np.mean(diffs))}
