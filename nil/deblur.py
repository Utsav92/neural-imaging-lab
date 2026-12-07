"""Project 4 – Motion deblurring & video stabilisation.

Blur detection (directional gradient energy + derivative autocorrelation), PSF models (linear, random camera-shake),
non-blind deconvolution (Wiener, Richardson-Lucy with TV damping), blind kernel estimation (multi-scale Cho-Lee-style),
neural restoration (NAFNet / U-Net when weights exist), and feature-based video stabilisation.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage

from . import metrics as M
from . import neural, tone
from .align import dense_flow, flow_to_rgb
from .common import Profiler, linear_to_srgb, luminance, normalize_vis, srgb_to_linear, to_u8

DEFAULTS = dict(
    algorithm="rl",  # wiener | rl | nafnet_deblur | restormer_deblur | mprnet | deblurgan_v2 | unet_deblur
    kernel_mode="auto",  # auto (blind estimate, falls back to parametric) | parametric | blind | manual
    blur_length=15.0, blur_angle=0.0,  # used by manual mode
    kernel_size=31, iterations=30, strength=0.7, sharpness=0.3, edge_preservation=0.5,
    linear_light=True,
)


# --------------------------------------------------------------------------- #
# PSF models and degradation simulators
# --------------------------------------------------------------------------- #
def motion_psf(length: float, angle_deg: float, size: Optional[int] = None) -> np.ndarray:
    """Anti-aliased linear motion PSF (line of ``length`` px at ``angle_deg``), normalised to sum 1."""
    length = max(float(length), 1.0)
    size = size or int(2 * np.ceil(length / 2) + 3)
    size += (size % 2 == 0)
    ss = 8
    big = np.zeros((size * ss, size * ss), np.float32)
    c = (size * ss) / 2.0
    a = np.radians(angle_deg)
    dx, dy = np.cos(a) * length * ss / 2, -np.sin(a) * length * ss / 2
    cv2.line(big, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, max(1, ss // 2))
    k = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    return k / max(k.sum(), 1e-9)


def shake_psf(intensity: float, size: int = 31, seed: int = 0) -> np.ndarray:
    """Random camera-shake trajectory (smoothed random walk) rasterised with bilinear splatting. intensity in [0,1]."""
    rng = np.random.default_rng(seed)
    n = 300
    step = rng.normal(0, 1, (n, 2))
    pos = np.cumsum(ndimage.gaussian_filter1d(step, 6, axis=0), 0)
    pos -= pos.mean(0)
    span = max(np.ptp(pos[:, 0]), np.ptp(pos[:, 1]), 1e-6)
    pos = pos / span * (size * 0.8) * np.clip(intensity, 0.05, 1.0)
    k = np.zeros((size, size), np.float32)
    c = size // 2
    for x, y in pos:
        x0, y0 = int(np.floor(x + c)), int(np.floor(y + c))
        fx, fy = x + c - x0, y + c - y0
        for (xx, yy, w) in ((x0, y0, (1 - fx) * (1 - fy)), (x0 + 1, y0, fx * (1 - fy)), (x0, y0 + 1, (1 - fx) * fy), (x0 + 1, y0 + 1, fx * fy)):
            if 0 <= xx < size and 0 <= yy < size:
                k[yy, xx] += w
    return k / max(k.sum(), 1e-9)


def _conv(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    return cv2.filter2D(img, -1, k[::-1, ::-1].copy(), borderType=cv2.BORDER_REFLECT)


def apply_blur(sharp: np.ndarray, psf: np.ndarray, noise_sigma: float = 0.0, seed: int = 0, linear: bool = True) -> np.ndarray:
    """Blur in linear light (physical model), add Gaussian read noise, re-encode & quantise to 8 bit."""
    x = srgb_to_linear(sharp) if linear else sharp
    y = _conv(x.astype(np.float32), psf.astype(np.float32))
    if noise_sigma > 0:
        y = y + np.random.default_rng(seed).normal(0, noise_sigma, y.shape).astype(np.float32)
    y = np.clip(y, 0, 1)
    y = linear_to_srgb(y) if linear else y
    return (np.round(y * 255) / 255).astype(np.float32)


def subject_motion_blur(sharp: np.ndarray, length: float, angle: float, seed: int = 0, noise_sigma: float = 0.0) -> Dict:
    """Blur only a central 'subject' ellipse (feathered) - the background stays sharp, as with a moving subject."""
    h, w = sharp.shape[:2]
    mask = np.zeros((h, w), np.float32)
    cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.28), int(h * 0.36)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), min(h, w) * 0.03)
    psf = motion_psf(length, angle)
    blurred = apply_blur(sharp, psf, noise_sigma, seed)
    out = sharp * (1 - mask[..., None]) + blurred * mask[..., None]
    return {"image": out.astype(np.float32), "psf": psf, "mask": mask}


def simulate_degradation(sharp: np.ndarray, mode: str = "linear", length: float = 15, angle: float = 20, shake: float = 0.5, noise: float = 0.002, seed: int = 0) -> Dict:
    if mode == "subject":
        r = subject_motion_blur(sharp, length, angle, seed, noise)
        return {"blurred": r["image"], "psf": r["psf"], "mask": r["mask"]}
    psf = shake_psf(shake, 31, seed) if mode == "shake" else motion_psf(length, angle)
    return {"blurred": apply_blur(sharp, psf, noise, seed), "psf": psf, "mask": None}


# --------------------------------------------------------------------------- #
# Blur analysis
# --------------------------------------------------------------------------- #
def detect_blur(img: np.ndarray) -> Dict:
    """Blur score, probable direction and extent.

    Direction: the derivative direction with LEAST energy (motion smears along its own direction).
    Length: first autocorrelation minimum of that directional derivative profile (Yitzhaky-style).
    """
    y = cv2.GaussianBlur(luminance(img), (0, 0), 0.7)
    s = min(1.0, 640 / max(y.shape))
    if s < 1:
        y = cv2.resize(y, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    angles = np.arange(0, 180, 3)
    energy = np.array([np.mean((np.cos(np.radians(a)) * gx - np.sin(np.radians(a)) * gy) ** 2) for a in angles])
    ia = int(np.argmin(energy))
    anisotropy = float(1 - energy.min() / max(energy.max(), 1e-12))
    ang = float(angles[ia])
    # autocorrelation of the directional derivative along the blur direction
    a = np.radians(ang)
    d = np.cos(a) * gx - np.sin(a) * gy
    h, w = d.shape
    best_len, prof = 0.0, []
    maxlag = int(min(h, w) * 0.12)
    for lag in range(1, maxlag):
        sx, sy = lag * np.cos(a), -lag * np.sin(a)
        M_ = np.float32([[1, 0, sx], [0, 1, sy]])
        sh = cv2.warpAffine(d, M_, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        prof.append(float((d * sh).mean() / max((d * d).mean(), 1e-12)))
    prof = np.array(prof)
    if len(prof) > 3:
        mn = int(np.argmin(prof))
        best_len = (mn + 1) / s if prof[mn] < -0.02 else 0.0
    lapvar = M.sharpness_laplacian(img)
    return {"laplacian_variance": lapvar, "edge_sharpness": M.edge_sharpness(img), "blur_angle_deg": ang, "blur_length_px": float(best_len),
            "anisotropy": anisotropy, "likely_motion_blur": bool(anisotropy > 0.25 and best_len > 2),
            "autocorr_profile": prof[:60].round(4).tolist()}


# --------------------------------------------------------------------------- #
# Non-blind deconvolution
# --------------------------------------------------------------------------- #
def psf2otf(psf: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    pad = np.zeros(shape, np.float32)
    kh, kw = psf.shape
    pad[:kh, :kw] = psf
    pad = np.roll(pad, (-(kh // 2), -(kw // 2)), (0, 1))
    return np.fft.fft2(pad)


def _pad_edgetaper(ch: np.ndarray, k: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    ph, pw = k.shape[0], k.shape[1]
    p = np.pad(ch, ((ph, ph), (pw, pw)), mode="reflect")
    return p, (ph, ph, pw, pw)


def wiener_deconv(ch: np.ndarray, k: np.ndarray, nsr: float) -> np.ndarray:
    p, (t, b, l, r) = _pad_edgetaper(ch, k)
    H = psf2otf(k, p.shape)
    X = np.conj(H) / (np.abs(H) ** 2 + nsr) * np.fft.fft2(p)
    return np.real(np.fft.ifft2(X))[t : p.shape[0] - b, l : p.shape[1] - r].astype(np.float32)


def rl_deconv(ch: np.ndarray, k: np.ndarray, iters: int, tv_lambda: float = 0.0) -> np.ndarray:
    """Richardson-Lucy via FFT with optional total-variation damping (Dey et al. 2006) to curb ringing/noise amplification."""
    p, (t, b, l, r) = _pad_edgetaper(ch, k)
    p = np.maximum(p, 1e-4)
    H = psf2otf(k, p.shape)
    Hc = np.conj(H)
    x = p.copy()
    for _ in range(iters):
        est = np.real(np.fft.ifft2(np.fft.fft2(x) * H))
        ratio = p / np.maximum(est, 1e-6)
        corr = np.real(np.fft.ifft2(np.fft.fft2(ratio) * Hc))
        upd = corr
        if tv_lambda > 0:
            gy, gx = np.gradient(x)
            mag = np.sqrt(gx**2 + gy**2 + 1e-6)
            div = np.gradient(gy / mag, axis=0) + np.gradient(gx / mag, axis=1)
            upd = corr / np.maximum(1 - tv_lambda * div, 0.5)
        x = np.maximum(x * upd, 0)
    return x[t : p.shape[0] - b, l : p.shape[1] - r].astype(np.float32)


def deconvolve_image(img: np.ndarray, k: np.ndarray, algo: str, iters: int, strength: float, edge_pres: float, linear: bool = True) -> np.ndarray:
    x = srgb_to_linear(img) if linear else img
    out = np.zeros_like(x)
    nsr = 10 ** (-0.7 - 1.6 * strength)
    for c in range(3):
        if algo == "wiener":
            out[..., c] = wiener_deconv(x[..., c], k, nsr)
        else:
            out[..., c] = rl_deconv(x[..., c], k, iters, tv_lambda=0.002 + 0.02 * edge_pres)
    out = np.clip(out, 0, 1)
    return linear_to_srgb(out) if linear else out


def refine_linear_psf(img: np.ndarray, det: Dict, ksize: int, progress: Optional[Callable] = None) -> Tuple[np.ndarray, Dict]:
    """Search (length, angle) around the detector's estimate, scoring each candidate PSF by the sparsity of the Wiener-deconvolved
    gradients (normalised L1/L2 measure, Krishnan et al. 2011 - lower is sharper/more natural). Returns the best linear PSF."""
    y = luminance(img)
    s = min(1.0, 320 / max(y.shape))
    ys = cv2.resize(y, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else y
    L0 = max(det["blur_length_px"], 4.0)
    a0 = det["blur_angle_deg"]
    angles = np.arange(a0 - 12, a0 + 12.1, 2.0)
    lengths = np.unique(np.clip(np.round(np.linspace(L0 * 0.55, L0 * 1.6, 14), 1), 2, ksize - 2))
    best, bs = None, 1e9
    for i, a in enumerate(angles):
        for L in lengths:
            k = motion_psf(max(L * s, 1.0), a)
            x = wiener_deconv(ys, k, 4e-3)
            gx, gy = np.gradient(x)
            g = np.hypot(gx, gy)
            score = float(g.sum() / max(np.sqrt((g**2).sum()), 1e-9))
            if score < bs:
                bs, best = score, (float(L), float(a))
        if progress:
            progress((i + 1) / len(angles))
    k = motion_psf(best[0], best[1], ksize | 1)
    return k, {"length_px": best[0], "angle_deg": best[1], "score": bs, "detector_length_px": L0, "detector_angle_deg": a0}


# --------------------------------------------------------------------------- #
# Blind kernel estimation (multi-scale, Cho & Lee style, simplified)
# --------------------------------------------------------------------------- #
def _shock(img: np.ndarray, iters: int = 3, dt: float = 0.1) -> np.ndarray:
    u = img.copy()
    for _ in range(iters):
        lap = cv2.Laplacian(u, cv2.CV_32F)
        gx, gy = cv2.Sobel(u, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(u, cv2.CV_32F, 0, 1, ksize=3) / 8
        u = u - dt * np.sign(lap) * np.hypot(gx, gy)
    return u


def blind_kernel(img: np.ndarray, ksize: int = 31, iters: int = 6, max_work: int = 384, progress: Optional[Callable] = None,
                 lam: float = 1e-2, nsr: float = 0.02, prune: float = 0.06, tau0: float = 85.0, edge_frac: float = 0.5) -> np.ndarray:
    """Estimate a blur kernel from a single blurred image. Returns kernel at FULL resolution (odd ksize, sum 1)."""
    y = luminance(img).astype(np.float32)
    h, w = y.shape
    s_final = min(1.0, max_work / max(h, w))
    ksize += (ksize % 2 == 0)
    # pyramid of scales
    scales = [s_final * f for f in (0.25, 0.5, 1.0)]
    k = None
    for si, s in enumerate(scales):
        B = cv2.resize(y, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ks = max(3, int(round(ksize * s)) | 1)
        if k is None:
            k = np.zeros((ks, ks), np.float32)
            k[ks // 2, ks // 2] = 1
        else:
            k = cv2.resize(k, (ks, ks), interpolation=cv2.INTER_LINEAR)
            k = np.maximum(k, 0)
            k /= max(k.sum(), 1e-9)
        Bp = np.pad(B, ((ks, ks), (ks, ks)), mode="reflect")
        Bx = np.fft.fft2(cv2.Sobel(Bp, cv2.CV_32F, 1, 0, ksize=1))
        By = np.fft.fft2(cv2.Sobel(Bp, cv2.CV_32F, 0, 1, ksize=1))
        for it in range(iters):
            L = wiener_deconv(B, k, nsr)
            L = cv2.bilateralFilter(np.clip(L, 0, 1).astype(np.float32), 5, 0.1, 3)
            L = _shock(L, 3)
            Lp = np.pad(L, ((ks, ks), (ks, ks)), mode="reflect")
            gx, gy = cv2.Sobel(Lp, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(Lp, cv2.CV_32F, 0, 1, ksize=1)
            tau = np.percentile(np.hypot(gx, gy), tau0 - 3 * it)
            m = np.hypot(gx, gy) > tau * edge_frac
            gx, gy = gx * m, gy * m
            Lx, Ly = np.fft.fft2(gx), np.fft.fft2(gy)
            num = np.conj(Lx) * Bx + np.conj(Ly) * By
            den = np.abs(Lx) ** 2 + np.abs(Ly) ** 2 + 5e-1 * Bp.size * 1e-6 + lam
            kf = np.real(np.fft.ifft2(num / den))
            kf = np.fft.fftshift(kf)
            cy, cx = kf.shape[0] // 2, kf.shape[1] // 2
            kn = kf[cy - ks // 2 : cy + ks // 2 + 1, cx - ks // 2 : cx + ks // 2 + 1]
            kn = np.maximum(kn, 0)
            kn[kn < kn.max() * prune] = 0
            if kn.sum() <= 0:
                break
            k = (kn / kn.sum()).astype(np.float32)
        if progress:
            progress((si + 1) / len(scales))
    kk = cv2.resize(k, (ksize, ksize), interpolation=cv2.INTER_CUBIC)
    kk = np.maximum(kk, 0)
    return (kk / max(kk.sum(), 1e-9)).astype(np.float32)


def kernel_vis(k: np.ndarray, size: int = 192) -> np.ndarray:
    v = k / max(k.max(), 1e-9)
    v = cv2.resize(v, (size, size), interpolation=cv2.INTER_NEAREST)
    return np.stack([v ** 0.6] * 3, -1).astype(np.float32)


# --------------------------------------------------------------------------- #
# Image restoration
# --------------------------------------------------------------------------- #
def edge_map(img: np.ndarray) -> np.ndarray:
    u8 = to_u8(luminance(img))
    v = np.median(u8)
    e = cv2.Canny(cv2.GaussianBlur(u8, (0, 0), 1.0), int(max(0, 0.66 * v)), int(min(255, 1.33 * v + 40)))
    return e.astype(np.float32) / 255.0


def process(blurred: np.ndarray, params: Optional[Dict] = None, sharp: Optional[np.ndarray] = None, true_psf: Optional[np.ndarray] = None,
            progress: Optional[Callable] = None) -> Dict:
    p = {**DEFAULTS, **(params or {})}
    prof = Profiler()
    prog = progress or (lambda x: None)
    diag: Dict = {"algorithms": []}
    with prof.stage("blur_detection"):
        det = detect_blur(blurred)
    diag["detection"] = det
    prog(0.1)
    algo = p["algorithm"]
    kernel = None
    if algo in ("wiener", "rl"):
        with prof.stage("kernel_estimation"):
            mode = p["kernel_mode"]
            ks = int(p["kernel_size"])
            if mode == "manual":
                kernel = motion_psf(p["blur_length"], p["blur_angle"], ks | 1)
                diag["algorithms"].append(f"manual linear PSF (L={p['blur_length']}, θ={p['blur_angle']}°)")
            elif mode == "auto" and det["likely_motion_blur"]:
                kernel, info = refine_linear_psf(blurred, det, ks, lambda x: prog(0.1 + 0.3 * x))
                diag["psf_search"] = info
                diag["algorithms"].append(f"linear-motion PSF search (sparse-gradient score): L={info['length_px']:.1f}px θ={info['angle_deg']:.0f}°")
            elif mode == "parametric":
                L = max(det["blur_length_px"], 3)
                kernel = motion_psf(L, det["blur_angle_deg"], ks | 1)
                diag["algorithms"].append(f"parametric linear PSF from detector (L={L:.1f}px, θ={det['blur_angle_deg']:.0f}°)")
            else:
                kernel = blind_kernel(blurred, ks, progress=lambda x: prog(0.1 + 0.3 * x))
                diag["algorithms"].append("blind multi-scale kernel estimation (shock-filter edge prediction + Fourier kernel solve)")
        prog(0.45)
        with prof.stage("deconvolution"):
            res = deconvolve_image(blurred, kernel, algo, int(p["iterations"]), p["strength"], p["edge_preservation"], p["linear_light"])
        diag["algorithms"].append("Wiener deconvolution" if algo == "wiener" else f"Richardson-Lucy ({int(p['iterations'])} it, TV damping)")
        a = float(np.clip(p["strength"], 0, 1))
        restored = np.clip(blurred * (1 - a) + res * a, 0, 1)
    else:
        with prof.stage("neural_inference"):
            r = neural.run_network(algo, blurred, tile=1024 if algo == "deblurgan_v2" else 512)  # InstanceNorm stats are per tile
        restored = r["image"]
        diag["neural"] = {"device": r["device"], "dtype": r["dtype"], **neural.MANAGER.load_report}
        diag["algorithms"].append(f"{neural.REGISTRY[algo]['label']} ({r['device']}, {r['dtype']}, tiled)")
    prog(0.8)

    with prof.stage("edge_texture_recovery"):
        # edge-aware sharpening: stronger on strong edges (edge_preservation), restrained in flat/noisy areas
        em = cv2.GaussianBlur(edge_map(restored), (0, 0), 2.0)
        em = np.clip(em * 4, 0, 1)
        gain = p["sharpness"] * ((1 - p["edge_preservation"]) + p["edge_preservation"] * em)
        y = luminance(restored)
        d = y - cv2.GaussianBlur(y, (0, 0), 1.2)
        restored = np.clip(restored + (d * gain)[..., None], 0, 1)
    prog(0.9)

    maps = {
        "edges_restored": np.stack([edge_map(restored)] * 3, -1),
        "edges_blurred": np.stack([edge_map(blurred)] * 3, -1),
        "spectrum_blurred": _viridis(M.spectrum(blurred)),
        "spectrum_restored": _viridis(M.spectrum(restored)),
    }
    if kernel is not None:
        maps["kernel"] = kernel_vis(kernel)
    with prof.stage("flow_viz"):
        try:
            fl = dense_flow(blurred, restored, "dis")
            maps["optical_flow"] = flow_to_rgb(fl)
            diag["flow_mean_px"] = float(np.hypot(fl[..., 0], fl[..., 1]).mean())
        except Exception as e:  # pragma: no cover
            diag["flow_error"] = str(e)
    if sharp is not None:
        err = np.abs(luminance(restored) - luminance(sharp if sharp.shape == restored.shape else cv2.resize(sharp, (restored.shape[1], restored.shape[0]))))
        maps["residual_error"] = _inferno(np.clip(err / 0.25, 0, 1))
        diag["residual_vs"] = "sharp ground truth"
    else:
        err = np.abs(luminance(restored) - luminance(blurred))
        maps["residual_error"] = _inferno(np.clip(err / 0.25, 0, 1))
        diag["residual_vs"] = "input (no sharp reference): shows what the restoration changed"

    metrics = {"edge_sharpness_blurred": M.edge_sharpness(blurred), "edge_sharpness_restored": M.edge_sharpness(restored),
               "residual_blur": M.residual_blur(restored, sharp), "residual_blur_input": M.residual_blur(blurred, sharp),
               "mtf50": M.mtf50(restored), "mtf50_input": M.mtf50(blurred)}
    if true_psf is not None and kernel is not None:
        metrics["kernel_similarity_ncc"] = _kernel_ncc(kernel, true_psf)
    out = {"image": restored.astype(np.float32), "kernel": kernel, "maps": maps, "metrics": metrics, "diagnostics": diag, "profile": prof.finish(), "params": p}
    out["profile"]["megapixels_per_s"] = round(blurred.shape[0] * blurred.shape[1] / 1e6 / max(out["profile"]["latency_ms"] / 1000, 1e-6), 3)
    return out


def _kernel_ncc(k: np.ndarray, t: np.ndarray) -> float:
    """Max normalised cross-correlation over small shifts (kernels may be offset by sub-kernel translations)."""
    n = max(k.shape[0], t.shape[0])
    a = np.zeros((n + 8, n + 8), np.float32)
    b = a.copy()
    a[4 : 4 + k.shape[0], 4 : 4 + k.shape[1]] = k
    b[4 : 4 + t.shape[0], 4 : 4 + t.shape[1]] = t
    a /= max(a.sum(), 1e-9)
    b /= max(b.sum(), 1e-9)
    fa, fb = np.fft.fft2(a), np.fft.fft2(b)
    cc = np.real(np.fft.ifft2(fa * np.conj(fb)))
    return float(cc.max() / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def _viridis(x):
    return cv2.cvtColor(cv2.applyColorMap(to_u8(x), cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def _inferno(x):
    return cv2.cvtColor(cv2.applyColorMap(to_u8(x), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB).astype(np.float32) / 255


# --------------------------------------------------------------------------- #
# Video stabilisation
# --------------------------------------------------------------------------- #
def read_video(data: bytes, filename: str, max_frames: int = 240, max_side: int = 640) -> Dict:
    ext = os.path.splitext(filename)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
        f.write(data)
        path = f.name
    try:
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = []
        while len(frames) < max_frames:
            ok, fr = cap.read()
            if not ok:
                break
            fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            s = max_side / max(fr.shape[:2])
            if s < 1:
                fr = cv2.resize(fr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            frames.append(fr)
        cap.release()
    finally:
        os.unlink(path)
    if len(frames) < 2:
        raise ValueError("could not decode >=2 frames from video (codec unsupported by OpenCV build?)")
    return {"frames": frames, "fps": float(fps)}


def estimate_trajectory(frames: List[np.ndarray]) -> np.ndarray:
    """Cumulative (dx, dy, dtheta) camera path from LK feature tracks + RANSAC similarity per frame pair."""
    grays = [to_u8(luminance(f)) for f in frames]
    tr = [(0.0, 0.0, 0.0)]
    for a, b in zip(grays[:-1], grays[1:]):
        pts = cv2.goodFeaturesToTrack(a, 400, 0.01, 12, blockSize=3)
        dx = dy = da = 0.0
        if pts is not None and len(pts) >= 8:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, winSize=(21, 21), maxLevel=3)
            ok = st.ravel() == 1
            if ok.sum() >= 8:
                Mx, _ = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=2.5)
                if Mx is not None:
                    dx, dy, da = float(Mx[0, 2]), float(Mx[1, 2]), float(np.arctan2(Mx[1, 0], Mx[0, 0]))
        tr.append((dx, dy, da))
    return np.cumsum(np.array(tr), 0)


def smooth_trajectory(path: np.ndarray, radius: int, strength: float) -> np.ndarray:
    """Gaussian temporal smoothing of the path; strength blends between raw (0) and smoothed (1)."""
    if radius <= 0 or strength <= 0:
        return path.copy()
    sm = ndimage.gaussian_filter1d(path, sigma=max(radius / 2.0, 0.5), axis=0, mode="nearest")
    return path * (1 - strength) + sm * strength


def stabilize(frames: List[np.ndarray], strength: float = 0.9, smoothing: int = 15, crop_auto: bool = True, progress: Optional[Callable] = None) -> Dict:
    t0 = time.perf_counter()
    path = estimate_trajectory(frames)
    smooth = smooth_trajectory(path, smoothing, strength)
    corr = smooth - path  # per-frame correction (to apply to frame i)
    h, w = frames[0].shape[:2]
    # crop/zoom needed to hide borders
    zoom = 1.0
    if crop_auto:
        mx = float(np.abs(corr[:, 0]).max()) / w * 2
        my = float(np.abs(corr[:, 1]).max()) / h * 2
        zoom = 1.0 + max(mx, my) + 0.01
        zoom = min(zoom, 1.35)
    out = []
    for i, f in enumerate(frames):
        dx, dy, da = corr[i]
        Mx = cv2.getRotationMatrix2D((w / 2, h / 2), np.degrees(da), zoom)
        Mx[0, 2] += dx
        Mx[1, 2] += dy
        out.append(cv2.warpAffine(f, Mx, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
        if progress:
            progress((i + 1) / len(frames))
    dt = time.perf_counter() - t0
    before = M.temporal_stability(frames)
    after = M.temporal_stability(out)
    return {"frames": out, "path_raw": path, "path_smooth": smooth, "zoom": zoom,
            "metrics": {"temporal_stability_before": before, "temporal_stability_after": after, "processing_fps": len(frames) / dt,
                        "frames": len(frames), "seconds": dt,
                        "jitter_reduction_pct": (100 * (1 - after["jitter_px"] / max(before["jitter_px"], 1e-9))) if before.get("available") else None}}


def write_video(frames: List[np.ndarray], fps: float, side_by_side: Optional[List[np.ndarray]] = None) -> bytes:
    """Encode frames to H.264 MP4 (ffmpeg) for in-browser playback; falls back to OpenCV mp4v."""
    h, w = frames[0].shape[:2]
    if side_by_side is not None:
        frames = [np.concatenate([a, b], 1) for a, b in zip(side_by_side, frames)]
        h, w = frames[0].shape[:2]
    h2, w2 = h - h % 2, w - w % 2
    d = tempfile.mkdtemp()
    raw = os.path.join(d, "raw.mp4")
    outp = os.path.join(d, "out.mp4")
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w2, h2))
    for f in frames:
        vw.write(cv2.cvtColor(to_u8(f[:h2, :w2]), cv2.COLOR_RGB2BGR))
    vw.release()
    ff = shutil.which("ffmpeg")
    try:
        if ff:
            subprocess.run([ff, "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", outp], check=True, timeout=120)
            data = open(outp, "rb").read()
        else:
            data = open(raw, "rb").read()
    except Exception:
        data = open(raw, "rb").read()
    shutil.rmtree(d, ignore_errors=True)
    return data
