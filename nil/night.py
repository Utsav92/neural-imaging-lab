"""Project 1 – AI Night Mode: low-light enhancement.

Pipeline (classical path):
  burst align (ECC) + robust fusion -> variance-stabilised (sqrt) NLM denoise (luma/chroma) -> auto exposure
  -> white balance / colour restoration -> global + local tone mapping -> shadow/highlight -> contrast/saturation/sharpen.
Neural paths replace the enhancement (Zero-DCE variants, U-Net) or the denoiser (NAFNet).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from . import metrics as M
from . import neural, tone
from .align import ecc_align
from .common import Profiler, linear_to_srgb, luminance, srgb_to_linear, to_u8

DEFAULTS = dict(
    model="classical",  # classical | opencv_baseline | zero_dce_ttt | zero_dce_pp | zero_dce_pp_mlx | zero_dce_pp_coreml | retinexnet | unet_night | nafnet_night | restormer_denoise
    auto_exposure=True,
    exposure_comp=0.0,  # EV
    nr_strength=0.6,
    texture=0.5,
    shadow=0.3,
    highlight=0.3,
    color_temp=6500,  # neutral = 6500
    awb=0.7,
    contrast=0.15,
    sharpness=0.3,
    saturation=1.1,
    burst_frames=8,
    dce_iters=60,
    max_gain_ev=9.0,
)


# --------------------------------------------------------------------------- #
# Sensor noise simulation (photon shot noise + read noise + optional Gaussian)
# --------------------------------------------------------------------------- #
def simulate_low_light(clean: np.ndarray, ev_drop: float = 5.0, iso: float = 3200, gaussian_sigma: float = 0.0,
                       n_frames: int = 1, shake_px: float = 0.0, seed: int = 0, full_well: float = 6000.0) -> List[np.ndarray]:
    """Return ``n_frames`` simulated low-light captures (sRGB-encoded, 8-bit quantised) of ``clean``.

    Model: photons = L * full_well * 2^-ev_drop ; shot ~ Poisson(photons) ; read ~ N(0, sigma_r(ISO)) electrons ;
    optional additive Gaussian (in normalised units) ; normalised by full_well, so lower light => darker AND noisier.
    sigma_r(ISO) = 1.5 + 0.8*log2(ISO/100) e- (simplified model, documented in docs/METHODOLOGY.md).
    """
    rng = np.random.default_rng(seed)
    lin = srgb_to_linear(clean).astype(np.float64)
    h, w = lin.shape[:2]
    read = 1.5 + 0.8 * np.log2(max(iso, 100) / 100.0)
    frames = []
    for i in range(n_frames):
        src = lin
        if shake_px > 0 and i > 0:
            M_ = np.float32([[1, 0, rng.normal(0, shake_px)], [0, 1, rng.normal(0, shake_px)]])
            src = cv2.warpAffine(lin.astype(np.float32), M_, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float64)
        photons = np.maximum(src, 0) * full_well * 2.0 ** (-ev_drop)
        shot = rng.poisson(photons).astype(np.float64)
        sig = shot + rng.normal(0, read, shot.shape)
        out = sig / full_well + rng.normal(0, gaussian_sigma, shot.shape)
        out = np.clip(out, 0, 1)
        enc = linear_to_srgb(out.astype(np.float32))
        frames.append((np.round(enc * 255) / 255).astype(np.float32))
    return frames


# --------------------------------------------------------------------------- #
# Detection / exposure
# --------------------------------------------------------------------------- #
def detect_low_light(lin: np.ndarray) -> Dict:
    y = luminance(lin)
    mean_srgb = float(luminance(linear_to_srgb(lin)).mean())
    p99 = float(np.percentile(y, 99))
    geo = float(np.exp(np.mean(np.log(y + 1e-4))))
    score = float(np.clip((0.25 - mean_srgb) / 0.25, 0, 1))
    return {"is_low_light": bool(mean_srgb < 0.22 and p99 < 0.6), "score": score, "mean_srgb_luma": mean_srgb,
            "p99_linear": p99, "geometric_mean_linear": geo, "dark_pixel_pct": float((linear_to_srgb(y) < 0.1).mean() * 100)}


def estimate_exposure_ev(lin: np.ndarray, target: float = 0.18, lo: float = -2.0, hi: float = 9.0) -> float:
    y = luminance(lin)
    keep = np.sort(y.ravel())[: int(y.size * 0.99)]  # ignore brightest 1 % (lamps) so they do not suppress gain
    geo = float(np.exp(np.mean(np.log(keep + 1e-4))))
    return float(np.clip(np.log2(target / max(geo, 1e-5)), lo, hi))


# --------------------------------------------------------------------------- #
# Burst
# --------------------------------------------------------------------------- #
def fuse_burst(frames_srgb: List[np.ndarray], progress: Optional[Callable] = None) -> Dict:
    """Align frames to the sharpest one (ECC) and fuse robustly in the linear domain."""
    lins = [srgb_to_linear(f) for f in frames_srgb]
    # reference = frame with most high-frequency energy relative to its noise is hard; use median-brightness-normalised lap var
    scores = [M.sharpness_laplacian(f) / max(M.noise_sigma(f) ** 2, 1e-9) for f in frames_srgb]
    ri = int(np.argmax(scores))
    ref = lins[ri]
    aligned, infos = [], []
    for i, l in enumerate(lins):
        if i == ri:
            aligned.append(l)
            infos.append({"frame": i, "reference": True})
        else:
            a, info = ecc_align(ref, l)
            aligned.append(a)
            infos.append({"frame": i, **info})
        if progress:
            progress((i + 1) / len(lins))
    stack = np.stack(aligned, 0)
    med = np.median(stack, 0)
    # noise std model: sigma^2 = r^2 + a*signal  (estimate from sqrt-domain Immerkaer sigma of the reference)
    s_ref = M.noise_sigma(np.sqrt(np.maximum(ref, 0)))
    sigma = np.maximum(2 * s_ref * np.sqrt(np.maximum(med, 1e-6)), 1e-4)  # d(x^2)=2x dx
    d = (stack - med[None]) / (sigma[None] * 2.5)
    w = np.exp(-0.5 * d**2)
    fused = (w * stack).sum(0) / np.maximum(w.sum(0), 1e-6)
    rejected = float((w.mean(-1) < 0.2).mean() * 100)
    return {"linear": fused.astype(np.float32), "info": infos, "reference_frame": ri, "rejected_pct": rejected, "n": len(lins)}


# --------------------------------------------------------------------------- #
# Denoising
# --------------------------------------------------------------------------- #
def denoise_vst(lin: np.ndarray, strength: float, texture: float) -> Dict:
    """Square-root variance-stabilising transform -> luma/chroma NLM -> inverse. Strength in [0,1]."""
    if strength <= 1e-3:
        return {"linear": lin, "sigma_before": M.noise_sigma(np.sqrt(np.maximum(lin, 0)))}
    v = np.sqrt(np.maximum(lin, 0))
    vmax = max(float(np.percentile(v, 99.8)), 1e-3)
    vn = np.clip(v / vmax, 0, 1)
    sig = M.noise_sigma(vn)
    u8 = to_u8(vn)
    ycc = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb)
    h = float(np.clip(sig * 255 * (0.8 + 2.2 * strength), 1.0, 45.0))
    y0 = ycc[..., 0].copy()
    y1 = cv2.fastNlMeansDenoising(y0, None, h, 7, 21)
    hc = min(h * 1.8, 60)
    ycc[..., 1] = cv2.fastNlMeansDenoising(ycc[..., 1], None, hc, 5, 21)
    ycc[..., 2] = cv2.fastNlMeansDenoising(ycc[..., 2], None, hc, 5, 21)
    # texture preservation: return residual detail that is clearly above the noise floor
    res = y0.astype(np.float32) - y1.astype(np.float32)
    thr = sig * 255
    t = np.clip((np.abs(res) - 1.2 * thr) / max(2.0 * thr, 1e-3), 0, 1)
    y_final = np.clip(y1.astype(np.float32) + texture * res * t, 0, 255)
    ycc = ycc.astype(np.uint8)
    ycc[..., 0] = y_final.astype(np.uint8)
    den = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 255.0
    out = (den * vmax) ** 2
    return {"linear": out, "sigma_before": float(sig * vmax), "h": h}


# --------------------------------------------------------------------------- #
# Colour
# --------------------------------------------------------------------------- #
def color_restore(lin: np.ndarray, awb: float, color_temp: float) -> np.ndarray:
    y = luminance(lin)
    m = (y > 0.02 * max(y.max(), 1e-6)) & (y < 0.95 * max(y.max(), 1e-6))
    means = lin[m].mean(0) if m.sum() > 100 else lin.reshape(-1, 3).mean(0)
    gw = means.mean() / np.maximum(means, 1e-6)
    gw = np.clip(gw, 0.6, 1.8) ** awb
    g = gw * tone.kelvin_to_gains(color_temp)
    g = g / g[1]
    return lin * g[None, None, :]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def opencv_baseline(img: np.ndarray) -> np.ndarray:
    u8 = to_u8(img)
    dn = cv2.fastNlMeansDenoisingColored(u8, None, 10, 10, 7, 21).astype(np.float32) / 255.0
    mean = max(float(luminance(dn).mean()), 1e-3)
    g = float(np.clip(np.log(0.4) / np.log(mean), 0.25, 1.0))
    return tone.clahe(np.power(dn, g), clip=2.0)


def process(img: np.ndarray, params: Optional[Dict] = None, burst: Optional[List[np.ndarray]] = None,
            linear_input: bool = False, progress: Optional[Callable] = None) -> Dict:
    p = {**DEFAULTS, **(params or {})}
    prof = Profiler()
    stages: Dict[str, np.ndarray] = {}
    report: Dict = {"algorithms": [], "params": p}
    notes: List[str] = []

    def prog(x):
        if progress:
            progress(x)

    model = p["model"]
    if model == "opencv_baseline":
        with prof.stage("opencv_baseline"):
            out = opencv_baseline(linear_to_srgb(img) if linear_input else img)
        report["algorithms"] = ["OpenCV baseline: NLM-colored denoise + gamma lift + CLAHE(L)"]
        report["detection"] = detect_low_light(img if linear_input else srgb_to_linear(img))
        report["exposure"] = {"auto_ev": None, "applied_ev": None, "note": "the OpenCV baseline has no exposure estimate (fixed gamma lift + CLAHE)"}
        return {"image": out, "stages": stages, "report": report, "profile": prof.finish(), "notes": notes}

    # ---- 1. input (+ burst fusion) -------------------------------------------------
    lin = img if linear_input else srgb_to_linear(img)
    if burst and len(burst) > 1 and int(p["burst_frames"]) > 1:
        n = min(len(burst), int(p["burst_frames"]))
        with prof.stage("burst_align_fuse"):
            fu = fuse_burst(burst[:n], lambda x: prog(0.05 + 0.2 * x))
        lin = fu["linear"]
        report["burst"] = {"frames_used": n, "reference_frame": fu["reference_frame"], "ghost_rejected_pct": fu["rejected_pct"], "alignment": fu["info"]}
        report["algorithms"].append(f"ECC alignment + robust Gaussian-weighted fusion of {n} frames")
        stages["fused"] = linear_to_srgb(lin * 2 ** estimate_exposure_ev(lin)).astype(np.float32)
    elif int(p["burst_frames"]) > 1:
        notes.append("Burst fusion skipped: only one frame was provided (upload a burst or use a simulated burst sample).")

    report["detection"] = detect_low_light(lin)
    ev_auto = estimate_exposure_ev(lin, hi=p["max_gain_ev"]) if p["auto_exposure"] else 0.0
    ev = ev_auto + float(p["exposure_comp"])
    report["exposure"] = {"auto_ev": ev_auto, "applied_ev": ev}
    prog(0.3)

    # ---- 2. enhancement branches -----------------------------------------------
    if model == "zero_dce_ttt":
        with prof.stage("denoise_vst_nlm"):
            d = denoise_vst(lin, p["nr_strength"], p["texture"])
        lin = d["linear"]
        report["noise"] = {"sigma_sqrt_domain": d["sigma_before"]}
        stages["denoised"] = linear_to_srgb(lin * 2 ** ev_auto)
        with prof.stage("zero_dce_test_time_optimisation"):
            z = neural.zero_dce_test_time(linear_to_srgb(lin), iters=int(p["dce_iters"]), progress=lambda x: prog(0.3 + 0.4 * x),
                                         target_exposure=float(np.clip(0.5 + 0.03 * p["exposure_comp"], 0.3, 0.8)))
        enh = z["image"]
        report["algorithms"] += ["sqrt-VST + luma/chroma NLM denoise", "Zero-DCE curve net fitted per image (spatial+exposure+colour+TV losses)"]
        report["neural"] = {"device": z["device"], "loss_first": z["loss_first"], "loss_last": z["loss_last"], "iters": z["iters"]}
        lin2 = srgb_to_linear(enh)
        lin2 = color_restore(lin2, p["awb"] * 0.5, p["color_temp"])
        out = linear_to_srgb(lin2)
    elif model in ("zero_dce_pp", "zero_dce_pp_mlx", "zero_dce_pp_coreml", "retinexnet"):
        with prof.stage("denoise_vst_nlm"):
            d = denoise_vst(lin, p["nr_strength"], p["texture"])
        lin = d["linear"]
        with prof.stage("inference_zero_dce_pp"):
            r = neural.run_network(model, linear_to_srgb(lin), tile=640)  # curve net brightens the dark input itself
        report["algorithms"] += ["sqrt-VST + luma/chroma NLM denoise", f"{neural.REGISTRY[model]['label']} inference ({r['device']}, {r['dtype']}, tiled)"]
        report["neural"] = {"device": r["device"], "dtype": r["dtype"], **neural.MANAGER.load_report}
        lin2 = srgb_to_linear(r["image"]) * 2 ** float(p["exposure_comp"])
        lin2 = color_restore(lin2, p["awb"] * 0.5, p["color_temp"])
        out = linear_to_srgb(lin2)
    elif model == "unet_night":
        # trained on exposure-gained noisy inputs (see scripts/train_unet.py): apply the same auto gain, then the network cleans/tones
        x = linear_to_srgb(np.clip(lin * 2.0**ev, 0, 1))
        stages["gained_input"] = x
        with prof.stage("inference_unet_night"):
            r = neural.run_network(model, x, tile=640)
        report["algorithms"] += ["auto-exposure gain", f"{neural.REGISTRY[model]['label']} inference ({r['device']}, {r['dtype']}, tiled)"]
        report["neural"] = {"device": r["device"], "dtype": r["dtype"], **neural.MANAGER.load_report}
        out = linear_to_srgb(color_restore(srgb_to_linear(r["image"]), p["awb"] * 0.5, p["color_temp"]))
    else:  # classical (+ optional NAFNet denoiser)
        gain = 2.0**ev
        if model in ("nafnet_night", "restormer_denoise"):
            x = linear_to_srgb(np.clip(lin * gain, 0, 1))
            with prof.stage("inference_denoiser"):
                r = neural.run_network(model, x, tile=512)
            lin = srgb_to_linear(r["image"])
            gain = 1.0
            report["algorithms"].append(f"{neural.REGISTRY[model]['label']} denoiser ({r['device']}, {r['dtype']}, tiled)")
            report["neural"] = {"device": r["device"], "dtype": r["dtype"], **neural.MANAGER.load_report}
        else:
            with prof.stage("denoise_vst_nlm"):
                d = denoise_vst(lin, p["nr_strength"], p["texture"])
            lin = d["linear"]
            report["noise"] = {"sigma_sqrt_domain": d["sigma_before"]}
            report["algorithms"].append("sqrt-VST + luma/chroma NLM denoise with texture re-injection")
            stages["denoised"] = linear_to_srgb(lin * gain)
        prog(0.55)
        with prof.stage("exposure_wb_tonemap"):
            x = lin * gain
            x = color_restore(x, p["awb"], p["color_temp"])
            y = luminance(x)
            white = max(float(np.percentile(y, 99.5)), 1e-3)
            # extended-Reinhard global curve, then local base/detail mapping, mixed by highlight setting
            yg = y * (1 + y / white**2) / (1 + y)
            xg = tone.apply_luma_gain(x, yg, np.maximum(y, 1e-6))
            xl = tone.local_tonemap(xg, compression=0.25 + 0.5 * p["highlight"], detail=1.0 + 0.5 * p["shadow"])
            x = np.clip(0.5 * xg + 0.5 * xl, 0, None)
            out = linear_to_srgb(x)
        report["algorithms"].append("auto-exposure gain + gray-world/Kelvin white balance + extended-Reinhard + Durand local tone map")

    # ---- 3. finishing (display-referred) ------------------------------------------
    with prof.stage("finishing"):
        out = tone.shadows_highlights(out, p["shadow"], p["highlight"])
        out = np.clip(out, 0, 1)
        out = tone.contrast_curve(out, p["contrast"])
        out = tone.saturation_adjust(out, p["saturation"])
        out = tone.unsharp_luma(out, p["sharpness"], threshold=0.004 + 0.006 * p["nr_strength"])
    prog(1.0)
    return {"image": out.astype(np.float32), "stages": stages, "report": report, "profile": prof.finish(), "notes": notes}
