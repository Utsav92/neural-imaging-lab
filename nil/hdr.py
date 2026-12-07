"""Project 2 – Smart HDR: multi-exposure fusion and HDR radiance reconstruction.

Algorithms: MTB / optical-flow alignment, Debevec response calibration + weighted radiance merge, Mertens fusion,
ghost detection/suppression, Reinhard / Drago / Mantiuk / Durand(local) / filmic tone mapping, adaptive contrast.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from . import metrics as M
from . import tone
from . import neural
from .align import dense_flow, flow_to_rgb, mtb_align, warp_with_flow
from .common import Profiler, colormap, linear_to_srgb, luminance, normalize_vis, srgb_to_linear, to_u8

DEFAULTS = dict(
    method="debevec",  # debevec | mertens | ahdrnet (3 frames, pretrained) | hdrnet (Debevec radiance + locally trained learned tone mapper)
    tonemap="reinhard",  # reinhard | drago | mantiuk | durand | filmic
    evs=None,  # list of EVs; None => estimate from the images
    align="mtb",  # none | mtb | flow_dis | flow_farneback | flow_raft
    response="debevec",  # debevec (calibrated) | srgb (assume sRGB curve)
    ghost_suppression=0.8,
    highlight_compression=0.3,
    shadow_recovery=0.3,
    local_contrast=0.3,
    saturation=1.1,
    gamma=1.0,  # extra display gamma (1 = none)
    w_contrast=1.0, w_saturation=1.0, w_exposure=1.0,  # Mertens weights
    exposure_scale=1.0,
)


def estimate_evs(frames: List[np.ndarray]) -> List[float]:
    """Relative EV of each frame (reference = frame of median brightness => EV 0) from pixel statistics.

    For frame pairs (sorted by brightness) uses the median ratio of linearised values over pixels that are well exposed in both.
    """
    lins = [srgb_to_linear(f) for f in frames]
    lum = [luminance(l) for l in lins]
    order = np.argsort([float(l.mean()) for l in lum])
    ev = np.zeros(len(frames))
    for a, b in zip(order[:-1], order[1:]):
        ya, yb = lum[a], lum[b]
        ok = (ya > 0.01) & (ya < 0.85) & (yb > 0.01) & (yb < 0.85)
        if ok.sum() < 500:
            ok = (ya > 0.003) & (yb < 0.98)
        r = np.median(yb[ok] / np.maximum(ya[ok], 1e-6)) if ok.sum() > 50 else 1.0
        ev[b] = ev[a] + float(np.log2(max(r, 1e-3)))
    ev -= ev[order[len(order) // 2]]
    return ev.tolist()


def hat(z: np.ndarray) -> np.ndarray:
    """Debevec weighting on [0,1] encoded values (peaks at mid-grey, ~0 at the extremes)."""
    return np.clip(1.0 - np.abs(2 * z - 1) ** 6, 1e-3, 1.0)


def calibrate_response(frames: List[np.ndarray], evs: List[float]) -> Optional[np.ndarray]:
    if len(frames) < 3:
        return None
    small = []
    for f in frames:
        s = min(1.0, 400 / max(f.shape[:2]))
        g = cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else f
        small.append(cv2.cvtColor(to_u8(g), cv2.COLOR_RGB2BGR))
    times = np.power(2.0, np.asarray(evs, np.float32)).astype(np.float32)
    try:
        resp = cv2.createCalibrateDebevec(samples=120, lambda_=15.0, random=False).process(small, times)  # (256,1,3) BGR, LINEAR response
        resp = resp[:, 0, ::-1].astype(np.float64)  # -> RGB
        if not np.all(np.isfinite(resp)) or resp[255].min() <= 0:
            return None
        return np.maximum(resp, 1e-6)
    except cv2.error:
        return None


def linearize(frame: np.ndarray, response: Optional[np.ndarray]) -> np.ndarray:
    if response is None:
        return srgb_to_linear(frame)
    idx = np.clip((frame * 255 + 0.5).astype(np.int32), 0, 255)
    out = np.stack([response[idx[..., c], c] for c in range(3)], -1)  # response is already linear (OpenCV)
    return out.astype(np.float32)


def detect_ghosts(lins: List[np.ndarray], frames: List[np.ndarray], evs: List[float], ref: int, thr: float = 0.45) -> Dict:
    """Per-frame inconsistency vs the reference after exposure normalisation.

    Two complementary tests per non-reference frame, both in stops and both restricted to where the *reference* is
    reliable (encoded 0.12-0.92):
      1. two-sided: |log2 difference| after exposure normalisation where BOTH frames are well exposed;
      2. one-sided: the reference predicts the frame's value (ref x 2^dEV). If the frame is clipped (white or black)
         where the prediction is far from clipping, the content must have changed - this catches moving objects in
         regions where the other exposure is saturated and a two-sided comparison is impossible.
    ``thr`` is in stops. Differences are smoothed to suppress sensor noise.
    """
    ref_lin = cv2.GaussianBlur(np.maximum(luminance(lins[ref]), 1e-5), (0, 0), 1.5)  # smoothed: the prediction is amplified by up to 2^dEV
    ref_y = np.maximum(luminance(lins[ref]), 1e-5)
    zr = luminance(frames[ref])
    ref_ok = cv2.erode(((zr > 0.12) & (zr < 0.92)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    score = np.zeros(ref_y.shape, np.float32)
    for i, l in enumerate(lins):
        if i == ref:
            continue
        zi = luminance(frames[i])
        # 1. two-sided
        y = np.maximum(luminance(l), 1e-5) * 2.0 ** (evs[ref] - evs[i])
        valid = (zi > 0.12) & (zi < 0.92) & ref_ok
        valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        d = cv2.GaussianBlur(np.abs((np.log2(y) - np.log2(ref_y)).astype(np.float32)), (0, 0), 2.0)
        score = np.maximum(score, np.where(valid, d, 0))
        # 2. one-sided clipping contradictions
        pred = ref_lin * 2.0 ** (evs[i] - evs[ref])  # predicted linear value in frame i (unclipped)
        sat_lin, dark_lin = float(srgb_to_linear(np.float32(0.95))), float(srgb_to_linear(np.float32(0.06)))
        clipped_hi = cv2.GaussianBlur((zi > 0.97).astype(np.float32), (0, 0), 1.5) > 0.5
        clipped_lo = cv2.GaussianBlur((zi < 0.03).astype(np.float32), (0, 0), 1.5) > 0.5
        stops_hi = np.log2(sat_lin / pred)   # >0: prediction is this many stops below the clip level
        stops_lo = np.log2(pred / dark_lin)  # >0: prediction is this many stops above the black level
        contra = np.where(clipped_hi & ref_ok, np.maximum(stops_hi, 0), 0) + np.where(clipped_lo & ref_ok, np.maximum(stops_lo, 0), 0)
        score = np.maximum(score, cv2.GaussianBlur(contra.astype(np.float32), (0, 0), 1.5))
    mask = score > thr
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.dilate(mask, np.ones((11, 11), np.uint8)).astype(bool)
    return {"score": score, "mask": mask}


def merge_radiance(lins: List[np.ndarray], frames: List[np.ndarray], evs: List[float], ref: int, ghost_w: Optional[List[np.ndarray]] = None) -> np.ndarray:
    num = np.zeros_like(lins[0], np.float64)
    den = np.zeros_like(lins[0], np.float64)
    for i, (l, f) in enumerate(zip(lins, frames)):
        w = hat(f)
        if ghost_w is not None:
            w = w * ghost_w[i][..., None]
        num += w * l / (2.0 ** evs[i])
        den += w
    rad = num / np.maximum(den, 1e-6)
    # fully saturated / empty pixels: fall back on the darkest frame (highlights) – brightest frame for blacks
    dark = int(np.argmin(evs))
    bad = den.max(-1) < 0.01
    rad[bad] = (lins[dark] / 2.0 ** evs[dark])[bad]
    return rad.astype(np.float32)


def apply_tonemap(rad: np.ndarray, name: str, gamma_disp: float = 1.0) -> np.ndarray:
    """Radiance (linear, arbitrary scale) -> display sRGB-encoded image."""
    y = luminance(rad)
    key = float(np.exp(np.mean(np.log(np.maximum(y, 1e-6)))))
    x = rad * (0.18 / max(key, 1e-6))  # auto-key to mid-grey
    if name == "reinhard":
        out = tone.reinhard(x, intensity=0.0, light_adapt=0.9, color_adapt=0.0, gamma=2.2)
    elif name == "drago":
        out = tone.drago(x, bias=0.85, saturation=1.0, gamma=2.2)
    elif name == "mantiuk":
        out = tone.mantiuk(x, scale=0.9, saturation=1.0, gamma=2.2)
    elif name == "durand":
        out = linear_to_srgb(np.clip(tone.local_tonemap(x, compression=0.7, detail=1.1), 0, 1))
    elif name == "filmic":
        out = tone.filmic(x, 1.0)
    else:
        raise ValueError(f"unknown tone-mapper '{name}'")
    return np.nan_to_num(np.clip(out, 0, 1)).astype(np.float32)


def process(frames: List[np.ndarray], params: Optional[Dict] = None, progress: Optional[Callable] = None,
            gt_radiance: Optional[np.ndarray] = None, gt_ghost: Optional[np.ndarray] = None) -> Dict:
    p = {**DEFAULTS, **(params or {})}
    if len(frames) < 2:
        raise ValueError("HDR needs at least 2 differently exposed frames")
    prof = Profiler()
    prog = progress or (lambda x: None)
    diag: Dict = {"algorithms": []}
    h, w = frames[0].shape[:2]
    frames = [f if f.shape[:2] == (h, w) else cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in frames]

    # sort by brightness (under -> over)
    order = np.argsort([float(luminance(f).mean()) for f in frames])
    frames = [frames[i] for i in order]
    with prof.stage("ev_estimation"):
        if p["evs"] and len(p["evs"]) == len(order):
            evs = [float(p["evs"][i]) for i in order]
            diag["ev_source"] = "user-supplied"
        else:
            evs = estimate_evs(frames)
            diag["ev_source"] = "estimated from pixel statistics"
        evs = list(np.asarray(evs) - np.sort(evs)[len(evs) // 2] if p["evs"] is None else evs)
    diag["evs"] = evs
    ref = int(np.argsort(evs)[len(evs) // 2])
    diag["reference_frame"] = ref
    prog(0.1)

    with prof.stage("alignment"):
        if p["align"] == "mtb":
            frames, info = mtb_align(frames)
            diag["alignment"] = {"method": "Ward MTB (global translation)", "shifts": info}
            diag["algorithms"].append("MTB alignment")
        elif p["align"].startswith("flow_"):
            meth = p["align"][5:]
            # flow between differently exposed frames: normalise brightness first
            norm = [np.clip(f / max(luminance(f).mean(), 1e-6) * 0.4, 0, 1) for f in frames]
            nf = []
            for i, f in enumerate(frames):
                if i == ref:
                    nf.append(f)
                    continue
                fl = dense_flow(norm[ref], norm[i], meth)
                nf.append(warp_with_flow(f, fl))
            frames = nf
            diag["alignment"] = {"method": f"dense optical flow ({meth})"}
            diag["algorithms"].append(f"optical-flow alignment ({meth})")
        else:
            diag["alignment"] = {"method": "none"}
    prog(0.3)

    with prof.stage("response_and_linearise"):
        resp = calibrate_response(frames, evs) if (p["response"] == "debevec" and p["method"] in ("debevec", "hdrnet")) else None
        diag["response"] = "Debevec-Malik calibrated" if resp is not None else "assumed sRGB curve"
        lins = [linearize(f, resp) for f in frames]
        # Debevec response is only defined up to scale; normalise so the reference frame mean matches the sRGB-linear mean
        if resp is not None:
            s = float(srgb_to_linear(frames[ref]).mean() / max(lins[ref].mean(), 1e-9))
            lins = [l * s for l in lins]
    with prof.stage("ghost_detection"):
        gh = detect_ghosts(lins, frames, evs, ref)
        diag["ghost_fraction_pct"] = float(gh["mask"].mean() * 100)
    prog(0.5)

    ghost_w = None
    if p["ghost_suppression"] > 0:
        soft = cv2.GaussianBlur(gh["mask"].astype(np.float32), (0, 0), 6)
        gw = 1 - np.clip(soft * p["ghost_suppression"], 0, 1)
        ghost_w = [np.ones_like(gw) if i == ref else gw for i in range(len(frames))]
        diag["algorithms"].append(f"ghost suppression ({p['ghost_suppression']:.2f}): non-reference frames down-weighted inside ghost mask")

    with prof.stage("merge"):
        rad = merge_radiance(lins, frames, evs, ref, ghost_w)  # always computed: radiance map is a deliverable
        if p["method"] == "ahdrnet":
            if len(frames) != 3:
                raise ValueError("AHDRNet needs exactly 3 exposures (dark, reference, bright)")
            r = neural.run_ahdr(frames, evs)
            rad = r["radiance"]
            diag["neural"] = {"device": r["device"], "dtype": r["dtype"], **neural.MANAGER.load_report}
            diag["algorithms"].append(f"AHDRNet attention-guided merge ({r['device']}, {r['dtype']}); radiance capped at 1.0 reference-units by the network's sigmoid output; ghost suppression is learned, not the heuristic mask")
        if p["method"] == "hdrnet":
            r = neural.run_hdrnet(rad)
            tm = r["image"]
            diag["neural"] = {"device": r["device"], "dtype": r["dtype"], **neural.MANAGER.load_report}
            diag["algorithms"].append(f"Debevec radiance merge + HDRNet-style bilateral-grid tone mapping ({r['device']}); locally trained, distilled from the Durand operator, so the tone-mapping controls are bypassed")
        if p["method"] == "mertens":
            fs = frames
            if ghost_w is not None:  # replace inconsistent pixels by reference-frame content (exposure matched)
                fs = []
                for i, f in enumerate(frames):
                    if i == ref:
                        fs.append(f)
                        continue
                    matched = linear_to_srgb(np.clip(lins[ref] * 2.0 ** (evs[i] - evs[ref]), 0, 1))
                    a = (1 - ghost_w[i])[..., None]
                    fs.append(f * (1 - a) + matched * a)
            mm = cv2.createMergeMertens(p["w_contrast"], p["w_saturation"], p["w_exposure"])
            fused = mm.process([cv2.cvtColor(to_u8(f), cv2.COLOR_RGB2BGR) for f in fs])  # uint8 input: OpenCV 5 float input is 0-255
            fused = cv2.cvtColor(np.clip(fused, 0, 1).astype(np.float32), cv2.COLOR_BGR2RGB)
            tm = fused
            diag["algorithms"].append(f"Mertens exposure fusion (contrast {p['w_contrast']}, saturation {p['w_saturation']}, exposure {p['w_exposure']})")
        elif p["method"] == "debevec":
            diag["algorithms"].append(f"Debevec weighted radiance merge ({diag['response']}) + {p['tonemap']} tone mapping")
    prog(0.7)

    with prof.stage("tone_mapping_and_finish"):
        if p["method"] not in ("mertens", "hdrnet"):
            rad_hc = tone.highlight_compress(rad, p["highlight_compression"])
            tm = apply_tonemap(rad_hc * p["exposure_scale"], p["tonemap"])
        out = tone.shadows_highlights(tm, p["shadow_recovery"], 0.0)
        out = np.clip(out, 0, 1)
        out = tone.local_contrast(out, p["local_contrast"])
        out = tone.saturation_adjust(out, p["saturation"])
        if abs(p["gamma"] - 1.0) > 1e-3:
            out = np.power(np.clip(out, 0, 1), 1.0 / p["gamma"])
        out = np.clip(out, 0, 1).astype(np.float32)
    prog(0.9)

    # --- visual maps --------------------------------------------------------------
    y = np.maximum(luminance(rad), 1e-8)
    lo, hi = np.log2(np.percentile(y, 0.2)), np.log2(np.percentile(y, 99.8))
    rad_vis = colormap(normalize_vis(np.log2(y), lo, hi), cv2.COLORMAP_TURBO)
    hi_mask, sh_mask = M.clipping_masks(out)
    maps = {
        "radiance_log2": rad_vis,
        "highlight_clipping": _overlay(out, hi_mask, (1, 0.15, 0.1)),
        "shadow_clipping": _overlay(out, sh_mask, (0.1, 0.5, 1)),
        "ghost_map": colormap(np.clip(gh["score"] / 1.0, 0, 1), cv2.COLORMAP_MAGMA),
    }
    # --- metrics ------------------------------------------------------------------
    ev_hist, edges = np.histogram(np.log2(y), bins=64, range=(lo - 1, hi + 1))
    metrics = {
        "dynamic_range_stops": M.dynamic_range_stops(rad),
        "input_dynamic_range_stops_max_single_frame": max(M.dynamic_range_stops(l) for l in lins),
        "clipping": M.clipping_pct(out),
        "reference_frame_clipping": M.clipping_pct(frames[ref]),
        "shadow_detail": M.shadow_detail(out),
        "shadow_detail_reference_frame": M.shadow_detail(frames[ref]),
        "ghost_fraction_pct": diag["ghost_fraction_pct"],
        "hdr_vdp": M.na("HDR-VDP is a MATLAB/closed toolbox and is not bundled; use scripts/ or the official implementation for a perceptual HDR metric."),
    }
    metrics["radiance_source"] = ("Debevec weighted merge" if p["method"] == "debevec" else
                                  "AHDRNet output (sigmoid-capped at 1.0 reference units)" if p["method"] == "ahdrnet" else
                                  "Debevec weighted merge (tone mapping by the HDRNet-style network)" if p["method"] == "hdrnet" else
                                  "Mertens fusion outputs an LDR image only; the radiance map/DR/RMSE below come from an sRGB-assumed Debevec-style merge shown for visualisation")
    if gt_radiance is not None and p["method"] in ("debevec", "ahdrnet", "hdrnet"):
        gt = gt_radiance
        ra = rad / max(float(np.median(luminance(rad))), 1e-9) * float(np.median(luminance(gt)))
        e = np.log2(np.maximum(luminance(ra), 1e-6)) - np.log2(np.maximum(luminance(gt), 1e-6))
        metrics["radiance_log2_rmse_stops"] = float(np.sqrt(np.mean(e**2)))
        metrics["radiance_log2_mae_stops"] = float(np.mean(np.abs(e)))
        if gt_ghost is not None and gt_ghost.any():
            reg = cv2.dilate(gt_ghost.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            metrics["ghosting_error_stops"] = float(np.mean(np.abs(e[reg])))
            inter = (gh["mask"] & gt_ghost).sum()
            metrics["ghost_detection_recall"] = float(inter / max(gt_ghost.sum(), 1))
    elif gt_radiance is not None:
        metrics["radiance_log2_rmse_stops"] = None
        metrics["ghosting_error_stops"] = None
    diag["exposure_histogram"] = {"counts": ev_hist.tolist(), "edges_log2": edges.tolist()}
    return {"image": out, "radiance": rad, "tonemapped_raw": tm, "frames_sorted": frames, "evs": evs, "maps": maps, "metrics": metrics,
            "diagnostics": diag, "profile": prof.finish(), "params": p}


def _overlay(img: np.ndarray, mask: np.ndarray, color) -> np.ndarray:
    g = np.repeat(luminance(img)[..., None] * 0.6, 3, -1)
    g[mask] = np.array(color, np.float32)
    return g
