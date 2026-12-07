"""Benchmarks, parameter-sensitivity sweeps, ablations and dataset evaluation.

Everything here RUNS the real pipelines on inputs with known ground truth and reports the measured numbers.
Nothing is hard-coded; a configuration whose model is unavailable is reported as skipped with the reason.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from . import deblur, hdr, isp, metrics as M, neural, night, samples
from .common import DATA_DIR, Profiler, limit_size, luminance, to_float

SUITES = ("night", "hdr", "isp", "deblur")

DATASETS = {
    "SID": dict(projects=["night", "isp"], layout="data/SID/<camera>/{short,long}/*.ARW (paired short/long exposures)", license="MIT (cchen156/Learning-to-See-in-the-Dark)",
                url="https://github.com/cchen156/Learning-to-See-in-the-Dark"),
    "LOL": dict(projects=["night"], layout="data/LOL/{low,high}/*.png", license="research use (Wei et al. BMVC'18)", url="https://daooshee.github.io/BMVC2018website/"),
    "LOL-v2": dict(projects=["night"], layout="data/LOL-v2/{Real_captured,Synthetic}/{Train,Test}/{Low,Normal}/*.png", license="research use", url="https://github.com/flyywh/CVPR-2020-Semi-Low-Light"),
    "ELD": dict(projects=["night", "isp"], layout="data/ELD/<camera>/<scene>/*.{dng,cr2,arw}", license="research use (Wei et al. CVPR'20)", url="https://github.com/Vandermode/ELD"),
    "HDR+": dict(projects=["hdr", "night"], layout="data/HDRplus/<burst>/payload_N*.dng + merged.dng", license="CC BY-SA 4.0", url="https://hdrplusdata.org"),
    "Kalantari": dict(projects=["hdr"], layout="data/Kalantari/<scene>/{*.tif,exposure.txt,HDRImg.hdr}", license="research use (Kalantari & Ramamoorthi SIGGRAPH'17)", url="https://cseweb.ucsd.edu/~viscomp/projects/SIG17HDR/"),
    "Fairchild": dict(projects=["hdr"], layout="data/Fairchild/<scene>/*.{tif,png,jpg}", license="research use (Fairchild HDR Survey)", url="http://rit-mcsl.org/fairchild/HDR.html"),
    "Zurich-RAW2RGB": dict(projects=["isp"], layout="data/Zurich-RAW2RGB/{raw,canon}/*.{png,dng}", license="research use (Ignatov et al.)", url="https://people.ee.ethz.ch/~ihnatova/pynet.html"),
    "MIT-Adobe-FiveK": dict(projects=["isp"], layout="data/FiveK/{raw,expertC}/*.dng,*.tif", license="see dataset page", url="https://data.csail.mit.edu/graphics/fivek/"),
    "SIDD": dict(projects=["isp", "night"], layout="data/SIDD/<scene>/{NOISY,GT}_SRGB_*.PNG", license="research use (Abdelhamed et al. CVPR'18)", url="https://www.eecs.yorku.ca/~kamel/sidd/"),
    "GoPro": dict(projects=["deblur"], layout="data/GoPro/test/<seq>/{blur,sharp}/*.png", license="research use (Nah et al. CVPR'17)", url="https://seungjunnah.github.io/Datasets/gopro"),
    "RealBlur": dict(projects=["deblur"], layout="data/RealBlur/<scene>/{blur,gt}/*.png", license="research use (Rim et al. ECCV'20)", url="http://cg.postech.ac.kr/research/realblur/"),
    "HIDE": dict(projects=["deblur"], layout="data/HIDE/{test,GT}/*.png", license="research use (Shen et al. ICCV'19)", url="https://github.com/joanshen0508/HA_deblur"),
    "REDS": dict(projects=["deblur"], layout="data/REDS/{val_blur,val_sharp}/<seq>/*.png", license="CC BY 4.0", url="https://seungjunnah.github.io/Datasets/reds"),
    "DVD": dict(projects=["deblur"], layout="data/DVD/quantitative_datasets/<seq>/{input,GT}/*.jpg", license="research use (Su et al. CVPR'17)", url="https://www.cs.ubc.ca/labs/imager/tr/2017/DeepVideoDeblurring/"),
}


def _stat(vals: List[float]) -> Dict:
    a = np.array([v for v in vals if v is not None and np.isfinite(v)], float)
    return {"n": int(a.size), "mean": float(a.mean()) if a.size else None, "std": float(a.std()) if a.size else None}


def _fr(out: np.ndarray, ref: np.ndarray, lp: bool) -> Dict:
    r = M.full_reference(out, ref, lp)
    return {"psnr_db": r["psnr_db"], "ssim": r["ssim"], "lpips": r["lpips"].get("value") if r["lpips"].get("available") else None,
            "delta_e_mean": r["delta_e_2000"]["mean"], "snr_db": r["snr_db"], "lpips_note": None if r["lpips"].get("available") else r["lpips"]["reason"]}


# ----------------------------- case builders / runners --------------------- #
def case_night(sample: str, seed: int = 0, ev_drop: float = 5.0, iso: float = 3200, n: int = 6) -> Dict:
    clean = samples.get_sample(sample, 512)
    fr = night.simulate_low_light(clean, ev_drop, iso, n_frames=n, shake_px=1.0, seed=seed)
    return {"ref": clean, "input": fr[0], "burst": fr, "meta": {"ev_drop": ev_drop, "iso": iso, "frames": n, "seed": seed}}


def run_night(cfg: Dict, case: Dict):
    return night.process(case["input"], cfg, burst=case["burst"])


def case_hdr(sample: str, seed: int = 0, ghost: bool = True) -> Dict:
    b = samples.hdr_bracket(sample, evs=(-3, 0, 3), ghost=ghost, shake_px=1.5, seed=seed)
    return {"ref": None, "bracket": b, "meta": {"ghost": ghost, "seed": seed}}


def run_hdr(cfg: Dict, case: Dict):
    b = case["bracket"]
    return hdr.process(b["frames"], cfg, gt_radiance=b["radiance"], gt_ghost=b["ghost_mask"] if b["ghost_mask"].any() else None)


def isp_params_for(meta: Dict, extra: Optional[Dict] = None) -> Dict:
    p = dict(pattern=meta["pattern"], black_level=meta["black_level"], white_level=meta["white_level"], exposure=-meta["exposure_ev"],
             lens_shading=meta["vignette"], tone="clip", gamma="srgb", sharpen=0.0, sensor_nr=0.4, wb_mode="auto_grayworld")
    p.update(extra or {})
    return p


def case_isp(sample: str, seed: int = 0, pattern: str = "RGGB", iso: float = 800, kelvin: float = 4500) -> Dict:
    img = samples.get_sample(sample, 512)
    sim = isp.simulate_raw(img, pattern, iso=iso, kelvin=kelvin, seed=seed)
    return {"ref": sim["reference"], "sim": sim, "meta": {"pattern": pattern, "iso": iso, "kelvin": kelvin, "seed": seed}}


def run_isp(cfg: Dict, case: Dict):
    sim = case["sim"]
    return isp.process(sim["raw"], isp_params_for(sim["meta"], cfg), meta=sim["meta"])


def case_deblur(sample: str, seed: int = 0, mode: str = "linear", length: float = 15, angle: float = 25, noise: float = 0.002) -> Dict:
    sharp = samples.get_sample(sample, 512)
    d = deblur.simulate_degradation(sharp, mode, length, angle, 0.6, noise, seed)
    return {"ref": sharp, "input": d["blurred"], "psf": d["psf"], "meta": {"mode": mode, "length": length, "angle": angle, "noise": noise, "seed": seed}}


def run_deblur(cfg: Dict, case: Dict):
    return deblur.process(case["input"], cfg, sharp=case["ref"], true_psf=case["psf"])


CASES = {"night": case_night, "hdr": case_hdr, "isp": case_isp, "deblur": case_deblur}
RUNNERS = {"night": run_night, "hdr": run_hdr, "isp": run_isp, "deblur": run_deblur}

DEFAULT_CONFIGS = {
    "night": [("OpenCV baseline", {"model": "opencv_baseline"}), ("Classical (single frame)", {"model": "classical", "burst_frames": 1}),
              ("Classical + 6-frame burst", {"model": "classical", "burst_frames": 6}), ("Zero-DCE test-time", {"model": "zero_dce_ttt", "burst_frames": 1, "dce_iters": 50}),
              ("U-Net (local)", {"model": "unet_night", "burst_frames": 1}), ("Zero-DCE++ pretrained", {"model": "zero_dce_pp", "burst_frames": 1}), ("Zero-DCE++ (MLX)", {"model": "zero_dce_pp_mlx", "burst_frames": 1}), ("Zero-DCE++ (Core ML)", {"model": "zero_dce_pp_coreml", "burst_frames": 1}), ("NAFNet", {"model": "nafnet_night", "burst_frames": 1}), ("Restormer", {"model": "restormer_denoise", "burst_frames": 1}), ("RetinexNet", {"model": "retinexnet", "burst_frames": 1})],
    "hdr": [("Mertens fusion", {"method": "mertens"})] + [(f"Debevec + {t}", {"method": "debevec", "tonemap": t}) for t in ("reinhard", "drago", "mantiuk", "durand", "filmic")] + [("AHDRNet + reinhard", {"method": "ahdrnet", "tonemap": "reinhard"}), ("Debevec + HDRNet-style (local)", {"method": "hdrnet"})],
    "isp": [("Bilinear", {"demosaic": "bilinear"}), ("Malvar-He-Cutler", {"demosaic": "malvar"}), ("VNG (OpenCV)", {"demosaic": "vng"}), ("Edge-aware (OpenCV)", {"demosaic": "edge_aware"}),
            ("U-Net ISP (local)", {"model": "unet_isp"}), ("Light CNN ISP (local)", {"model": "light_cnn_isp"}), ("DeepISP-style (local)", {"model": "deepisp"}), ("PyNET (end-to-end)", {"model": "pynet"})],
    "deblur": [("Wiener (auto PSF)", {"algorithm": "wiener"}), ("Richardson-Lucy (auto PSF)", {"algorithm": "rl"}), ("Richardson-Lucy (blind multi-scale)", {"algorithm": "rl", "kernel_mode": "blind"}),
               ("U-Net (local)", {"algorithm": "unet_deblur"}), ("NAFNet-GoPro", {"algorithm": "nafnet_deblur"}), ("Restormer-deblur", {"algorithm": "restormer_deblur"}), ("MPRNet-deblur", {"algorithm": "mprnet"}), ("DeblurGAN-v2", {"algorithm": "deblurgan_v2"})],
}

CLASSICAL_LABELS = {"OpenCV baseline", "Classical (single frame)", "Classical + 6-frame burst", "Mertens fusion", "Bilinear", "Malvar-He-Cutler", "VNG (OpenCV)",
                    "Edge-aware (OpenCV)", "Wiener (auto PSF)", "Richardson-Lucy (auto PSF)", "Richardson-Lucy (blind multi-scale)"}


def _eval_one(suite: str, cfg: Dict, case: Dict, lp: bool) -> Dict:
    t = time.perf_counter()
    r = RUNNERS[suite](cfg, case)
    out = {"profile": r["profile"], "latency_ms": r["profile"]["latency_ms"], "peak_rss_mb": r["profile"]["peak_rss_mb"]}
    if suite == "hdr":
        m = r["metrics"]
        out.update({"dynamic_range_stops": m["dynamic_range_stops"], "radiance_rmse_stops": m.get("radiance_log2_rmse_stops"), "highlight_clip_pct": m["clipping"]["highlight_pct"],
                    "shadow_clip_pct": m["clipping"]["shadow_pct"], "shadow_detail": m["shadow_detail"], "ghosting_error_stops": m.get("ghosting_error_stops")})
    else:
        ref = case["ref"]
        out.update(_fr(r["image"], ref, lp))
        if suite == "isp" and "wb_angular_error_deg" in r["diagnostics"]:
            out["wb_angular_error_deg"] = r["diagnostics"]["wb_angular_error_deg"]
        if suite == "deblur":
            out["kernel_ncc"] = r["metrics"].get("kernel_similarity_ncc")
            out["residual_blur_ratio"] = r["metrics"]["residual_blur"]["ratio_to_sharp"]
        if suite == "night":
            out["noise_sigma"] = M.noise_sigma(r["image"])
        if suite == "isp":
            out["noise_sigma"] = M.noise_sigma(r["image"])
    out["device"] = (r.get("report", {}).get("neural") or r.get("diagnostics", {}).get("neural") or {}).get("device", "cpu")
    out["image_preview"] = r["image"]
    return out


def benchmark(suite: str, sample_names: List[str], configs: Optional[List] = None, seeds=(0,), lp: bool = True, case_kwargs: Optional[Dict] = None,
              progress: Optional[Callable] = None) -> Dict:
    configs = configs or DEFAULT_CONFIGS[suite]
    rows, skipped = [], []
    total = len(configs) * len(sample_names) * len(seeds)
    done = 0
    for label, cfg in configs:
        per = []
        reason = None
        for s in sample_names:
            for sd in seeds:
                try:
                    case = CASES[suite](s, sd, **(case_kwargs or {}))
                    res = _eval_one(suite, cfg, case, lp)
                    res.pop("image_preview", None)
                    per.append(res)
                except Exception as e:  # unavailable model / backend error: say so, do not substitute
                    reason = f"{type(e).__name__}: {str(e)[:200]}"
                    break
                done += 1
                if progress:
                    progress(done / total)
            if reason:
                break
        if reason or not per:
            skipped.append({"label": label, "config": cfg, "reason": reason})
            done += len(sample_names) * len(seeds) - len(per)
            continue
        keys = [k for k in per[0] if isinstance(per[0][k], (int, float)) and not isinstance(per[0][k], bool)]
        agg = {k: _stat([p.get(k) for p in per]) for k in keys}
        is_nn = (cfg.get("model") in neural.REGISTRY and neural.REGISTRY[cfg["model"]]["kind"] != "unavailable") or cfg.get("algorithm") in neural.REGISTRY or cfg.get("method") in ("ahdrnet", "hdrnet")
        rows.append({"label": label, "config": cfg, "family": "neural" if is_nn else "classical", "n": len(per), "metrics": agg,
                     "device": per[0].get("device")})
    return {"suite": suite, "samples": sample_names, "seeds": list(seeds), "rows": rows, "skipped": skipped}


def sensitivity(suite: str, sample: str, param: str, values: List, base: Optional[Dict] = None, seed: int = 0, lp: bool = False,
                case_kwargs: Optional[Dict] = None, progress: Optional[Callable] = None) -> Dict:
    case = CASES[suite](sample, seed, **(case_kwargs or {}))
    pts = []
    for i, v in enumerate(values):
        cfg = {**(base or {}), param: v}
        try:
            r = _eval_one(suite, cfg, case, lp)
            r.pop("image_preview", None)
            pts.append({"value": v, **{k: r[k] for k in r if isinstance(r[k], (int, float)) and r[k] is not None}})
        except Exception as e:
            pts.append({"value": v, "error": f"{type(e).__name__}: {str(e)[:120]}"})
        if progress:
            progress((i + 1) / len(values))
    return {"suite": suite, "param": param, "sample": sample, "points": pts}


ABLATIONS = {
    "night": [("Full pipeline", {}), ("− burst fusion", {"burst_frames": 1}), ("− denoising", {"nr_strength": 0.0}), ("− shadow/highlight", {"shadow": 0.0, "highlight": 0.0}),
              ("− colour restoration", {"awb": 0.0, "color_temp": 6500}), ("− sharpening", {"sharpness": 0.0}), ("− contrast", {"contrast": 0.0})],
    "hdr": [("Full pipeline", {}), ("− ghost suppression", {"ghost_suppression": 0.0}), ("− alignment", {"align": "none"}), ("− Debevec calibration (sRGB curve)", {"response": "srgb"}),
            ("− local contrast / shadow recovery", {"local_contrast": 0.0, "shadow_recovery": 0.0}), ("− highlight compression", {"highlight_compression": 0.0})],
    "isp": [("Full pipeline", {}), ("− defective-pixel correction", {"dpc": False}), ("− lens shading correction", {"lens_shading": 0.0}), ("− sensor noise reduction", {"sensor_nr": 0.0}),
            ("− Malvar (bilinear demosaic)", {"demosaic": "bilinear"}), ("− CA correction", {"ca_correct": False}), ("− auto WB (unit gains)", {"wb_mode": "manual", "wb_gains": [1.0, 1.0, 1.0]})],
    "deblur": [("Full pipeline (RL, auto PSF)", {"algorithm": "rl"}), ("Wiener instead of RL", {"algorithm": "wiener"}), ("− edge/texture recovery", {"sharpness": 0.0}),
               ("Detector-only PSF (no search)", {"kernel_mode": "parametric"}), ("5 RL iterations", {"iterations": 5}), ("100 % strength", {"strength": 1.0})],
}


def ablation(suite: str, sample: str, seed: int = 0, lp: bool = False, progress: Optional[Callable] = None, case_kwargs: Optional[Dict] = None) -> Dict:
    case = CASES[suite](sample, seed, **(case_kwargs or {}))
    rows = []
    items = ABLATIONS[suite]
    for i, (label, cfg) in enumerate(items):
        try:
            r = _eval_one(suite, cfg, case, lp)
            r.pop("image_preview", None)
            rows.append({"label": label, "config": cfg, **{k: r[k] for k in r if isinstance(r[k], (int, float)) and r[k] is not None}})
        except Exception as e:
            rows.append({"label": label, "config": cfg, "error": f"{type(e).__name__}: {str(e)[:120]}"})
        if progress:
            progress((i + 1) / len(items))
    return {"suite": suite, "sample": sample, "rows": rows}


# ----------------------------- datasets ------------------------------------ #
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def dataset_status() -> List[Dict]:
    out = []
    for name, d in DATASETS.items():
        folder = DATA_DIR / name.replace("+", "plus") if False else DATA_DIR / name
        alt = DATA_DIR / name.replace("+", "plus")
        p = folder if folder.exists() else alt
        n = sum(1 for _ in p.rglob("*")) if p.exists() else 0
        out.append({"name": name, **d, "installed": bool(p.exists() and n > 0), "files": n, "path": str(p)})
    return out


def _pairs(folder: Path, in_names=("low", "blur", "input", "short", "noisy"), gt_names=("high", "sharp", "gt", "target", "long", "normal", "expertc")) -> List:
    pairs = []
    for ind in folder.rglob("*"):
        if ind.is_dir() and ind.name.lower() in in_names:
            for gtn in gt_names:
                gt = ind.parent / next((c.name for c in ind.parent.iterdir() if c.is_dir() and c.name.lower() == gtn), "__none__")
                if gt.exists():
                    for f in sorted(ind.iterdir()):
                        if f.suffix.lower() in IMG_EXT and (gt / f.name).exists():
                            pairs.append((f, gt / f.name))
                    break
    return pairs


def dataset_eval(name: str, suite: str, config: Optional[Dict] = None, limit: int = 8, max_side: int = 640, lp: bool = True, progress: Optional[Callable] = None) -> Dict:
    if name not in DATASETS:
        raise KeyError(name)
    folder = DATA_DIR / name
    if not folder.exists() or not any(folder.iterdir()):
        return {"available": False, "dataset": name, "reason": f"dataset not installed at {folder}. Expected layout: {DATASETS[name]['layout']}. See scripts/download_datasets.py.", "url": DATASETS[name]["url"]}
    pairs = _pairs(folder)[:limit]
    if suite not in DATASETS[name]["projects"]:
        return {"available": False, "dataset": name, "reason": f"{name} is not used for {suite}"}
    if not pairs:
        return {"available": False, "dataset": name, "reason": f"no (input, target) image pairs found under {folder} in a standard low/high | blur/sharp layout (RAW formats need the ISP tab)."}
    rows = []
    for i, (fi, ft) in enumerate(pairs):
        x = limit_size(to_float(cv2.cvtColor(cv2.imread(str(fi), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)), max_side)
        y = limit_size(to_float(cv2.cvtColor(cv2.imread(str(ft), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)), max_side)
        y = cv2.resize(y, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_AREA)
        r = night.process(x, config or {"model": "classical", "burst_frames": 1}) if suite == "night" else deblur.process(x, config or {"algorithm": "rl"}, sharp=y)
        m = _fr(r["image"], y, lp)
        base = _fr(x, y, lp)
        rows.append({"file": fi.name, "input_psnr": base["psnr_db"], "psnr": m["psnr_db"], "ssim": m["ssim"], "lpips": m["lpips"], "latency_ms": r["profile"]["latency_ms"]})
        if progress:
            progress((i + 1) / len(pairs))
    agg = {k: _stat([r[k] for r in rows]) for k in ("input_psnr", "psnr", "ssim", "lpips", "latency_ms")}
    return {"available": True, "dataset": name, "suite": suite, "n": len(rows), "aggregate": agg, "rows": rows}
