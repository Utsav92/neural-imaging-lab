"""Neural Imaging Lab – FastAPI backend. Run:  ./run.sh   (or  .venv/bin/python app.py)

All processing is local. Heavy work executes on a single worker thread (one neural model resident at a time).
"""
from __future__ import annotations

import io
import json
import os
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

from nil import bench, deblur, hdr, isp, metrics as M, neural, night, samples
from nil import service as S
from nil.common import (linear_to_srgb, CACHE, RESULTS_DIR, ROOT, VIDEO_EXTS, RAW_EXTS, decode_image, digest, encode_jpeg, encode_png, limit_size, load_raw_mosaic, luminance,
                        srgb_to_linear, to_u8)
from nil.service import ASSETS, JOBS, analyze, clean_params, history_add, img_url, jsonable, pack_maps

app = FastAPI(title="Neural Imaging Lab", version="1.0.0")
(ROOT / "static").mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")
GROUPS: Dict[str, Dict] = {}  # ground-truth bundles of simulated samples (HDR radiance etc.)
BENCH_FILE = RESULTS_DIR / "bench_latest.json"
BENCH_LATEST: Dict[str, Any] = json.loads(BENCH_FILE.read_text()) if BENCH_FILE.exists() else {}


def err(status: int, msg: str):
    raise HTTPException(status_code=status, detail=msg)


# --------------------------------------------------------------------------- #
# Static / system
# --------------------------------------------------------------------------- #
@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse((ROOT / "index.html").read_text(encoding="utf-8"))


@app.get("/api/system")
def system(full: bool = False):
    return S.system_snapshot(full)


@app.get("/api/models")
def models(task: Optional[str] = None):
    return {"models": neural.list_models(task), "loaded": neural.MANAGER.status()}


@app.post("/api/models/unload")
def models_unload():
    neural.MANAGER.unload()
    return {"loaded": neural.MANAGER.status()}


@app.get("/api/datasets")
def datasets():
    return {"datasets": bench.dataset_status()}


@app.get("/api/samples")
def samples_list():
    return {"samples": samples.list_samples()}


@app.get("/api/defaults")
def defaults():
    return {"night": night.DEFAULTS, "hdr": hdr.DEFAULTS, "isp": isp.DEFAULTS, "deblur": deblur.DEFAULTS, "demosaic": ["bilinear", "malvar", "vng", "edge_aware"],
            "patterns": list(isp.PATTERNS), "color_spaces": list(isp.CS_MATRICES)}


# --------------------------------------------------------------------------- #
# Assets
# --------------------------------------------------------------------------- #
@app.post("/api/upload")
async def upload(files: List[UploadFile] = File(...)):
    out = []
    for f in files:
        data = await f.read()
        name = f.filename or "upload"
        ext = Path(name).suffix.lower()
        try:
            if ext in VIDEO_EXTS:
                v = deblur.read_video(data, name)
                rec = ASSETS.add(v["frames"][0], name, "video", "upload", frames=v["frames"], fps=v["fps"], n_frames=len(v["frames"]), bytes=data)
            elif ext in RAW_EXTS:
                raw = load_raw_mosaic(data)
                rgb = decode_image(data, name)
                rec = ASSETS.add(limit_size(rgb, S.MAX_INGEST), name, "raw", "upload", raw=raw, meta={"raw_decoder": "rawpy/LibRaw"})
            else:
                rec = ASSETS.add(limit_size(decode_image(data, name), S.MAX_INGEST), name, "image", "upload")
            out.append(ASSETS.public(rec))
        except Exception as e:
            out.append({"name": name, "error": f"{type(e).__name__}: {e}"})
    return {"assets": out}


@app.get("/api/asset/{aid}")
def asset_get(aid: str, fmt: str = "png", bits: int = 8, max_side: int = 0):
    try:
        img = ASSETS.image(aid, max_side)
    except (KeyError, ValueError) as e:
        err(404, str(e))
    if fmt in ("jpg", "jpeg"):
        return Response(encode_jpeg(img, 95), media_type="image/jpeg")
    if fmt == "tiff":
        a = (np.clip(img, 0, 1) * 65535 + 0.5).astype(np.uint16)
        ok, buf = cv2.imencode(".tiff", cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
        return Response(buf.tobytes(), media_type="image/tiff", headers={"Content-Disposition": f'attachment; filename="{aid}.tiff"'})
    return Response(encode_png(img, bits16=bits == 16), media_type="image/png")


@app.get("/api/asset/{aid}/video")
def asset_video(aid: str):
    try:
        r = ASSETS.get(aid)
    except KeyError as e:
        err(404, str(e))
    if "bytes" not in r:
        err(404, "asset has no video bytes")
    return Response(r["bytes"], media_type="video/mp4")


@app.delete("/api/asset/{aid}")
def asset_delete(aid: str):
    ASSETS.delete(aid)
    return {"ok": True}


def _store_result(img: np.ndarray, name: str, origin: str = "result") -> str:
    return ASSETS.add(img, name, "image", origin)["id"]


# --------------------------------------------------------------------------- #
# Samples (simulated degradations with known ground truth – always labelled)
# --------------------------------------------------------------------------- #
@app.post("/api/night/sample")
def night_sample(b: Dict = Body(...)):
    name = b.get("sample", "coffee")
    clean = samples.get_sample(name, 640)
    frames = night.simulate_low_light(clean, float(b.get("ev_drop", 5)), float(b.get("iso", 3200)), float(b.get("gaussian", 0.0)), int(b.get("frames", 8)),
                                      float(b.get("shake", 1.0)), int(b.get("seed", 0)))
    meta = {k: b.get(k) for k in ("ev_drop", "iso", "gaussian", "frames", "shake", "seed")}
    note = "SIMULATED low light: Poisson shot + Gaussian read noise on the clean photo (known ground truth)"
    inp = ASSETS.add(frames[0], f"{name}_lowlight", "image", "simulated", meta=meta, note=note)
    burst = [ASSETS.add(f, f"{name}_burst{i}", "image", "simulated")["id"] for i, f in enumerate(frames)]
    ref = ASSETS.add(clean, f"{name}_reference", "image", "sample")
    return {"input": ASSETS.public(inp), "burst": burst, "reference": ASSETS.public(ref)}


@app.post("/api/hdr/sample")
def hdr_sample(b: Dict = Body(...)):
    name = b.get("sample", "astronaut")
    evs = [float(x) for x in b.get("evs", [-3, 0, 3])]
    br = samples.hdr_bracket(name, evs=evs, stops=float(b.get("stops", 11)), ghost=bool(b.get("ghost", False)), shake_px=float(b.get("shake", 0.0)), seed=int(b.get("seed", 0)))
    gid = "g" + digest(name, evs, b.get("seed", 0))[:8]
    GROUPS[gid] = {"radiance": br["radiance"], "ghost_mask": br["ghost_mask"], "evs": evs}
    note = "SIMULATED exposure bracket from a synthetic radiance map (known ground truth radiance)"
    frames = [ASSETS.public(ASSETS.add(f, f"{name}_EV{ev:+.1f}", "image", "simulated", group=gid, meta={"ev": ev}, note=note)) for f, ev in zip(br["frames"], evs)]
    return {"frames": frames, "gt_group": gid, "evs": evs}


@app.post("/api/isp/sample")
def isp_sample(b: Dict = Body(...)):
    if b.get("asset"):
        base, name = ASSETS.image(b["asset"], 1024), ASSETS.get(b["asset"])["name"]
    elif b.get("sample") == "colorchecker":
        base, name = samples.colorchecker_chart()[0], "colorchecker"
    else:
        name = b.get("sample", "astronaut")
        base = samples.get_sample(name, 640)
    sim = isp.simulate_raw(base, b.get("pattern", "RGGB"), float(b.get("iso", 800)), float(b.get("kelvin", 4500)), float(b.get("black", 64)), float(b.get("white", 1023)),
                           float(b.get("vignette", 0.35)), float(b.get("ca", 0.0015)), float(b.get("hot_pct", 0.02)), float(b.get("exposure_ev", -1.5)), int(b.get("seed", 0)))
    note = "SIMULATED Bayer RAW: inverse colour matrix, illuminant tint, vignetting, lateral CA, Poisson-Gaussian noise, hot/dead pixels (known ground truth)"
    raw = {"mosaic": sim["raw"], "black_level": sim["meta"]["black_level"], "white_level": sim["meta"]["white_level"], "pattern": sim["meta"]["pattern"], "camera_wb": None, "ccm": None}
    rec = ASSETS.add(sim["reference"], f"{name}_simraw_{sim['meta']['pattern']}", "raw", "simulated", raw=raw, sim_meta=sim["meta"], meta=sim["meta"], note=note)
    ref = ASSETS.add(sim["reference"], f"{name}_reference", "image", "sample")
    return {"raw": ASSETS.public(rec), "reference": ASSETS.public(ref), "suggested_params": bench.isp_params_for(sim["meta"])}


@app.post("/api/deblur/sample")
def deblur_sample(b: Dict = Body(...)):
    name = b.get("sample", "coffee")
    sharp = samples.get_sample(name, 640) if name != "slanted_edge" else samples.slanted_edge(384)
    d = deblur.simulate_degradation(sharp, b.get("mode", "linear"), float(b.get("length", 15)), float(b.get("angle", 25)), float(b.get("shake", 0.5)), float(b.get("noise", 0.002)),
                                    int(b.get("seed", 0)))
    note = "SIMULATED blur: PSF convolution in linear light + Gaussian noise (known kernel & ground truth)"
    bl = ASSETS.add(d["blurred"], f"{name}_blurred_{b.get('mode', 'linear')}", "image", "simulated", psf=d["psf"], note=note, meta={k: b.get(k) for k in ("mode", "length", "angle", "shake", "noise", "seed")})
    sh = ASSETS.add(sharp, f"{name}_sharp", "image", "sample")
    return {"input": ASSETS.public(bl), "sharp": ASSETS.public(sh), "true_psf": img_url(deblur.kernel_vis(d["psf"]))}


@app.post("/api/video/sample")
def video_sample(b: Dict = Body(...)):
    v = samples.shaky_video(b.get("sample", "rocket"), int(b.get("frames", 48)), (480, 320), float(b.get("shake", 10)), int(b.get("seed", 0)))
    data = deblur.write_video(v["frames"], 24.0)
    rec = ASSETS.add(v["frames"][0], "shaky_sample.mp4", "video", "simulated", frames=v["frames"], fps=24.0, n_frames=len(v["frames"]), bytes=data,
                     note="SIMULATED hand-shake: smooth pan + random jitter applied to a still photograph (true shake path known)", true_shake=v["true_shake"])
    return {"video": ASSETS.public(rec)}


# --------------------------------------------------------------------------- #
# Shared helpers for process endpoints
# --------------------------------------------------------------------------- #
def _ref_for(ref_id: Optional[str], shape) -> Optional[np.ndarray]:
    if not ref_id:
        return None
    r = ASSETS.image(ref_id)
    if r.shape[:2] != tuple(shape[:2]):
        r = cv2.resize(r, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return r


def _finish(project: str, body: Dict, params: Dict, out: np.ndarray, inp: Optional[np.ndarray], ref: Optional[np.ndarray], res: Dict, images: Dict[str, str],
            metrics_extra: Dict, algorithms: List[str], endpoint: str, name: str) -> Dict:
    an = analyze(out, ref, True, inp)
    maps = an.pop("_maps")
    images.update(pack_maps(maps))
    oid = _store_result(out, f"{name}_{project}_result")
    fr = an.get("full_reference", {})
    summary = {"profile": res["profile"]}
    flat = {"latency_ms": res["profile"]["latency_ms"], "peak_rss_mb": res["profile"]["peak_rss_mb"]}
    if fr.get("psnr_db") is not None:
        flat.update({"psnr_db": fr["psnr_db"], "ssim": fr["ssim"], "snr_db": fr["snr_db"], "delta_e_2000_mean": fr["delta_e_2000"]["mean"],
                     "lpips": fr["lpips"].get("value") if fr["lpips"].get("available") else None})
    flat["noise_sigma"] = an["no_reference"]["noise_sigma"]
    flat.update({k: v for k, v in metrics_extra.items() if isinstance(v, (int, float))})
    h = history_add(project, params, flat, res["profile"], algorithms, {"endpoint": endpoint, "body": {k: v for k, v in body.items() if k != "tag"}},
                    {"backend": (res.get("report", {}) or res.get("diagnostics", {}) or {}).get("neural", {}).get("device", "cpu")})
    return {"images": images, "output_asset": oid, "analysis": an, "metrics_extra": metrics_extra, "profile": res["profile"], "algorithms": algorithms, "history_id": h["id"], "summary": summary}


def _cached(key: str, fn):
    hit = CACHE.get(key)
    if hit is not None:
        return {**hit, "cached": True}
    r = fn()
    CACHE.put(key, {k: v for k, v in r.items()})
    return {**r, "cached": False}


# --------------------------------------------------------------------------- #
# Project 1 – Night Mode
# --------------------------------------------------------------------------- #
def _night_job(b: Dict, progress):
    ms = int(b.get("max_side", 1280))
    params = clean_params(night.DEFAULTS, b.get("params"))
    rec = ASSETS.get(b["input"])
    use_raw = rec["kind"] == "raw" and rec.get("raw") and b.get("use_raw_linear", True) and rec["origin"] == "upload"
    key = digest("night", b["input"], b.get("burst"), b.get("reference"), params, ms, use_raw)

    def run():
        if use_raw:
            rd = rec["raw"]
            lin = isp.raw_to_linear_rgb(rd)
            if rd.get("ccm") is not None:
                lin = np.clip(lin @ rd["ccm"].T, 0, None)
            img = limit_size(lin.astype(np.float32), ms) if ms else lin.astype(np.float32)
            burst, lin_in = None, True
            disp_in = linear_to_srgb(img * 2 ** night.estimate_exposure_ev(img))  # display-only boost; processing sees the true linear data
        else:
            img = ASSETS.image(b["input"], ms)
            burst = [ASSETS.image(i, ms) for i in b.get("burst", [])] or None
            lin_in, disp_in = False, img
        res = night.process(img, params, burst=burst, linear_input=lin_in, progress=progress)
        out = res["image"]
        ref = _ref_for(b.get("reference"), out.shape)
        images = {"input": img_url(disp_in), "output": img_url(out)}
        if ref is not None:
            images["reference"] = img_url(ref)
        for k, v in res["stages"].items():
            images[f"stage_{k}"] = img_url(v)
        extra = {"is_low_light": float(res["report"]["detection"]["is_low_light"]), "applied_ev": res["report"]["exposure"]["applied_ev"],
                 "snr_input_noise_sigma": M.noise_sigma(disp_in)}
        r = _finish("night", b, params, out, disp_in if not use_raw else None, ref, res, images, extra, res["report"]["algorithms"], "/api/night/process", rec["name"])
        r.update({"report": res["report"], "notes": res["notes"], "mem": S.device_memory_mb()})
        return r

    return _cached(key, run)


@app.post("/api/night/process")
def night_process(b: Dict = Body(...)):
    return {"job": JOBS.submit(lambda p: _night_job(b, p), "night", b.get("tag", "night"))}


# --------------------------------------------------------------------------- #
# Project 2 – HDR
# --------------------------------------------------------------------------- #
def _hdr_job(b: Dict, progress):
    ms = int(b.get("max_side", 1024))
    params = clean_params(hdr.DEFAULTS, b.get("params"))
    if b.get("evs"):
        params["evs"] = [float(x) for x in b["evs"]]
    ids = b["frames"]
    key = digest("hdr", ids, b.get("reference"), b.get("gt_group"), params, ms)

    def run():
        frames = [ASSETS.image(i, ms) for i in ids]
        gt = GROUPS.get(b.get("gt_group") or "")
        gt_rad = gt_ghost = None
        if gt:
            gt_rad = cv2.resize(gt["radiance"], (frames[0].shape[1], frames[0].shape[0]), interpolation=cv2.INTER_AREA) if gt["radiance"].shape[:2] != frames[0].shape[:2] else gt["radiance"]
            gm = gt["ghost_mask"]
            gt_ghost = cv2.resize(gm.astype(np.uint8), (frames[0].shape[1], frames[0].shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool) if gm.shape != frames[0].shape[:2] else gm
            if not gt_ghost.any():
                gt_ghost = None
        res = hdr.process(frames, params, progress=progress, gt_radiance=gt_rad, gt_ghost=gt_ghost)
        out = res["image"]
        ref, ref_note = _ref_for(b.get("reference"), out.shape), "user-supplied reference"
        if ref is None and gt_rad is not None and params["method"] == "debevec":
            ref, ref_note = hdr.apply_tonemap(gt_rad, params["tonemap"]), f"GT radiance tone-mapped with the same '{params['tonemap']}' operator (post sliders widen the gap)"
        fs = res["frames_sorted"]
        images = {"under": img_url(fs[0]), "normal": img_url(fs[len(fs) // 2]), "over": img_url(fs[-1]), "output": img_url(out)}
        images.update({f"map_{k}": img_url(v) for k, v in res["maps"].items()})
        if ref is not None:
            images["reference"] = img_url(ref)
        extra = {k: v for k, v in res["metrics"].items() if isinstance(v, (int, float))}
        extra.update({"highlight_clip_pct": res["metrics"]["clipping"]["highlight_pct"], "shadow_clip_pct": res["metrics"]["clipping"]["shadow_pct"]})
        r = _finish("hdr", b, params, out, None, ref, res, images, extra, res["diagnostics"]["algorithms"], "/api/hdr/process", "hdr")
        r.update({"metrics": jsonable(res["metrics"]), "diagnostics": res["diagnostics"], "reference_note": ref_note if ref is not None else None, "evs": res["evs"]})
        return r

    return _cached(key, run)


@app.post("/api/hdr/process")
def hdr_process(b: Dict = Body(...)):
    if len(b.get("frames", [])) < 2:
        err(400, "HDR needs at least 2 frames")
    return {"job": JOBS.submit(lambda p: _hdr_job(b, p), "hdr", b.get("tag", "hdr"))}


@app.post("/api/hdr/estimate_evs")
def hdr_estimate(b: Dict = Body(...)):
    frames = [ASSETS.image(i, 640) for i in b["frames"]]
    return {"evs": hdr.estimate_evs(frames)}


# --------------------------------------------------------------------------- #
# Project 3 – ISP
# --------------------------------------------------------------------------- #
def _isp_job(b: Dict, progress):
    params = clean_params(isp.DEFAULTS, b.get("params"))
    if b.get("params", {}).get("ccm") is not None:
        params["ccm"] = [float(x) for x in np.asarray(b["params"]["ccm"]).ravel()]
    if b.get("params", {}).get("ca_manual") is not None:
        params["ca_manual"] = [float(x) for x in b["params"]["ca_manual"]]
    rec = ASSETS.get(b["raw"])
    if rec["kind"] != "raw":
        err(400, "ISP needs a RAW asset (upload a RAW/DNG file or simulate a sensor from an image).")
    key = digest("isp", b["raw"], b.get("reference"), params)

    def run():
        raw = rec["raw"]
        meta = rec.get("sim_meta") or {"camera_wb": raw.get("camera_wb"), "ccm": raw.get("ccm")}
        if rec["origin"] == "upload":
            params["pattern"] = b.get("params", {}).get("pattern") or raw["pattern"]
        res = isp.process(raw["mosaic"], params, meta=meta, progress=progress)
        out = res["image"]
        ref = _ref_for(b.get("reference"), out.shape)
        if ref is None and rec["origin"] == "simulated":  # simulated sensors carry their ground-truth image
            ref = rec["img"] if rec["img"].shape[:2] == out.shape[:2] else cv2.resize(rec["img"], (out.shape[1], out.shape[0]), interpolation=cv2.INTER_AREA)
        images = {"output": img_url(out)}
        if ref is not None:
            images["reference"] = img_url(ref)
        for k, v in res["stages"].items():
            images[f"stage_{k}"] = img_url(limit_size(v, 720))
        diag = res["diagnostics"]
        extra = {k: diag[k] for k in ("wb_angular_error_deg", "defective_pixels_corrected") if k in diag}
        r = _finish("isp", b, params, out, None, ref, res, images, extra, diag["algorithms"], "/api/isp/process", rec["name"])
        r.update({"diagnostics": diag, "chromaticity": isp.xy_chromaticity(out), "params_used": params})
        return r

    return _cached(key, run)


@app.post("/api/isp/process")
def isp_process(b: Dict = Body(...)):
    return {"job": JOBS.submit(lambda p: _isp_job(b, p), "isp", b.get("tag", "isp"))}


@app.post("/api/isp/colorchecker")
def isp_colorchecker(b: Dict = Body(...)):
    """ΔE2000 evaluation of the 24 ColorChecker patches. source='sim' renders the exact chart through the simulated sensor + ISP."""
    def run(progress):
        params = clean_params(isp.DEFAULTS, b.get("params"))
        if b.get("source") == "sim":
            chart, centers = samples.colorchecker_chart()
            sim = isp.simulate_raw(chart, b.get("pattern", "RGGB"), float(b.get("iso", 200)), float(b.get("kelvin", 3500)), vignette=0.0, ca=0.0, hot_pct=0.0, exposure_ev=-1.0, seed=int(b.get("seed", 0)))
            p = bench.isp_params_for(sim["meta"], {**b.get("params", {}), "ca_correct": False, "lens_shading": 0.0})
            res = isp.process(sim["raw"], clean_params(isp.DEFAULTS, p), meta=sim["meta"], progress=progress)
            ev = isp.colorchecker_evaluate(res["image"], centers)
            # ablation of colour-calibration steps on the same chart
            variants = {}
            for label, extra in (("no white balance", {"wb_mode": "manual", "wb_gains": [1, 1, 1]}), ("no colour-correction matrix", {"ccm": np.eye(3).ravel().tolist()})):
                v = isp.process(sim["raw"], clean_params(isp.DEFAULTS, {**p, **extra}), meta=sim["meta"])
                variants[label] = isp.colorchecker_evaluate(v["image"], centers)["mean"]
            out = {"evaluation": ev, "variants_mean_de": variants, "images": {"chart_input": img_url(chart), "chart_output": img_url(res["image"])}, "wb_angular_error_deg": res["diagnostics"].get("wb_angular_error_deg"),
                   "note": "SIMULATED chart through simulated sensor; ΔE2000 vs published X-Rite sRGB values"}
        else:
            img = ASSETS.image(b["asset"])
            ev = isp.colorchecker_evaluate(img, None)
            out = {"evaluation": ev, "images": {"chart_input": img_url(img)}, "note": "Evaluated directly on the supplied image (chart located by OpenCV-mcc when available, else assumed to be a tight crop)"}
        history_add("isp-colorchecker", b.get("params", {}), {"delta_e_2000_mean": ev["mean"], "delta_e_2000_max": ev["max"]}, {"latency_ms": 0}, ["ColorChecker ΔE2000"], {"endpoint": "/api/isp/colorchecker", "body": b})
        return out

    return {"job": JOBS.submit(run, "colorchecker")}


# --------------------------------------------------------------------------- #
# Project 4 – Deblur / stabilise
# --------------------------------------------------------------------------- #
def _deblur_job(b: Dict, progress):
    ms = int(b.get("max_side", 1024))
    params = clean_params(deblur.DEFAULTS, b.get("params"))
    rec = ASSETS.get(b["input"])
    key = digest("deblur", b["input"], b.get("sharp"), params, ms)

    def run():
        img = ASSETS.image(b["input"], ms)
        sharp = _ref_for(b.get("sharp"), img.shape)
        res = deblur.process(img, params, sharp=sharp, true_psf=rec.get("psf"), progress=progress)
        out = res["image"]
        images = {"input": img_url(img), "output": img_url(out)}
        if sharp is not None:
            images["sharp"] = img_url(sharp)
        images.update({f"map_{k}": img_url(v) for k, v in res["maps"].items()})
        m = res["metrics"]
        extra = {"edge_sharpness": m["edge_sharpness_restored"], "edge_sharpness_input": m["edge_sharpness_blurred"], "hf_energy": m["residual_blur"]["hf_energy"]}
        if isinstance(m["residual_blur"]["ratio_to_sharp"], (int, float)):
            extra["residual_blur_ratio"] = m["residual_blur"]["ratio_to_sharp"]
        if "kernel_similarity_ncc" in m:
            extra["kernel_ncc"] = m["kernel_similarity_ncc"]
        if m["mtf50"].get("available"):
            extra["mtf50"] = m["mtf50"]["mtf50_cycles_per_pixel"]
        extra["mpix_per_s"] = res["profile"]["megapixels_per_s"]
        r = _finish("deblur", b, params, out, img, sharp, res, images, extra, res["diagnostics"]["algorithms"], "/api/deblur/process", rec["name"])
        r.update({"metrics": jsonable(m), "diagnostics": res["diagnostics"]})
        return r

    return _cached(key, run)


@app.post("/api/deblur/process")
def deblur_process(b: Dict = Body(...)):
    return {"job": JOBS.submit(lambda p: _deblur_job(b, p), "deblur", b.get("tag", "deblur"))}


@app.post("/api/deblur/stabilize")
def deblur_stabilize(b: Dict = Body(...)):
    def run(progress):
        rec = ASSETS.get(b["video"])
        if rec["kind"] != "video":
            err(400, "asset is not a video")
        frames, fps = rec["frames"], rec["fps"]
        strength = float(b.get("strength", 0.9))
        smoothing = int(b.get("smoothing", 15))
        st = deblur.stabilize(frames, strength, smoothing, True, progress=lambda x: progress(x * 0.8))
        before = deblur.write_video(frames, fps)
        after = deblur.write_video(st["frames"], fps)
        sbs = deblur.write_video(st["frames"], fps, side_by_side=frames)
        progress(0.95)
        ids = {n: ASSETS.add(f[0], f"{rec['name']}_{n}", "video", "result", bytes=d, n_frames=len(f), fps=fps)["id"] for n, d, f in
               (("original", before, frames), ("stabilized", after, st["frames"]), ("side_by_side", sbs, st["frames"]))}
        m = st["metrics"]
        out = {"videos": ids, "metrics": jsonable(m), "path": {"raw": st["path_raw"][:, :2].round(2).tolist(), "smooth": st["path_smooth"][:, :2].round(2).tolist()}, "zoom": st["zoom"],
               "first_frames": {"original": img_url(frames[0]), "stabilized": img_url(st["frames"][0])}}
        if rec.get("true_shake") is not None:
            ts = rec["true_shake"]
            out["true_shake_path"] = ts.round(2).tolist()
        flat = {"jitter_before_px": m["temporal_stability_before"].get("jitter_px"), "jitter_after_px": m["temporal_stability_after"].get("jitter_px"),
                "jitter_reduction_pct": m["jitter_reduction_pct"], "video_fps": m["processing_fps"], "latency_ms": m["seconds"] * 1000}
        history_add("stabilize", {"strength": strength, "smoothing": smoothing}, flat, {"latency_ms": m["seconds"] * 1000}, ["LK feature tracks + RANSAC similarity, Gaussian path smoothing"],
                    {"endpoint": "/api/deblur/stabilize", "body": b})
        return out

    return {"job": JOBS.submit(run, "stabilize")}


@app.post("/api/deblur/flow")
def deblur_flow(b: Dict = Body(...)):
    """Optical-flow visualisation between two assets or two frames of a video (dis | farneback | raft)."""
    from nil.align import dense_flow, flow_to_rgb

    def run(progress):
        if b.get("video"):
            fr = ASSETS.get(b["video"])["frames"]
            i = int(b.get("frame", 0))
            a, c = fr[i], fr[min(i + 1, len(fr) - 1)]
        else:
            a, c = ASSETS.image(b["a"], 800), ASSETS.image(b["b"], 800)
        t = time.perf_counter()
        f = dense_flow(a, c, b.get("method", "dis"))
        dt = time.perf_counter() - t
        return {"flow": img_url(flow_to_rgb(f)), "mean_px": float(np.hypot(f[..., 0], f[..., 1]).mean()), "latency_ms": dt * 1000, "method": b.get("method", "dis")}

    return {"job": JOBS.submit(run, "flow")}


# --------------------------------------------------------------------------- #
# Evaluation dashboard
# --------------------------------------------------------------------------- #
@app.post("/api/evaluate")
def evaluate(b: Dict = Body(...)):
    def run(progress):
        out = ASSETS.image(b["image"], 1600)
        ref = _ref_for(b.get("reference"), out.shape)
        an = analyze(out, ref, True)
        maps = an.pop("_maps")
        an["images"] = pack_maps({"spectrum": cv2.applyColorMap(to_u8(M.spectrum(out)), cv2.COLORMAP_VIRIDIS)[..., ::-1].astype(np.float32) / 255, **maps})
        history_add("evaluate", {"image": ASSETS.get(b["image"])["name"], "reference": bool(ref is not None)},
                    {**({"psnr_db": an["full_reference"]["psnr_db"], "ssim": an["full_reference"]["ssim"]} if ref is not None else {}), "noise_sigma": an["no_reference"]["noise_sigma"]},
                    {"latency_ms": 0}, ["standalone image evaluation"], {"endpoint": "/api/evaluate", "body": b})
        return an

    return {"job": JOBS.submit(run, "evaluate")}


@app.post("/api/benchmark")
def benchmark(b: Dict = Body(...)):
    kind, suite = b.get("kind", "benchmark"), b.get("suite", "night")
    if suite not in bench.SUITES:
        err(400, "unknown suite")
    smp = b.get("samples") or (["astronaut", "coffee"] if suite != "hdr" else ["astronaut"])
    ck = b.get("case_kwargs") or {}

    def run(progress):
        if kind == "benchmark":
            r = bench.benchmark(suite, smp, seeds=tuple(b.get("seeds", [0])), lp=bool(b.get("lpips", True)), case_kwargs=ck, progress=progress)
        elif kind == "sensitivity":
            r = bench.sensitivity(suite, smp[0], b["param"], b["values"], b.get("base"), int(b.get("seed", 0)), False, ck, progress)
        elif kind == "ablation":
            r = bench.ablation(suite, smp[0], int(b.get("seed", 0)), False, progress, ck)
        elif kind == "dataset":
            r = bench.dataset_eval(b["dataset"], suite, b.get("config"), int(b.get("limit", 8)), progress=progress)
        else:
            raise ValueError("unknown benchmark kind")
        r["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        BENCH_LATEST[f"{kind}:{suite}" + (f":{b['param']}" if kind == "sensitivity" else "") + (f":{b['dataset']}" if kind == "dataset" else "")] = jsonable(r)
        BENCH_FILE.write_text(json.dumps(jsonable(BENCH_LATEST)))
        return r

    return {"job": JOBS.submit(run, f"{kind}:{suite}")}


@app.get("/api/bench/latest")
def bench_latest():
    return BENCH_LATEST


# --------------------------------------------------------------------------- #
# Jobs / history / batch
# --------------------------------------------------------------------------- #
@app.get("/api/jobs/{jid}")
def job_get(jid: str):
    try:
        return JOBS.get(jid)
    except KeyError:
        err(404, "job not found")


@app.get("/api/history")
def history():
    return {"history": S.history_read()}


@app.delete("/api/history")
def history_delete():
    S.history_clear()
    return {"ok": True}


@app.get("/api/history/export")
def history_export(fmt: str = "json"):
    if fmt == "csv":
        return Response(S.history_csv(), media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="neural_imaging_lab_experiments.csv"'})
    payload = {"exported": time.strftime("%Y-%m-%d %H:%M:%S"), "hardware": S.system_snapshot(True).get("hardware"), "experiments": S.history_read(), "benchmarks": BENCH_LATEST}
    return Response(json.dumps(payload, indent=1), media_type="application/json", headers={"Content-Disposition": 'attachment; filename="neural_imaging_lab_experiments.json"'})


BATCH_FILES: Dict[str, bytes] = {}


@app.post("/api/batch")
def batch(b: Dict = Body(...)):
    project, ids = b.get("project", "night"), b.get("inputs", [])
    if project not in ("night", "deblur", "isp"):
        err(400, "batch supports night, deblur and isp")

    def run(progress):
        zbuf = io.BytesIO()
        rows = []
        with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
            for i, aid in enumerate(ids):
                rec = ASSETS.get(aid)
                try:
                    bb = {**b, "tag": ""}
                    if project == "night":
                        bb["input"] = aid
                        r = _night_job(bb, lambda p: None)
                    elif project == "deblur":
                        bb["input"] = aid
                        r = _deblur_job(bb, lambda p: None)
                    else:
                        bb["raw"] = aid
                        r = _isp_job(bb, lambda p: None)
                    img = ASSETS.image(r["output_asset"])
                    z.writestr(f"{Path(rec['name']).stem}_{project}.png", encode_png(img))
                    fr = r["analysis"].get("full_reference", {})
                    rows.append({"name": rec["name"], "latency_ms": r["profile"]["latency_ms"], "psnr_db": fr.get("psnr_db"), "ssim": fr.get("ssim"), "output_asset": r["output_asset"],
                                 "noise_sigma": r["analysis"]["no_reference"]["noise_sigma"]})
                except Exception as e:
                    rows.append({"name": rec["name"], "error": f"{type(e).__name__}: {e}"})
                progress((i + 1) / max(len(ids), 1))
            z.writestr("batch_report.json", json.dumps(jsonable(rows), indent=1))
        key = digest(str(time.time()), ids)[:10]
        BATCH_FILES[key] = zbuf.getvalue()
        return {"rows": rows, "zip": f"/api/batch/{key}.zip"}

    return {"job": JOBS.submit(run, f"batch:{project}")}


@app.get("/api/batch/{key}.zip")
def batch_zip(key: str):
    if key not in BATCH_FILES:
        err(404, "batch not found")
    return Response(BATCH_FILES[key], media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="batch_{key}.zip"'})


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("NIL_HOST", "127.0.0.1")
    port = int(os.environ.get("NIL_PORT", "8765"))
    print(f"\n  Neural Imaging Lab → http://{host}:{port}\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")
