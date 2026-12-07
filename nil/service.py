"""Service layer shared by the API and the tests: assets, jobs, serialisation, analysis blocks, history, GPU stats."""
from __future__ import annotations

import base64
import csv
import io
import json
import math
import re
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

from . import metrics as M
from .common import CACHE, RESULTS_DIR, device_memory_mb, encode_jpeg, encode_png, hardware_info, limit_size, to_u8

HISTORY_FILE = RESULTS_DIR / "history.jsonl"
MAX_INGEST = 4096


# --------------------------------------------------------------------------- #
# JSON helpers
# --------------------------------------------------------------------------- #
def jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def img_url(arr: np.ndarray, fmt: str = "png", max_side: int = 0) -> str:
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, -1)
    if max_side:
        arr = limit_size(arr, max_side)
    data = encode_png(arr) if fmt == "png" else encode_jpeg(arr, 90)
    return f"data:image/{'png' if fmt == 'png' else 'jpeg'};base64," + base64.b64encode(data).decode()


def clean_params(defaults: Dict, given: Optional[Dict]) -> Dict:
    """Keep only known keys and coerce to the default's type (blocks arbitrary keys from the network)."""
    out = dict(defaults)
    for k, v in (given or {}).items():
        if k not in defaults or v is None:
            continue
        d = defaults[k]
        try:
            if isinstance(d, bool):
                out[k] = bool(v)
            elif isinstance(d, int) and not isinstance(d, bool):
                out[k] = int(round(float(v)))
            elif isinstance(d, float):
                out[k] = float(v)
            elif isinstance(d, str):
                out[k] = str(v)
            elif isinstance(d, list):
                out[k] = [float(x) for x in v]
            else:
                out[k] = v
        except (TypeError, ValueError):
            continue
    return out


# --------------------------------------------------------------------------- #
# Assets
# --------------------------------------------------------------------------- #
class Assets:
    def __init__(self):
        self.d: Dict[str, Dict] = {}
        self.lock = threading.Lock()

    def add(self, img: Optional[np.ndarray], name: str, kind: str = "image", origin: str = "upload", **extra) -> Dict:
        aid = uuid.uuid4().hex[:12]
        rec = {"id": aid, "name": name, "kind": kind, "origin": origin, "img": img, "created": time.time(), **extra}
        with self.lock:
            self.d[aid] = rec
            # cap memory: keep newest 60 assets
            if len(self.d) > 60:
                for k in sorted(self.d, key=lambda k: self.d[k]["created"])[: len(self.d) - 60]:
                    self.d.pop(k, None)
        return rec

    def get(self, aid: str) -> Dict:
        with self.lock:
            if aid not in self.d:
                raise KeyError(f"asset '{aid}' not found (server restarted or evicted)")
            return self.d[aid]

    def image(self, aid: str, max_side: int = 0) -> np.ndarray:
        r = self.get(aid)
        img = r.get("img")
        if img is None:
            raise ValueError(f"asset '{r['name']}' has no image")
        return limit_size(img, max_side) if max_side else img

    def delete(self, aid: str):
        with self.lock:
            self.d.pop(aid, None)

    @staticmethod
    def public(rec: Dict) -> Dict:
        out = {k: rec[k] for k in ("id", "name", "kind", "origin") if k in rec}
        img = rec.get("img")
        if img is not None:
            out["width"], out["height"] = int(img.shape[1]), int(img.shape[0])
            out["thumb"] = img_url(limit_size(img, 160), "jpeg")
        for k in ("meta", "note", "group"):
            if k in rec:
                out[k] = jsonable(rec[k])
        if rec["kind"] == "raw":
            out["raw"] = {k: rec["raw"][k] for k in ("pattern", "black_level", "white_level")}
        if rec["kind"] == "video":
            out["frames"] = rec.get("n_frames")
            out["fps"] = rec.get("fps")
        return out


ASSETS = Assets()


# --------------------------------------------------------------------------- #
# Jobs (single worker => one heavy computation / one resident neural model at a time)
# --------------------------------------------------------------------------- #
class Jobs:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.jobs: Dict[str, Dict] = {}
        self.lock = threading.Lock()

    def submit(self, fn: Callable, label: str = "", tag: str = "") -> str:
        """``tag``: a newer job with the same tag cancels older still-queued ones (slider drags do not pile up)."""
        jid = uuid.uuid4().hex[:10]
        job = {"id": jid, "label": label, "tag": tag, "status": "queued", "progress": 0.0, "result": None, "error": None, "t0": time.time(), "t1": None}
        with self.lock:
            if tag:
                for o in self.jobs.values():
                    if o.get("tag") == tag and o["status"] == "queued":
                        o["status"] = "cancelled"
            self.jobs[jid] = job
            if len(self.jobs) > 80:
                for k in sorted(self.jobs, key=lambda k: self.jobs[k]["t0"])[:20]:
                    self.jobs.pop(k, None)

        def run():
            if job["status"] == "cancelled":
                return
            job["status"] = "running"
            try:
                job["result"] = jsonable(fn(lambda p: job.__setitem__("progress", float(min(max(p, 0), 1)))))
                job["status"] = "done"
            except Exception as e:  # report backend errors verbatim to the UI
                import traceback

                job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"
                job["trace"] = traceback.format_exc()[-1500:]
            finally:
                job["progress"], job["t1"] = 1.0 if job["status"] == "done" else job["progress"], time.time()

        self.pool.submit(run)
        return jid

    def get(self, jid: str) -> Dict:
        with self.lock:
            j = self.jobs.get(jid)
        if not j:
            raise KeyError("job not found")
        return {k: v for k, v in j.items() if k != "result" or j["status"] == "done"}


JOBS = Jobs()


# --------------------------------------------------------------------------- #
# Analysis block (reference / no-reference metrics, histograms, heat-maps, spectra)
# --------------------------------------------------------------------------- #
def analyze(out: np.ndarray, ref: Optional[np.ndarray], with_lpips: bool = True, input_img: Optional[np.ndarray] = None) -> Dict:
    res: Dict[str, Any] = {"hist": M.histograms(out), "noise_dist": M.noise_distribution(out, ref), "spectrum": M.radial_spectrum(out),
                           "no_reference": M.no_reference(out)}
    maps = {}
    if ref is not None:
        res["full_reference"] = M.full_reference(out, ref, with_lpips)
        if input_img is not None:
            res["full_reference_input"] = M.full_reference(input_img, ref, with_lpips)
        hm = M.error_heatmap(out, ref)
        maps["quality_heatmap"] = _inferno(hm)
        res["heatmap_mean"] = float(hm.mean())
        res["spectrum_ref"] = M.radial_spectrum(ref)
        res["error_analysis"] = error_analysis(out, ref)
    else:
        res["full_reference"] = {"available": False, "reason": "no reference image supplied – full-reference metrics (PSNR, SSIM, LPIPS, ΔE) need a clean reference"}
    res["_maps"] = maps
    return res


def error_analysis(out: np.ndarray, ref: np.ndarray, bins: int = 8) -> Dict:
    """Mean absolute error by reference-luminance bin and by spatial-frequency band (|FFT| difference)."""
    from .common import luminance

    out, ref = M._match(out, ref)
    yr, e = luminance(ref), np.abs(luminance(out) - luminance(ref))
    edges = np.linspace(0, 1, bins + 1)
    by_luma = [float(e[(yr >= edges[i]) & (yr <= edges[i + 1])].mean()) if ((yr >= edges[i]) & (yr <= edges[i + 1])).any() else None for i in range(bins)]
    fo, fr = M.spectrum(out), M.spectrum(ref)
    yy, xx = np.indices(fo.shape)
    r = np.hypot(yy - fo.shape[0] / 2, xx - fo.shape[1] / 2) / (fo.shape[0] / 2)
    bands = np.linspace(0, 1, 7)
    by_freq = [float(np.abs(fo - fr)[(r >= bands[i]) & (r < bands[i + 1])].mean()) for i in range(6)]
    return {"luma_bins": ((edges[:-1] + edges[1:]) / 2).tolist(), "mae_by_luma": by_luma, "freq_bands": ((bands[:-1] + bands[1:]) / 2).tolist(), "spectral_error_by_band": by_freq,
            "worst_luma_bin": int(np.nanargmax([v if v is not None else -1 for v in by_luma]))}


def _inferno(x: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.applyColorMap(to_u8(np.clip(x * 2.0, 0, 1)), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def pack_maps(maps: Dict[str, np.ndarray], max_side: int = 900) -> Dict[str, str]:
    return {k: img_url(v, "png", max_side) for k, v in maps.items() if v is not None}


# --------------------------------------------------------------------------- #
# History
# --------------------------------------------------------------------------- #
_hist_lock = threading.Lock()


def history_add(project: str, params: Dict, metrics: Dict, profile: Dict, algorithms: List[str], repro: Dict, extra: Optional[Dict] = None) -> Dict:
    rec = {"id": uuid.uuid4().hex[:8], "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "project": project, "params": jsonable(params), "metrics": jsonable(metrics),
           "profile": jsonable(profile), "algorithms": algorithms, "repro": jsonable(repro), **(jsonable(extra) if extra else {})}
    with _hist_lock:
        with open(HISTORY_FILE, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec


def history_read() -> List[Dict]:
    if not HISTORY_FILE.exists():
        return []
    with _hist_lock:
        lines = HISTORY_FILE.read_text().splitlines()
    out = []
    for l in lines:
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    return out


def history_clear():
    with _hist_lock:
        HISTORY_FILE.write_text("")


def flatten(d: Dict, prefix: str = "") -> Dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (list, tuple)) and len(v) > 8:
            continue
        else:
            out[key] = v if not isinstance(v, (list, tuple)) else json.dumps(v)
    return out


def history_csv() -> str:
    rows = []
    for r in history_read():
        flat = {"id": r["id"], "ts": r["ts"], "project": r["project"], "algorithms": " | ".join(r.get("algorithms", []))}
        flat.update(flatten(r["params"], "param."))
        flat.update(flatten(r["metrics"], "metric."))
        flat.update(flatten(r["profile"], "profile."))
        rows.append(flat)
    cols = sorted({k for r in rows for k in r}, key=lambda k: (not k in ("id", "ts", "project", "algorithms"), k))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# System / GPU
# --------------------------------------------------------------------------- #
_HW = None


def gpu_utilisation() -> Dict:
    """Apple GPU 'Device Utilization %' from the IORegistry (no sudo required). Unavailable elsewhere."""
    try:
        txt = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "AGXAccelerator"], capture_output=True, text=True, timeout=2).stdout
        m = re.search(r'"Device Utilization %"\s*=\s*(\d+)', txt)
        r = re.search(r'"Renderer Utilization %"\s*=\s*(\d+)', txt)
        t = re.search(r'"Tiler Utilization %"\s*=\s*(\d+)', txt)
        mem = re.search(r'"In use system memory"\s*=\s*(\d+)', txt)
        if m:
            return {"available": True, "device_pct": int(m.group(1)), "renderer_pct": int(r.group(1)) if r else None,
                    "tiler_pct": int(t.group(1)) if t else None, "gpu_mem_in_use_mb": round(int(mem.group(1)) / 2**20, 1) if mem else None}
    except Exception as e:
        return {"available": False, "reason": str(e)[:100]}
    return {"available": False, "reason": "IORegistry exposes no AGXAccelerator statistics on this platform"}


def system_snapshot(full: bool = False) -> Dict:
    import psutil

    global _HW
    if _HW is None:
        _HW = hardware_info()
    snap = {"cpu_pct": psutil.cpu_percent(interval=None), "per_cpu": psutil.cpu_percent(interval=None, percpu=True), "memory": device_memory_mb(),
            "gpu": gpu_utilisation(), "cache": CACHE.stats()}
    if full:
        snap["hardware"] = _HW
    return snap
