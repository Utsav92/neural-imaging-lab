"""Shared utilities: device detection, image I/O, colour transforms, tiling, caching, profiling.

Conventions
-----------
* Images are ``float32`` arrays, shape (H, W, 3), RGB, range [0, 1].
* Unless a function says "linear", pixel values are sRGB-encoded.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

try:  # HEIC / HEIF
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_OK = True
except Exception:  # pragma: no cover
    HEIF_OK = False

try:
    import rawpy

    RAWPY_OK = True
except Exception:  # pragma: no cover
    rawpy = None
    RAWPY_OK = False

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache"
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
for _d in (CACHE_DIR, MODELS_DIR, DATA_DIR, RESULTS_DIR):
    _d.mkdir(exist_ok=True)

RAW_EXTS = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2", ".pef", ".srw", ".raw"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


# --------------------------------------------------------------------------- #
# Hardware / backend detection
# --------------------------------------------------------------------------- #
def hardware_info() -> Dict:
    import psutil

    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "apple_silicon": platform.system() == "Darwin" and platform.machine() == "arm64",
        "ram_total_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "backends": {},
    }
    try:
        import subprocess

        if platform.system() == "Darwin":
            info["chip"] = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=3
            ).stdout.strip()
    except Exception:
        pass
    try:
        import torch

        info["torch"] = torch.__version__
        info["backends"]["torch_mps"] = bool(torch.backends.mps.is_available())
        info["backends"]["torch_cuda"] = bool(torch.cuda.is_available())
    except Exception as e:
        info["torch"] = None
        info["backends"]["torch_error"] = str(e)
    try:
        import mlx.core as mx

        info["backends"]["mlx"] = True
        info["mlx_device"] = str(mx.default_device())
    except Exception:
        info["backends"]["mlx"] = False
    try:
        import coremltools  # noqa: F401

        info["backends"]["coreml"] = True
    except Exception:
        info["backends"]["coreml"] = False
    info["backends"]["opencl"] = bool(cv2.ocl.haveOpenCL())
    info["ffmpeg"] = _which("ffmpeg")
    info["heif"] = HEIF_OK
    info["rawpy"] = RAWPY_OK
    return info


def _which(name: str) -> Optional[str]:
    from shutil import which

    return which(name)


_DEVICE_LOCK = threading.Lock()


def torch_device(prefer: str = "auto"):
    """Pick the torch device: MPS on Apple Silicon, CUDA if present, else CPU."""
    import torch

    if prefer == "cpu":
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def device_memory_mb() -> Dict:
    """Process RSS plus MPS allocator figures where available (unified memory)."""
    import psutil

    out = {"rss_mb": round(psutil.Process().memory_info().rss / 2**20, 1)}
    vm = psutil.virtual_memory()
    out["system_used_pct"] = vm.percent
    out["system_available_gb"] = round(vm.available / 2**30, 2)
    try:
        import torch

        if torch.backends.mps.is_available():
            out["mps_allocated_mb"] = round(torch.mps.current_allocated_memory() / 2**20, 1)
            out["mps_driver_mb"] = round(torch.mps.driver_allocated_memory() / 2**20, 1)
    except Exception:
        pass
    return out


class Profiler:
    """Wall-clock + peak-RSS profiler for a processing call."""

    def __init__(self):
        self.stages: Dict[str, float] = {}
        self._t0 = time.perf_counter()
        import psutil

        self._proc = psutil.Process()
        self.rss0 = self._proc.memory_info().rss
        self.peak = self.rss0
        self._stop = False
        self._th = threading.Thread(target=self._poll, daemon=True)
        self._th.start()

    def _poll(self):
        while not self._stop:
            try:
                self.peak = max(self.peak, self._proc.memory_info().rss)
            except Exception:
                pass
            time.sleep(0.02)

    @contextmanager
    def stage(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] = self.stages.get(name, 0.0) + (time.perf_counter() - t) * 1000

    def finish(self) -> Dict:
        self._stop = True
        self.peak = max(self.peak, self._proc.memory_info().rss)
        return {
            "latency_ms": round((time.perf_counter() - self._t0) * 1000, 2),
            "stages_ms": {k: round(v, 2) for k, v in self.stages.items()},
            "peak_rss_mb": round(self.peak / 2**20, 1),
            "rss_delta_mb": round((self.peak - self.rss0) / 2**20, 1),
        }


# --------------------------------------------------------------------------- #
# Colour transforms
# --------------------------------------------------------------------------- #
def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


_M_RGB2XYZ = np.array(
    [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]],
    dtype=np.float64,
)
_M_XYZ2RGB = np.linalg.inv(_M_RGB2XYZ)
D65 = np.array([0.95047, 1.0, 1.08883])


def rgb_to_xyz(rgb_linear: np.ndarray) -> np.ndarray:
    return rgb_linear.astype(np.float64) @ _M_RGB2XYZ.T


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    xyz = rgb_to_xyz(srgb_to_linear(rgb)) / D65
    eps, kappa = 216 / 24389, 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], -1)


def luminance(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


# --------------------------------------------------------------------------- #
# Image I/O
# --------------------------------------------------------------------------- #
def to_float(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) / 65535.0
    return np.clip(arr.astype(np.float32), 0, 1)


def to_u8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def decode_image(data: bytes, filename: str = "", max_side: Optional[int] = None) -> np.ndarray:
    """Decode bytes to float RGB. Handles JPEG/PNG/TIFF(8/16-bit)/HEIC and camera RAW (demosaiced)."""
    ext = Path(filename).suffix.lower()
    if ext in RAW_EXTS:
        img = decode_raw_to_rgb(data)
    else:
        img = None
        if ext in {".tif", ".tiff", ".png"}:
            buf = np.frombuffer(data, np.uint8)
            raw = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)  # preserves 16-bit
            if raw is not None:
                if raw.ndim == 2:
                    raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB)
                elif raw.shape[2] == 4:
                    raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB)
                else:
                    raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
                img = to_float(raw)
        if img is None:
            pil = Image.open(io.BytesIO(data))
            try:
                from PIL import ImageOps

                pil = ImageOps.exif_transpose(pil)
            except Exception:
                pass
            if pil.mode in ("I;16", "I;16B", "I;16L"):
                a = np.array(pil).astype(np.float32) / 65535.0
                img = np.stack([a] * 3, -1)
            else:
                img = to_float(np.array(pil.convert("RGB")))
    if max_side:
        img = limit_size(img, max_side)
    return np.ascontiguousarray(img)


def limit_size(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return img
    f = max_side / s
    return cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)


def decode_raw_to_rgb(data: bytes) -> np.ndarray:
    if not RAWPY_OK:
        raise RuntimeError("rawpy is not installed; RAW files are unsupported")
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
        f.write(data)
        p = f.name
    try:
        with rawpy.imread(p) as r:
            rgb = r.postprocess(use_camera_wb=True, output_bps=16, no_auto_bright=False)
        return to_float(rgb)
    finally:
        os.unlink(p)


def load_raw_mosaic(data: bytes) -> Dict:
    """Return the *un-demosaiced* Bayer mosaic and sensor metadata from a RAW file."""
    if not RAWPY_OK:
        raise RuntimeError("rawpy is not installed")
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
        f.write(data)
        p = f.name
    try:
        with rawpy.imread(p) as r:
            mosaic = r.raw_image_visible.astype(np.float32).copy()
            bl = np.array(r.black_level_per_channel, dtype=np.float32)
            white = float(r.white_level)
            pat = r.raw_pattern
            colors = r.color_desc.decode() if isinstance(r.color_desc, bytes) else str(r.color_desc)
            names = [colors[i] for i in pat.flatten()]
            pattern = "".join(names)[:4] if len(names) >= 4 else "RGGB"
            cam_wb = np.array(r.camera_whitebalance[:3], dtype=np.float32)
            ccm = None
            try:  # camera RGB -> linear sRGB from LibRaw's XYZ->camera matrix (rows normalised so neutrals stay neutral)
                m_xyz2cam = np.array(r.rgb_xyz_matrix[:3, :3], dtype=np.float64)
                if np.abs(m_xyz2cam).sum() > 0:
                    c = _M_XYZ2RGB @ np.linalg.inv(m_xyz2cam)
                    ccm = (c / c.sum(1, keepdims=True)).astype(np.float32)
            except Exception:
                ccm = None
        return {
            "mosaic": mosaic,
            "black_level": float(bl.mean()),
            "white_level": white,
            "pattern": pattern if pattern in {"RGGB", "BGGR", "GRBG", "GBRG"} else "RGGB",
            "camera_wb": cam_wb / max(cam_wb[1], 1e-6),
            "ccm": ccm,
        }
    finally:
        os.unlink(p)


def encode_png(img: np.ndarray, bits16: bool = False) -> bytes:
    if bits16:
        a = (np.clip(img, 0, 1) * 65535 + 0.5).astype(np.uint16)
        ok, buf = cv2.imencode(".png", cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
    else:
        a = to_u8(img if img.ndim == 3 else np.stack([img] * 3, -1))
        ok, buf = cv2.imencode(".png", cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
    return buf.tobytes()


def encode_jpeg(img: np.ndarray, quality: int = 92) -> bytes:
    a = to_u8(img if img.ndim == 3 else np.stack([img] * 3, -1))
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def ensure3(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return np.stack([img] * 3, -1)
    return img


def normalize_vis(x: np.ndarray, lo: Optional[float] = None, hi: Optional[float] = None) -> np.ndarray:
    lo = float(np.min(x)) if lo is None else lo
    hi = float(np.max(x)) if hi is None else hi
    return np.clip((x - lo) / max(hi - lo, 1e-12), 0, 1).astype(np.float32)


def colormap(x01: np.ndarray, cmap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
    c = cv2.applyColorMap(to_u8(x01), cmap)
    return to_float(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))


# --------------------------------------------------------------------------- #
# Tiled processing (high-resolution images / neural models)
# --------------------------------------------------------------------------- #
def process_tiled(
    img: np.ndarray,
    fn: Callable[[np.ndarray], np.ndarray],
    tile: int = 512,
    overlap: int = 32,
    multiple: int = 8,
) -> np.ndarray:
    """Apply ``fn`` over overlapping tiles with linear-feathered blending.

    ``fn`` maps (h, w, 3) -> (h, w, 3) and must preserve spatial size. Tiles are padded
    (reflect) to a multiple of ``multiple`` so U-Net style networks work.
    """
    h, w = img.shape[:2]
    if max(h, w) <= tile:
        return _apply_padded(img, fn, multiple)
    out = np.zeros_like(img, dtype=np.float32)
    wsum = np.zeros((h, w, 1), dtype=np.float32)
    step = tile - 2 * overlap
    ramp = np.ones(tile, dtype=np.float32)
    if overlap > 0:
        r = np.linspace(0, 1, overlap * 2 + 2, dtype=np.float32)[1:-1]
        ramp[: overlap * 2] = r
        ramp[-overlap * 2 :] = r[::-1]
    win = np.minimum.outer(ramp, ramp)[..., None]
    ys = list(range(0, max(h - tile, 0) + 1, step))
    xs = list(range(0, max(w - tile, 0) + 1, step))
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)
    for y in ys:
        for x in xs:
            patch = img[y : y + tile, x : x + tile]
            res = _apply_padded(patch, fn, multiple)
            ww = win[: patch.shape[0], : patch.shape[1]]
            out[y : y + patch.shape[0], x : x + patch.shape[1]] += res * ww
            wsum[y : y + patch.shape[0], x : x + patch.shape[1]] += ww
    return out / np.maximum(wsum, 1e-6)


def _apply_padded(img: np.ndarray, fn, multiple: int) -> np.ndarray:
    h, w = img.shape[:2]
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph or pw:
        img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    out = fn(img)
    return out[:h, :w]


# --------------------------------------------------------------------------- #
# Result cache
# --------------------------------------------------------------------------- #
def digest(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(p.tobytes())
            h.update(str(p.shape).encode())
        elif isinstance(p, (bytes, bytearray)):
            h.update(p)
        else:
            h.update(json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:24]


class ResultCache:
    """Small in-memory LRU of processed results (bounded by approximate byte size)."""

    def __init__(self, max_bytes: int = 1_500_000_000):
        self.max_bytes = max_bytes
        self._d: "dict[str, tuple[object, int]]" = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _size(obj) -> int:
        if isinstance(obj, np.ndarray):
            return obj.nbytes
        if isinstance(obj, dict):
            return sum(ResultCache._size(v) for v in obj.values())
        if isinstance(obj, (list, tuple)):
            return sum(ResultCache._size(v) for v in obj)
        return 64

    def get(self, key):
        with self._lock:
            if key in self._d:
                v = self._d.pop(key)
                self._d[key] = v
                self.hits += 1
                return v[0]
            self.misses += 1
            return None

    def put(self, key, obj):
        with self._lock:
            self._d[key] = (obj, self._size(obj))
            while sum(s for _, s in self._d.values()) > self.max_bytes and len(self._d) > 1:
                self._d.pop(next(iter(self._d)))

    def stats(self) -> Dict:
        with self._lock:
            return {
                "entries": len(self._d),
                "bytes_mb": round(sum(s for _, s in self._d.values()) / 2**20, 1),
                "hits": self.hits,
                "misses": self.misses,
            }

    def clear(self):
        with self._lock:
            self._d.clear()
            self.hits = self.misses = 0


CACHE = ResultCache()
