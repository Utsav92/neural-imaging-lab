"""Project 3 – Neural / classical Image Signal Processor (RAW Bayer -> RGB).

Stages (every stage output is returned for inspection):
 1 raw  2 black level  3 defective pixels  4 lens shading  5 sensor NR  6 white balance  7 demosaic  8 CCM
 9 chromatic aberration  10 exposure  11 tone mapping  12 gamma  13 sharpening  14 colour-space conversion  15 render
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage
from scipy.interpolate import PchipInterpolator

from . import metrics as M
from . import neural, tone
from .common import Profiler, linear_to_srgb, luminance, srgb_to_lab, srgb_to_linear, to_u8
from .samples import COLORCHECKER_SRGB

PATTERNS = {"RGGB": [["R", "G"], ["G", "B"]], "BGGR": [["B", "G"], ["G", "R"]],
            "GRBG": [["G", "R"], ["B", "G"]], "GBRG": [["G", "B"], ["R", "G"]]}
CIDX = {"R": 0, "G": 1, "B": 2}

# Synthetic sensor colour matrix (camera RGB -> linear sRGB). Rows sum to 1 so that white balance + CCM keeps neutrals neutral.
SENSOR_CCM = np.array([[1.75, -0.55, -0.20], [-0.30, 1.55, -0.25], [0.05, -0.60, 1.55]], np.float32)

# linear sRGB -> output colour spaces (linear)
CS_MATRICES = {
    "sRGB": np.eye(3, dtype=np.float32),
    "Display P3": np.array([[0.8225, 0.1774, 0.0], [0.0332, 0.9669, 0.0], [0.0171, 0.0724, 0.9108]], np.float32),
    "Adobe RGB": np.array([[0.7152, 0.2848, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0412, 0.9588]], np.float32),
    "Rec.2020": np.array([[0.6274, 0.3293, 0.0433], [0.0691, 0.9195, 0.0114], [0.0164, 0.0880, 0.8956]], np.float32),
}

# CIE 1931 spectral locus (standard values) for the chromaticity plot
SPECTRAL_LOCUS = [(0.1741, 0.0050), (0.1714, 0.0051), (0.1644, 0.0109), (0.1440, 0.0297), (0.1241, 0.0578), (0.0913, 0.1327), (0.0454, 0.2950),
                  (0.0082, 0.5384), (0.0139, 0.7502), (0.0743, 0.8338), (0.1547, 0.8059), (0.2296, 0.7543), (0.3016, 0.6923), (0.3731, 0.6245),
                  (0.4441, 0.5547), (0.5125, 0.4866), (0.5752, 0.4242), (0.6270, 0.3725), (0.6658, 0.3340), (0.6915, 0.3083), (0.7079, 0.2920),
                  (0.7190, 0.2809), (0.7260, 0.2740), (0.7347, 0.2653)]

DEFAULTS = dict(
    pattern="RGGB", black_level=64.0, white_level=1023.0, iso=800,
    dpc=True, dpc_threshold=0.08, lens_shading=0.0, sensor_nr=0.4,
    wb_mode="auto_grayworld",  # auto_grayworld | auto_whitepatch | manual | kelvin | metadata
    wb_gains=[1.0, 1.0, 1.0], color_temp=6500,
    demosaic="malvar",  # bilinear | malvar | vng | edge_aware
    rgb_gains=[1.0, 1.0, 1.0], ccm=None, ca_correct=True, ca_manual=[0.0, 0.0],
    exposure=0.0, tone="filmic", gamma="srgb", gamma_value=2.2, tone_curve=[0.0, 0.25, 0.5, 0.75, 1.0],
    sharpen=0.3, color_space="sRGB", model="classical",  # classical | unet_isp | light_cnn_isp | deepisp | pynet
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def cfa_color_map(h: int, w: int, pattern: str) -> np.ndarray:
    """(H,W) int array with 0=R 1=G 2=B."""
    p = PATTERNS[pattern]
    base = np.array([[CIDX[p[0][0]], CIDX[p[0][1]]], [CIDX[p[1][0]], CIDX[p[1][1]]]])
    return np.tile(base, (h // 2 + 1, w // 2 + 1))[:h, :w]


def colorize_mosaic(mosaic01: np.ndarray, pattern: str) -> np.ndarray:
    cm = cfa_color_map(*mosaic01.shape, pattern)
    out = np.zeros(mosaic01.shape + (3,), np.float32)
    for c in range(3):
        out[..., c] = np.where(cm == c, mosaic01, 0)
    return out


def split_planes(mosaic01: np.ndarray, pattern: str) -> Dict[str, np.ndarray]:
    """Per-colour sparse sensor channels (zeros where that colour is not sampled), for display."""
    cm = cfa_color_map(*mosaic01.shape, pattern)
    return {n: np.where(cm == i, mosaic01, 0).astype(np.float32) for n, i in CIDX.items()}


def mosaic_from_rgb(rgb: np.ndarray, pattern: str) -> np.ndarray:
    h, w = rgb.shape[:2]
    cm = cfa_color_map(h, w, pattern)
    return np.take_along_axis(rgb, cm[..., None], axis=2)[..., 0]


# --------------------------------------------------------------------------- #
# Sensor simulator (ground truth known)
# --------------------------------------------------------------------------- #
def kelvin_rgb(kelvin: float) -> np.ndarray:
    """Linear-sRGB colour of a white surface under ``kelvin`` illumination, G-normalised."""
    return 1.0 / tone.kelvin_to_gains(kelvin)


def simulate_raw(rgb_srgb: np.ndarray, pattern: str = "RGGB", iso: float = 800, kelvin: float = 4500, black: float = 64, white: float = 1023,
                 vignette: float = 0.35, ca: float = 0.0015, hot_pct: float = 0.02, exposure_ev: float = -1.5, seed: int = 0, noise: bool = True) -> Dict:
    """Render an sRGB image through a synthetic Bayer sensor. Returns the RAW mosaic (DN units) + exact ground-truth metadata."""
    rng = np.random.default_rng(seed)
    h, w = rgb_srgb.shape[:2]
    h, w = h - h % 2, w - w % 2
    lin = srgb_to_linear(rgb_srgb[:h, :w]).astype(np.float64) * 2.0**exposure_ev
    cam = lin @ np.linalg.inv(SENSOR_CCM).T
    ill = (np.linalg.inv(SENSOR_CCM) @ kelvin_rgb(kelvin))
    ill = ill / ill[1]
    cam = cam * ill[None, None, :]
    cam = np.clip(cam, 0, None)
    # lateral chromatic aberration: R and B magnified/shrunk about the centre
    if ca:
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        for c, s in ((0, 1 + ca), (2, 1 - ca)):
            mx, my = ((gx - w / 2) / s + w / 2).astype(np.float32), ((gy - h / 2) / s + h / 2).astype(np.float32)
            cam[..., c] = cv2.remap(cam[..., c].astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if vignette:
        yy, xx = np.mgrid[0:h, 0:w]
        r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
        cam = cam * (1 - vignette * r2)[..., None]
    mos = mosaic_from_rgb(cam.astype(np.float64), pattern)
    full_well = 4000.0
    if noise:
        read = 1.5 + 0.8 * np.log2(max(iso, 100) / 100.0)
        e = rng.poisson(np.clip(mos, 0, None) * full_well).astype(np.float64) + rng.normal(0, read, mos.shape)
        mos = e / full_well
    dn = black + np.clip(mos, 0, 1) * (white - black)
    n_hot = int(h * w * hot_pct / 100)
    ys, xs = rng.integers(0, h, n_hot), rng.integers(0, w, n_hot)
    hot = rng.random(n_hot) < 0.6
    dn[ys[hot], xs[hot]] = white
    dn[ys[~hot], xs[~hot]] = black
    dn = np.round(np.clip(dn, 0, white)).astype(np.float32)
    gains_true = 1.0 / ill
    gains_true = gains_true / gains_true[1]
    return {"raw": dn, "meta": {"pattern": pattern, "black_level": black, "white_level": white, "iso": iso, "kelvin": kelvin,
                                 "wb_gains_true": gains_true.tolist(), "ccm_true": SENSOR_CCM.tolist(), "vignette": vignette,
                                 "ca": ca, "n_defective": int(n_hot), "exposure_ev": exposure_ev},
            "reference": rgb_srgb[:h, :w].astype(np.float32)}


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #
def black_level_correct(raw: np.ndarray, black: float, white: float) -> np.ndarray:
    return np.clip((raw - black) / max(white - black, 1.0), 0, 1).astype(np.float32)


def defective_pixel_correct(m: np.ndarray, pattern: str, thr: float = 0.08) -> Tuple[np.ndarray, int]:
    """Replace pixels deviating from ALL same-colour neighbours by > thr (plus 2 sigma of local noise) with their median."""
    out = m.copy()
    n = 0
    fp = np.ones((3, 3), bool)
    fp[1, 1] = False
    for dy in (0, 1):
        for dx in (0, 1):
            pl = m[dy::2, dx::2]
            mx, mn = ndimage.maximum_filter(pl, footprint=fp, mode="reflect"), ndimage.minimum_filter(pl, footprint=fp, mode="reflect")
            med = ndimage.median_filter(pl, footprint=fp, mode="reflect")
            bad = (pl > mx + thr) | (pl < mn - thr)
            n += int(bad.sum())
            out[dy::2, dx::2] = np.where(bad, med, pl)
    return out, n


def lens_shading_correct(m: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0:
        return m
    h, w = m.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
    return m / np.maximum(1 - strength * r2, 0.2)


def sensor_denoise(m: np.ndarray, pattern: str, strength: float) -> np.ndarray:
    """Raw-domain NLM per CFA plane in the sqrt (Poisson variance-stabilised) domain."""
    if strength <= 1e-3:
        return m
    out = m.copy()
    for dy in (0, 1):
        for dx in (0, 1):
            pl = np.sqrt(np.clip(m[dy::2, dx::2], 0, 1))
            vmax = max(float(np.percentile(pl, 99.8)), 1e-3)
            u8 = to_u8(pl / vmax)
            sig = M.noise_sigma(np.stack([pl / vmax] * 3, -1))
            h = float(np.clip(sig * 255 * (0.8 + 2.2 * strength), 1.0, 40.0))
            d = cv2.fastNlMeansDenoising(u8, None, h, 5, 15).astype(np.float32) / 255.0 * vmax
            out[dy::2, dx::2] = d**2
    return out


def estimate_wb(mosaic01: np.ndarray, pattern: str, mode: str) -> np.ndarray:
    cm = cfa_color_map(*mosaic01.shape, pattern)
    if mode == "auto_whitepatch":
        v = [np.percentile(mosaic01[cm == c], 99.0) for c in range(3)]
    else:  # gray world on mid-tones (ignore clipped / near-black)
        sel = (mosaic01 > 0.01) & (mosaic01 < 0.95)
        v = [mosaic01[(cm == c) & sel].mean() if ((cm == c) & sel).any() else 1.0 for c in range(3)]
    v = np.maximum(np.array(v), 1e-6)
    g = v[1] / v
    return (g / g[1]).astype(np.float32)


def apply_wb(mosaic01: np.ndarray, pattern: str, gains: np.ndarray) -> np.ndarray:
    cm = cfa_color_map(*mosaic01.shape, pattern)
    return np.clip(mosaic01 * np.asarray(gains, np.float32)[cm], 0, None)


_K_BIL_G = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4
_K_BIL_RB = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4
_MHC = {
    "G": np.array([[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]], np.float32) / 8,
    "Hrow": np.array([[0, 0, .5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1], [0, -1, 0, -1, 0], [0, 0, .5, 0, 0]], np.float32) / 8,
    "RB": np.array([[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5], [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]], np.float32) / 8,
}


def demosaic(m: np.ndarray, pattern: str, algo: str) -> np.ndarray:
    h, w = m.shape
    cm = cfa_color_map(h, w, pattern)
    if algo in ("vng", "edge_aware"):
        code = {"RGGB": "RG", "BGGR": "BG", "GRBG": "GR", "GBRG": "GB"}[pattern]
        # OpenCV naming refers to the 2x2 block starting at (1,1)... map empirically: cv2 'BayerBG2RGB' == RGGB layout
        cvname = {"RGGB": "BG", "BGGR": "RG", "GRBG": "GB", "GBRG": "GR"}[pattern]
        suffix = "_VNG" if algo == "vng" else "_EA"
        const = getattr(cv2, f"COLOR_Bayer{cvname}2RGB{suffix}")
        if algo == "vng":  # OpenCV VNG is 8-bit only: run in the sqrt (perceptual) domain to limit quantisation damage
            u8 = np.clip(np.sqrt(np.clip(m, 0, 1)) * 255 + 0.5, 0, 255).astype(np.uint8)
            return (cv2.cvtColor(u8, const).astype(np.float32) / 255.0) ** 2
        u16 = np.clip(m * 65535, 0, 65535).astype(np.uint16)
        return cv2.cvtColor(u16, const).astype(np.float32) / 65535.0
    out = np.zeros((h, w, 3), np.float32)
    if algo == "bilinear":
        for c in range(3):
            plane = np.where(cm == c, m, 0).astype(np.float32)
            k = _K_BIL_G if c == 1 else _K_BIL_RB
            out[..., c] = cv2.filter2D(plane, -1, k, borderType=cv2.BORDER_REFLECT)
        # sampled positions keep the measured value exactly
        for c in range(3):
            out[..., c] = np.where(cm == c, m, out[..., c])
        return out
    if algo == "malvar":
        mp = cv2.copyMakeBorder(m, 2, 2, 2, 2, cv2.BORDER_REFLECT)
        f = {k: cv2.filter2D(mp, -1, v, borderType=cv2.BORDER_REFLECT)[2:-2, 2:-2] for k, v in _MHC.items()}
        f["Hcol"] = cv2.filter2D(mp, -1, _MHC["Hrow"].T.copy(), borderType=cv2.BORDER_REFLECT)[2:-2, 2:-2]
        # for green pixels: is the horizontal neighbour red? (decides which kernel interpolates R vs B)
        horiz_is_r = np.zeros((h, w), bool)
        left = np.roll(cm, 1, axis=1)
        horiz_is_r = left == 0
        horiz_is_b = left == 2
        for c in range(3):
            res = np.zeros((h, w), np.float32)
            same = cm == c
            res[same] = m[same]
            if c == 1:
                diff = ~same
                res[diff] = f["G"][diff]
            else:
                at_g = cm == 1
                other = 2 if c == 0 else 0
                at_other = cm == other
                horiz_target = horiz_is_r if c == 0 else horiz_is_b
                res[at_other] = f["RB"][at_other]
                sel = at_g & horiz_target
                res[sel] = f["Hrow"][sel]
                sel = at_g & ~horiz_target
                res[sel] = f["Hcol"][sel]
            out[..., c] = res
        return np.clip(out, 0, None)
    raise ValueError(f"unknown demosaic '{algo}'")


def estimate_ca(rgb: np.ndarray, search: float = 0.004, steps: int = 17) -> Tuple[float, float]:
    """Radial scale of R and B relative to G maximising gradient-magnitude correlation. Returns (sR, sB) offsets (1+s)."""
    h, w = rgb.shape[:2]
    s = min(1.0, 700 / max(h, w))
    small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb
    hh, ww = small.shape[:2]
    gx, gy = np.meshgrid(np.arange(ww, dtype=np.float32), np.arange(hh, dtype=np.float32))

    def gm(c):
        c = cv2.GaussianBlur(c, (0, 0), 0.8)
        return np.hypot(cv2.Sobel(c, cv2.CV_32F, 1, 0), cv2.Sobel(c, cv2.CV_32F, 0, 1))

    g = gm(small[..., 1])
    g = (g - g.mean()) / (g.std() + 1e-9)
    mask = np.hypot(gx - ww / 2, gy - hh / 2) > 0.25 * min(ww, hh)  # CA grows with radius -> use outer region
    res = []
    for c in (0, 2):
        best, bs = -2, 0.0
        for sc in np.linspace(-search, search, steps):
            mx, my = ((gx - ww / 2) / (1 + sc) + ww / 2).astype(np.float32), ((gy - hh / 2) / (1 + sc) + hh / 2).astype(np.float32)
            wc = cv2.remap(small[..., c], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            a = gm(wc)
            a = (a - a.mean()) / (a.std() + 1e-9)
            ncc = float((a * g)[mask].mean())
            if ncc > best:
                best, bs = ncc, float(sc)
        res.append(bs)
    return res[0], res[1]


def ca_correct(rgb: np.ndarray, sr: float, sb: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = rgb.copy()
    for c, s in ((0, sr), (2, sb)):
        if abs(s) > 1e-6:
            out[..., c] = cv2.remap(np.ascontiguousarray(rgb[..., c], dtype=np.float32), ((gx - w / 2) / (1 + s) + w / 2).astype(np.float32), ((gy - h / 2) / (1 + s) + h / 2).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return out


def tone_map(lin: np.ndarray, op: str) -> np.ndarray:
    """Returns *linear* tone-mapped RGB (gamma is a separate stage)."""
    if op in ("none", "clip"):
        return np.clip(lin, 0, 1)
    if op == "reinhard":
        y = luminance(lin)
        yl = y / (1 + y) * (1 + y / 4.0)
        return np.clip(tone.apply_luma_gain(lin, yl, np.maximum(y, 1e-6)), 0, 1)
    if op == "local":
        return np.clip(tone.local_tonemap(lin * 1.0, compression=0.5, detail=1.1), 0, 1)
    # filmic (ACES-fit): operate in linear, return linear
    x = lin
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0, 1)


def gamma_encode(lin: np.ndarray, kind: str, value: float) -> np.ndarray:
    return linear_to_srgb(lin) if kind == "srgb" else np.power(np.clip(lin, 0, 1), 1.0 / max(value, 0.1)).astype(np.float32)


def tone_curve_lut(points: List[float]) -> np.ndarray:
    xs = np.linspace(0, 1, len(points))
    f = PchipInterpolator(xs, np.clip(points, 0, 1))
    return f(np.linspace(0, 1, 1024)).astype(np.float32)


def apply_curve(img: np.ndarray, points: List[float]) -> np.ndarray:
    if np.allclose(points, np.linspace(0, 1, len(points)), atol=1e-4):
        return img
    lut = tone_curve_lut(points)
    return lut[np.clip((img * 1023).astype(np.int32), 0, 1023)]


def tone_response(op: str, gamma_kind: str, gamma_value: float, curve: List[float], exposure: float, n: int = 65) -> Dict:
    xs = np.linspace(0, 1, n).astype(np.float32)
    g = np.stack([xs] * 3, -1)[None] * 2.0**exposure
    t = tone_map(g, op)
    e = gamma_encode(t, gamma_kind, gamma_value)
    e = apply_curve(e, curve)
    return {"x": xs.tolist(), "y": e[0, :, 1].tolist()}


def xy_chromaticity(rgb_srgb: np.ndarray, n: int = 6000, seed: int = 0) -> Dict:
    flat = rgb_srgb.reshape(-1, 3)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(flat), min(n, len(flat)), replace=False)
    xyz = srgb_to_linear(flat[idx]).astype(np.float64) @ np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]).T
    s = xyz.sum(1)
    ok = s > 1e-4
    xy = xyz[ok, :2] / s[ok, None]
    col = flat[idx][ok]
    return {"xy": xy.round(4).tolist(), "rgb": (col * 255).astype(int).tolist(), "locus": SPECTRAL_LOCUS,
            "srgb_gamut": [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]], "white": [0.3127, 0.3290]}


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def process(raw: np.ndarray, params: Optional[Dict] = None, meta: Optional[Dict] = None, progress: Optional[Callable] = None) -> Dict:
    """Run the ISP. ``raw`` is a Bayer mosaic in DN units. Returns final image + every stage + diagnostics."""
    p = {**DEFAULTS, **(params or {})}
    pattern = p["pattern"]
    prof = Profiler()
    stages: Dict[str, np.ndarray] = {}
    diag: Dict = {"algorithms": []}
    prog = progress or (lambda x: None)
    raw = raw[: raw.shape[0] - raw.shape[0] % 2, : raw.shape[1] - raw.shape[1] % 2]
    if p["model"] == "pynet":  # end-to-end network: replaces black level ... sharpening entirely
        with prof.stage("pynet_end_to_end"):
            r = neural.run_pynet(raw, pattern)
        diag["neural"] = {"device": r["device"], "dtype": r["dtype"], **neural.MANAGER.load_report}
        diag["algorithms"].append(f"PyNET end-to-end RAW->RGB ({r['device']}); all manual ISP stages bypassed (input DN/1020, packed B,Gb,R,Gr). Output border cropped by {r['cropped_px']} px and edge-padded")
        diag["tone_response"] = tone_response(p["tone"], p["gamma"], p["gamma_value"], p["tone_curve"], p["exposure"])
        stages["15_final"] = r["image"]
        prog(1.0)
        return {"image": r["image"], "stages": stages, "diagnostics": diag, "profile": prof.finish(), "params": p}

    with prof.stage("1_raw"):
        stages["1_raw_mosaic"] = colorize_mosaic(np.clip((raw - raw.min()) / max(raw.max() - raw.min(), 1), 0, 1) ** 0.5, pattern)
        planes = split_planes(np.clip((raw - p["black_level"]) / max(p["white_level"] - p["black_level"], 1), 0, 1) ** 0.5, pattern)
        for k, v in planes.items():
            stages[f"1_sensor_{k}"] = colorize_mosaic(v, pattern)
    with prof.stage("2_black_level"):
        m = black_level_correct(raw, p["black_level"], p["white_level"])
        stages["2_black_level"] = colorize_mosaic(m**0.5, pattern)
    prog(0.1)
    with prof.stage("3_defective_pixels"):
        if p["dpc"]:
            m, nbad = defective_pixel_correct(m, pattern, p["dpc_threshold"])
            diag["defective_pixels_corrected"] = nbad
            diag["algorithms"].append("defective-pixel correction (same-colour neighbourhood min/max test, median replace)")
        stages["3_dpc"] = colorize_mosaic(m**0.5, pattern)
    with prof.stage("4_lens_shading"):
        m = lens_shading_correct(m, p["lens_shading"])
        if p["lens_shading"] > 0:
            diag["algorithms"].append(f"radial lens-shading gain (1/(1-{p['lens_shading']:.2f} r^2))")
        stages["4_lens_shading"] = colorize_mosaic(np.clip(m, 0, 1) ** 0.5, pattern)
    prog(0.2)

    neural_isp = p["model"] in ("unet_isp", "light_cnn_isp", "deepisp")
    with prof.stage("5_sensor_nr"):
        if not neural_isp:
            # sensor ISO scales the denoiser: higher gain => more read/shot noise relative to signal (0.6x at ISO100 ... 1.4x at ISO12800)
            nr_eff = float(np.clip(p["sensor_nr"] * (0.6 + 0.8 * np.log2(max(p["iso"], 100) / 100.0) / 7.0), 0, 1))
            diag["sensor_nr_effective"] = nr_eff
            m = sensor_denoise(m, pattern, nr_eff)
            if nr_eff > 0:
                diag["algorithms"].append(f"raw-domain sqrt-VST NLM per CFA plane (strength {nr_eff:.2f}, ISO-scaled)")
        stages["5_sensor_nr"] = colorize_mosaic(np.clip(m, 0, 1) ** 0.5, pattern)
    prog(0.35)

    with prof.stage("6_white_balance"):
        mode = p["wb_mode"]
        if mode in ("auto_grayworld", "auto_whitepatch"):
            gains = estimate_wb(m, pattern, mode)
        elif mode == "kelvin":
            gains = tone.kelvin_to_gains(p["color_temp"])
        elif mode == "metadata" and meta and meta.get("camera_wb") is not None:
            gains = np.asarray(meta["camera_wb"], np.float32)
        else:
            gains = np.asarray(p["wb_gains"], np.float32)
        gains = np.asarray(gains, np.float32) / gains[1] if gains[1] else gains
        diag["wb_gains"] = gains.tolist()
        diag["wb_mode"] = mode
        m = apply_wb(m, pattern, gains)
        stages["6_white_balance"] = colorize_mosaic(np.clip(m, 0, 1) ** 0.5, pattern)
        if meta and meta.get("wb_gains_true"):
            diag["wb_angular_error_deg"] = M.wb_angular_error(1.0 / gains, 1.0 / np.asarray(meta["wb_gains_true"]))
    prog(0.45)

    with prof.stage("7_demosaic"):
        if neural_isp:
            rgb0 = demosaic(np.clip(m, 0, 1), pattern, "bilinear")
            r = neural.run_network(p["model"], np.sqrt(np.clip(rgb0, 0, 1)).astype(np.float32), tile=1024 if p["model"] == "deepisp" else 512)  # DeepISP has a global branch: avoid per-tile statistics
            rgb = np.clip(r["image"], 0, 1) ** 2
            diag["neural"] = {"device": r["device"], "dtype": r["dtype"], **neural.MANAGER.load_report}
            diag["algorithms"].append(f"{neural.REGISTRY[p['model']]['label']} joint demosaic+denoise on bilinear input (sqrt domain)")
        else:
            rgb = demosaic(np.clip(m, 0, 1.5), pattern, p["demosaic"])
            diag["algorithms"].append(f"demosaic: {p['demosaic']}")
        stages["7_demosaiced"] = np.clip(linear_to_srgb(np.clip(rgb, 0, 1)), 0, 1)
    prog(0.6)

    with prof.stage("8_color_correction"):
        rgb = rgb * np.asarray(p["rgb_gains"], np.float32)[None, None, :]
        ccm = np.asarray(p["ccm"] if p["ccm"] is not None else (meta.get("ccm") if meta and meta.get("ccm") is not None else SENSOR_CCM), np.float32).reshape(3, 3)
        diag["ccm"] = ccm.tolist()
        rgb = np.clip(rgb @ ccm.T, 0, None)
        stages["8_color_corrected"] = np.clip(linear_to_srgb(np.clip(rgb, 0, 1)), 0, 1)
    with prof.stage("9_chromatic_aberration"):
        sr, sb = 0.0, 0.0
        if p["ca_correct"]:
            sr, sb = estimate_ca(np.clip(rgb, 0, 1))
        sr, sb = sr + p["ca_manual"][0], sb + p["ca_manual"][1]
        rgb = ca_correct(rgb, sr, sb)
        diag["ca_scale"] = {"red": sr, "blue": sb}
        stages["9_ca_corrected"] = np.clip(linear_to_srgb(np.clip(rgb, 0, 1)), 0, 1)
    prog(0.75)
    with prof.stage("10_exposure"):
        rgb = rgb * 2.0 ** p["exposure"]
    with prof.stage("11_tone_mapping"):
        tm = tone_map(rgb, p["tone"])
        diag["algorithms"].append(f"tone mapping: {p['tone']}")
        stages["11_tone_mapped"] = np.clip(linear_to_srgb(tm), 0, 1)
    with prof.stage("12_gamma"):
        enc = gamma_encode(tm, p["gamma"], p["gamma_value"])
        enc = apply_curve(enc, p["tone_curve"])
        stages["12_gamma_curve"] = np.clip(enc, 0, 1)
    with prof.stage("13_sharpen"):
        enc = tone.unsharp_luma(np.clip(enc, 0, 1), p["sharpen"], radius=1.0, threshold=0.003)
        stages["13_sharpened"] = enc
    with prof.stage("14_colour_space"):
        if p["color_space"] != "sRGB":
            lin = srgb_to_linear(enc) @ CS_MATRICES[p["color_space"]].T
            enc = gamma_encode(np.clip(lin, 0, 1), "srgb", 2.2)
    final = np.clip(enc, 0, 1).astype(np.float32)
    stages["15_final"] = final
    prog(1.0)
    diag["tone_response"] = tone_response(p["tone"], p["gamma"], p["gamma_value"], p["tone_curve"], p["exposure"])
    return {"image": final, "stages": stages, "diagnostics": diag, "profile": prof.finish(), "params": p}


# --------------------------------------------------------------------------- #
# RAW file loading -> ISP-ready dict
# --------------------------------------------------------------------------- #
def raw_to_linear_rgb(raw_dict: Dict) -> np.ndarray:
    """Minimal RAW -> linear camera RGB (black level, camera WB, bilinear demosaic) for the Night Mode linear path."""
    m = black_level_correct(raw_dict["mosaic"], raw_dict["black_level"], raw_dict["white_level"])
    m = apply_wb(m, raw_dict["pattern"], raw_dict.get("camera_wb", np.ones(3)))
    return demosaic(m, raw_dict["pattern"], "bilinear")


# --------------------------------------------------------------------------- #
# ColorChecker evaluation
# --------------------------------------------------------------------------- #
def colorchecker_evaluate(img_srgb: np.ndarray, centers: Optional[np.ndarray] = None) -> Dict:
    """ΔE2000 of the 24 patches against X-Rite reference values.

    Patch centres: given, else detected with OpenCV's mcc module (if the build has it), else a regular 6x4 grid
    assuming the image is a tight chart crop. The detection method is reported.
    """
    h, w = img_srgb.shape[:2]
    method = "provided"
    if centers is None:
        centers = _detect_checker(img_srgb)
        method = "opencv-mcc" if centers is not None else None
    if centers is None:
        method = "regular-grid (assumes tight chart crop; detection unavailable/failed)"
        bw, bh = w * 0.06, h * 0.084
        cw, ch = (w - 2 * bw) / 6, (h - 2 * bh) / 4
        centers = np.array([[bw + (c + 0.5) * cw, bh + (r + 0.5) * ch] for r in range(4) for c in range(6)], np.float32)
        cell = min(cw, ch) * 0.3
    else:
        cell = max(3, min(h, w) / 30)
    meas = []
    for cx, cy in centers:
        x0, x1, y0, y1 = int(max(cx - cell, 0)), int(min(cx + cell, w)), int(max(cy - cell, 0)), int(min(cy + cell, h))
        meas.append(img_srgb[y0:y1, x0:x1].reshape(-1, 3).mean(0))
    meas = np.array(meas, np.float32)
    from skimage.color import deltaE_ciede2000

    de = deltaE_ciede2000(srgb_to_lab(COLORCHECKER_SRGB[None])[0], srgb_to_lab(meas[None])[0])
    # neutral-patch chroma (patches 19-24) = white-balance quality
    lab = srgb_to_lab(meas[None])[0]
    neutral_chroma = np.hypot(lab[18:, 1], lab[18:, 2])
    return {"method": method, "delta_e_2000_per_patch": de.round(3).tolist(), "mean": float(de.mean()), "max": float(de.max()),
            "median": float(np.median(de)), "neutral_chroma_mean": float(neutral_chroma.mean()),
            "measured_srgb": (meas * 255).round(1).tolist(), "reference_srgb": (COLORCHECKER_SRGB * 255).round(1).tolist(),
            "centers": np.asarray(centers).round(1).tolist()}


def _detect_checker(img: np.ndarray) -> Optional[np.ndarray]:
    try:
        det = cv2.mcc.CCheckerDetector_create()
        bgr = cv2.cvtColor(to_u8(img), cv2.COLOR_RGB2BGR)
        if not det.process(bgr, cv2.mcc.MCC24, 1):
            return None
        chk = det.getBestColorChecker()
        box = chk.getBox()
        # box = 4 corners; build the 6x4 grid by bilinear interpolation of the corners
        box = np.asarray(box, np.float32).reshape(4, 2)
        c = []
        for r in range(4):
            for q in range(6):
                u, v = (q + 0.5) / 6, (r + 0.5) / 4
                p = (1 - u) * (1 - v) * box[0] + u * (1 - v) * box[1] + u * v * box[2] + (1 - u) * v * box[3]
                c.append(p)
        return np.array(c, np.float32)
    except Exception:
        return None
