"""Native Apple MLX inference path (runs on the Apple GPU through Metal, no PyTorch involved at inference time).

Currently implemented: Zero-DCE++ (depth-wise separable curve-estimation network). It loads the *same* official
checkpoint as the PyTorch path (converted OIHW -> OHWI) so the two backends can be compared numerically; see
tests/test_mlx.py. Other networks stay on PyTorch/MPS."""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn

    AVAILABLE, WHY = True, ""
except Exception as ex:  # pragma: no cover - non-Apple platforms
    AVAILABLE, WHY = False, f"mlx not importable: {ex}"


def _resize_ac(x, oh: int, ow: int):
    """Bilinear resize of an NHWC array with align_corners=True (matches torch.nn.functional.interpolate)."""
    n, h, w, c = x.shape
    ys = mx.linspace(0, h - 1, oh) if oh > 1 else mx.zeros((1,))
    xs = mx.linspace(0, w - 1, ow) if ow > 1 else mx.zeros((1,))
    y0 = mx.floor(ys).astype(mx.int32)
    x0 = mx.floor(xs).astype(mx.int32)
    y1, x1 = mx.minimum(y0 + 1, h - 1), mx.minimum(x0 + 1, w - 1)
    wy, wx = (ys - y0)[None, :, None, None], (xs - x0)[None, None, :, None]
    g = lambda yi, xi: x[:, yi][:, :, xi]
    top = g(y0, x0) * (1 - wx) + g(y0, x1) * wx
    bot = g(y1, x0) * (1 - wx) + g(y1, x1) * wx
    return top * (1 - wy) + bot * wy


if AVAILABLE:

    class _CSDN(nn.Module):
        def __init__(self, i, o):
            super().__init__()
            self.depth_conv = nn.Conv2d(i, i, 3, padding=1, groups=i)
            self.point_conv = nn.Conv2d(i, o, 1)

        def __call__(self, x):
            return self.point_conv(self.depth_conv(x))

    class MLXZeroDCEpp(nn.Module):
        def __init__(self, scale_factor=12, n_iter=8, nf=32):
            super().__init__()
            self.scale_factor, self.n_iter = scale_factor, n_iter
            self.e_conv1, self.e_conv2, self.e_conv3, self.e_conv4 = _CSDN(3, nf), _CSDN(nf, nf), _CSDN(nf, nf), _CSDN(nf, nf)
            self.e_conv5, self.e_conv6, self.e_conv7 = _CSDN(nf * 2, nf), _CSDN(nf * 2, nf), _CSDN(nf * 2, 3)

        def __call__(self, x):
            n, h, w, _ = x.shape
            xd = x if self.scale_factor == 1 else _resize_ac(x, int(math.floor(h * (1 / self.scale_factor))), int(math.floor(w * (1 / self.scale_factor))))
            x1 = nn.relu(self.e_conv1(xd)); x2 = nn.relu(self.e_conv2(x1)); x3 = nn.relu(self.e_conv3(x2)); x4 = nn.relu(self.e_conv4(x3))
            x5 = nn.relu(self.e_conv5(mx.concatenate([x3, x4], -1)))
            x6 = nn.relu(self.e_conv6(mx.concatenate([x2, x5], -1)))
            r = mx.tanh(self.e_conv7(mx.concatenate([x1, x6], -1)))
            if self.scale_factor != 1:
                r = _resize_ac(r, h, w)
            y = x
            for _ in range(self.n_iter):
                y = y + r * (y * y - y)
            return y


_CACHE: Dict[str, object] = {}


def _load(name: str):
    from . import neural

    if name in _CACHE:
        return _CACHE[name]
    if name != "zero_dce_pp_mlx":
        raise KeyError(name)
    sd = neural._load_state(neural.MODELS_DIR / neural.REGISTRY[name]["file"])
    m = MLXZeroDCEpp()
    weights = []
    for k, v in sd.items():
        a = v.numpy()
        if a.ndim == 4:
            a = a.transpose(0, 2, 3, 1)  # OIHW -> OHWI
        weights.append((k, mx.array(a)))
    m.load_weights(weights, strict=True)
    mx.eval(m.parameters())
    _CACHE.clear()
    _CACHE[name] = m
    return m


def run(name: str, img: np.ndarray) -> Dict:
    """img: float32 (H,W,3) in [0,1] -> enhanced image. Whole-image inference (the net runs on a 1/12 size copy)."""
    m = _load(name)
    y = m(mx.array(img[None].astype(np.float32)))
    mx.eval(y)
    return {"image": np.clip(np.array(y[0]), 0, 1).astype(np.float32), "device": f"mlx:{mx.default_device()}", "dtype": "float32", "model": name}


def unload():
    _CACHE.clear()
    if AVAILABLE:
        try:
            mx.clear_cache()
        except Exception:
            pass
