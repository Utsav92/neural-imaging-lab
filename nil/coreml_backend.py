"""Core ML inference path (Apple Neural Engine / GPU / CPU chosen by Core ML).

Zero-DCE++ is converted from the *same* official PyTorch checkpoint with coremltools (torch.jit.trace -> ML Program),
one compiled package per input shape, cached under models/coreml/. Compute units default to ALL (ANE+GPU+CPU)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

try:
    import coremltools as ct

    AVAILABLE, WHY = True, ""
except Exception as ex:  # pragma: no cover
    AVAILABLE, WHY = False, f"coremltools not importable: {ex}"

_MODELS: Dict[str, object] = {}


def _package(name: str, h: int, w: int) -> Path:
    from . import neural

    d = neural.MODELS_DIR / "coreml"
    d.mkdir(exist_ok=True)
    return d / f"{name}_{h}x{w}.mlpackage"


def _static_wrapper(net, h: int, w: int):
    """Same computation as DCENet.forward but with the resize sizes fixed at trace time (Core ML cannot convert the
    dynamic size arithmetic that F.interpolate(scale_factor=...) produces)."""
    import math

    import torch
    import torch.nn.functional as F

    class Static(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x):
            n, sf = self.net, self.net.scale_factor
            dh, dw = int(math.floor(h * (1 / sf))), int(math.floor(w * (1 / sf)))
            xd = F.interpolate(x, size=(dh, dw), mode="bilinear", align_corners=True) if sf != 1 else x
            x1 = F.relu(n.e_conv1(xd)); x2 = F.relu(n.e_conv2(x1)); x3 = F.relu(n.e_conv3(x2)); x4 = F.relu(n.e_conv4(x3))
            x5 = F.relu(n.e_conv5(torch.cat([x3, x4], 1))); x6 = F.relu(n.e_conv6(torch.cat([x2, x5], 1)))
            r = torch.tanh(n.e_conv7(torch.cat([x1, x6], 1)))
            if sf != 1:
                r = F.interpolate(r, size=(h, w), mode="bilinear", align_corners=True)
            y = x
            for _ in range(n.n_iter):
                y = y + r * (y * y - y)
            return y

    return Static()


def _convert(name: str, h: int, w: int):
    import torch

    from . import neural

    src = {"zero_dce_pp_coreml": "zero_dce_pp"}[name]
    net = neural._build(src)
    net.load_state_dict(neural._load_state(neural.MODELS_DIR / neural.REGISTRY[src]["file"]), strict=True)
    net.eval()
    traced = torch.jit.trace(_static_wrapper(net, h, w).eval(), torch.zeros(1, 3, h, w), strict=False)
    ml = ct.convert(traced, inputs=[ct.TensorType(name="x", shape=(1, 3, h, w))], outputs=[ct.TensorType(name="y")],
                    convert_to="mlprogram", minimum_deployment_target=ct.target.macOS14, compute_units=ct.ComputeUnit.ALL)
    ml.save(str(_package(name, h, w)))
    return ml


def run(name: str, img: np.ndarray) -> Dict:
    h, w = img.shape[:2]
    key = f"{name}_{h}x{w}"
    if key not in _MODELS:
        pkg = _package(name, h, w)
        _MODELS.clear()  # keep a single compiled model resident
        _MODELS[key] = ct.models.MLModel(str(pkg), compute_units=ct.ComputeUnit.ALL) if pkg.exists() else _convert(name, h, w)
    x = img.transpose(2, 0, 1)[None].astype(np.float32)
    y = _MODELS[key].predict({"x": x})["y"]
    return {"image": np.clip(np.asarray(y)[0].transpose(1, 2, 0), 0, 1).astype(np.float32), "device": "coreml:ALL (ANE/GPU/CPU)", "dtype": "float16/32 (Core ML decides)", "model": name}


def unload():
    _MODELS.clear()
