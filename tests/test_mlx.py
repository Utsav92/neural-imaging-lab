import numpy as np
import pytest

from nil import mlx_backend, neural, samples

pytestmark = pytest.mark.skipif(not mlx_backend.AVAILABLE or "zero_dce_pp_mlx" not in {m["id"] for m in neural.list_models() if m["status"] == "ready"},
                                reason="MLX or Zero-DCE++ weights not available")


def test_mlx_matches_float64_torch_reference():
    import torch

    img = (samples.get_sample("coffee", 384) * 0.2).astype(np.float32)
    m = neural._build("zero_dce_pp")
    m.load_state_dict(neural._load_state(neural.MODELS_DIR / "zero_dce_pp.pth"))
    with torch.no_grad():
        ref = m.eval().double()(torch.from_numpy(img.transpose(2, 0, 1)[None]).double())[0].permute(1, 2, 0).clamp(0, 1).numpy()
    out = mlx_backend.run("zero_dce_pp_mlx", img)
    assert "mlx" in out["device"]
    assert np.abs(out["image"] - ref).max() < 1e-3


def test_mlx_resize_matches_torch_align_corners():
    import mlx.core as mx
    import torch
    import torch.nn.functional as F

    x = np.random.default_rng(0).random((1, 37, 51, 3)).astype(np.float32)
    a = np.array(mlx_backend._resize_ac(mx.array(x), 11, 80))
    b = F.interpolate(torch.from_numpy(x.transpose(0, 3, 1, 2)), size=(11, 80), mode="bilinear", align_corners=True).permute(0, 2, 3, 1).numpy()
    assert np.abs(a - b).max() < 1e-5


def test_coreml_matches_float64_torch_reference():
    from nil import coreml_backend

    if not coreml_backend.AVAILABLE:
        pytest.skip(coreml_backend.WHY)
    import torch

    img = (samples.get_sample("coffee", 256) * 0.2).astype(np.float32)
    m = neural._build("zero_dce_pp")
    m.load_state_dict(neural._load_state(neural.MODELS_DIR / "zero_dce_pp.pth"))
    with torch.no_grad():
        ref = m.eval().double()(torch.from_numpy(img.transpose(2, 0, 1)[None]).double())[0].permute(1, 2, 0).clamp(0, 1).numpy()
    out = coreml_backend.run("zero_dce_pp_coreml", img)
    assert "coreml" in out["device"]
    assert np.abs(out["image"] - ref).max() < 0.02  # Core ML may run fp16 on the ANE/GPU
