"""Pretrained-model tests: every model must strict-load its official checkpoint and do measurable useful work.
Skipped (not faked) when the weights are not installed - run scripts/download_models.py."""
import numpy as np
import pytest

from nil import deblur, hdr, metrics as M, neural, night, samples
from nil.common import luminance, srgb_to_linear

READY = {m["id"] for m in neural.list_models() if m["status"] == "ready"}


def need(name):
    if name not in READY:
        pytest.skip(f"{name} weights not installed")


@pytest.fixture(scope="module")
def photo():
    return samples.get_sample("coffee", 384)


@pytest.mark.parametrize("name", ["zero_dce_pp", "nafnet_night", "nafnet_deblur", "restormer_denoise", "restormer_deblur", "mprnet", "deblurgan_v2", "retinexnet", "ahdrnet", "pynet"])
def test_official_checkpoint_strict_loads(name):
    need(name)
    e = neural.REGISTRY[name]
    sd = ({f"{p}.{k}": v for p, f in e["files"].items() for k, v in neural._load_state(neural.MODELS_DIR / f).items()} if e.get("files")
          else neural._load_state(neural.MODELS_DIR / e["file"]))
    res = neural._build(name).load_state_dict(sd, strict=True)  # raises on any missing/unexpected key
    assert not res.missing_keys and not res.unexpected_keys


def test_weights_loading_refuses_pickled_code(tmp_path):
    import pickle, torch

    class Evil:
        def __reduce__(self):
            return (eval, ("1+1",))

    p = tmp_path / "evil.pth"
    p.write_bytes(pickle.dumps({"params": Evil()}))
    with pytest.raises(Exception):
        neural._load_state(p)  # weights_only=True must refuse arbitrary callables


@pytest.mark.parametrize("name", ["restormer_denoise", "nafnet_night"])
def test_denoisers_reduce_noise(name, photo):
    need(name)
    rng = np.random.default_rng(0)
    noisy = np.clip(photo + rng.normal(0, 0.08, photo.shape), 0, 1).astype(np.float32)
    out = neural.run_network(name, noisy)["image"]
    assert M.psnr(out, photo) > M.psnr(noisy, photo) + 3


@pytest.mark.parametrize("name", ["restormer_deblur", "mprnet", "nafnet_deblur", "deblurgan_v2"])
def test_deblurrers_improve_psnr_on_motion_blur(name, photo):
    need(name)
    d = deblur.simulate_degradation(photo, "linear", 11, 20, noise=0.0, seed=2)
    out = neural.run_network(name, d["blurred"])["image"]
    assert M.psnr(out, photo) > M.psnr(d["blurred"], photo)


def test_retinexnet_brightens_dark_image(photo):
    need("retinexnet")
    dark = (photo * 0.15).astype(np.float32)
    out = neural.run_network("retinexnet", dark)["image"]
    assert luminance(out).mean() > luminance(dark).mean() * 2


def test_ahdrnet_tracks_ground_truth_radiance():
    need("ahdrnet")
    b = samples.hdr_bracket("astronaut", evs=(-3, 0, 3), seed=1)
    y = luminance(neural.run_ahdr(b["frames"], [-3, 0, 3])["radiance"])
    gt = luminance(b["radiance"])
    assert np.corrcoef(np.log2(y + 1e-6).ravel(), np.log2(gt + 1e-6).ravel())[0, 1] > 0.85
    mid = (gt > 0.0073) & (gt < 0.114)  # well-exposed region: within ~1 stop after global scale
    s = np.median(gt) / np.median(y)
    assert np.abs(np.log2(y[mid] * s) - np.log2(gt[mid])).mean() < 1.0


def test_ahdrnet_rejects_wrong_frame_count():
    need("ahdrnet")
    with pytest.raises(ValueError):
        neural.run_ahdr([np.zeros((64, 64, 3), np.float32)] * 2, [0, 1])


def test_hdr_process_with_ahdrnet_method():
    need("ahdrnet")
    b = samples.hdr_bracket("astronaut", evs=(-3, 0, 3), seed=2)
    r = hdr.process(b["frames"], {"method": "ahdrnet"}, gt_radiance=b["radiance"])
    assert r["metrics"]["radiance_log2_rmse_stops"] < 3 and "AHDRNet" in r["metrics"]["radiance_source"]


def test_pyiqa_metrics_are_real_or_explicitly_unavailable(photo):
    r = M.no_reference(photo)
    for k in ("niqe", "brisque"):
        assert r[k]["available"] is True and np.isfinite(r[k]["value"]) or r[k]["available"] is False and r[k]["reason"]


@pytest.mark.parametrize("pattern", ["RGGB", "BGGR"])
def test_pynet_end_to_end_isp_is_structurally_faithful(pattern):
    need("pynet")
    from nil import isp

    img = samples.get_sample("astronaut", 256)
    sim = isp.simulate_raw(img, pattern, iso=400, seed=1)
    r = isp.process(sim["raw"], {"model": "pynet", "pattern": pattern}, meta=sim["meta"])
    assert r["image"].shape == sim["reference"].shape and np.isfinite(r["image"]).all()
    assert "PyNET" in " ".join(r["diagnostics"]["algorithms"])
    # out of domain (Huawei P20 sensor) so colour will differ, but the structure must match the scene
    assert M.ssim(r["image"], sim["reference"]) > 0.5


def test_hdrnet_style_reproduces_its_teacher_on_held_out_photos():
    need("hdrnet")
    from nil import hdr

    for name in ("astronaut", "coffee"):
        raw = samples.synth_radiance(samples.get_sample(name, 320), 10, 5)
        teacher = hdr.apply_tonemap(neural.hdrnet_prepare(raw), "durand")
        out = neural.run_hdrnet(raw)["image"]
        assert out.shape == teacher.shape and M.psnr(out, teacher) > 24 and M.ssim(out, teacher) > 0.9


def test_hdr_process_with_hdrnet_method_reports_radiance_metrics():
    need("hdrnet")
    b = samples.hdr_bracket("astronaut", evs=(-3, 0, 3), seed=2)
    r = hdr.process(b["frames"], {"method": "hdrnet"}, gt_radiance=b["radiance"])
    assert r["metrics"]["radiance_log2_rmse_stops"] < 1.0 and "HDRNet" in " ".join(r["diagnostics"]["algorithms"])


def test_deepisp_style_beats_bilinear_demosaic_on_held_out_photo():
    need("deepisp")
    from nil import isp

    img = samples.get_sample("astronaut", 256)
    sim = isp.simulate_raw(img, "RGGB", iso=800, seed=4)
    base = {"pattern": "RGGB", "black_level": 64, "white_level": 1023, "wb_mode": "manual", "wb_gains": sim["meta"]["wb_gains_true"], "tone": "clip", "sharpen": 0, "sensor_nr": 0.0,
            "exposure": -sim["meta"]["exposure_ev"], "lens_shading": 0.0, "ca_correct": False, "dpc": False}
    ref = sim["reference"]
    classical = isp.process(sim["raw"], {**base, "demosaic": "bilinear"}, meta=sim["meta"])["image"]
    deep = isp.process(sim["raw"], {**base, "model": "deepisp"}, meta=sim["meta"])["image"]
    assert M.psnr(deep, ref) > M.psnr(classical, ref)


@pytest.mark.parametrize("name,min_gain_db", [("nafnet_deblur", 5.0), ("restormer_deblur", 5.0), ("mprnet", 5.0), ("deblurgan_v2", 2.0)])
def test_gopro_trained_deblurrers_recover_real_blur(name, min_gain_db):
    """Regression for fp16-on-MPS collapsing NAFNet-GoPro to an identity map: require a large gain on REAL GoPro frames."""
    import cv2
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "data" / "GoPro" / "test" / "GOPR0868_11_00"
    if not (root / "blur" / "000040.png").exists():
        pytest.skip("GoPro subset not installed")
    need(name)
    ld = lambda p: cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB).astype(np.float32)[:512, :640] / 255
    b, s = ld(root / "blur" / "000040.png"), ld(root / "sharp" / "000040.png")
    out = np.clip(neural.run_network(name, b)["image"], 0, 1)
    assert M.psnr(out, s) - M.psnr(b, s) > min_gain_db
