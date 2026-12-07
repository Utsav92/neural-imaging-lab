"""Unit tests: every assertion checks a measured property against known ground truth."""
import numpy as np
import pytest

from nil import align, deblur, hdr, isp, metrics as M, night, samples, tone
from nil.common import linear_to_srgb, process_tiled, srgb_to_linear


@pytest.fixture(scope="module")
def photo():
    return samples.get_sample("coffee", 384)


# ---------------- metrics ----------------
def test_psnr_ssim_identity_and_noise(photo):
    assert M.psnr(photo, photo) == float("inf")
    assert M.ssim(photo, photo) == pytest.approx(1.0)
    noisy = np.clip(photo + np.random.default_rng(0).normal(0, 0.05, photo.shape), 0, 1).astype(np.float32)
    assert 24 < M.psnr(noisy, photo) < 29  # sigma .05 -> ~26 dB (clipping lifts it slightly)
    assert M.ssim(noisy, photo) < 0.9


def test_noise_sigma_estimator(photo):
    s = 0.03
    noisy = (photo + np.random.default_rng(1).normal(0, s, photo.shape)).astype(np.float32)
    assert M.noise_sigma(noisy) == pytest.approx(s, rel=0.25)


def test_unavailable_metrics_are_explicit(photo):
    r = M.no_reference(photo)
    for k in ("niqe", "brisque"):
        assert r[k].get("available") in (True, False)
        if not r[k]["available"]:
            assert r[k]["reason"]


def test_mtf50_ordering():
    sharp = M.mtf50(samples.slanted_edge(blur_sigma=0.3))
    soft = M.mtf50(samples.slanted_edge(blur_sigma=2.0))
    assert sharp["available"] and soft["available"]
    assert sharp["mtf50_cycles_per_pixel"] > soft["mtf50_cycles_per_pixel"] * 2
    assert soft["mtf50_cycles_per_pixel"] == pytest.approx(0.1874 / 2.0, rel=0.15)  # Gaussian MTF=exp(-2 pi^2 s^2 f^2) -> f50 = 0.1874/sigma


def test_dynamic_range_stops():
    img = np.ones((64, 64, 3), np.float32)
    img[:, :32] = 1 / 256
    assert M.dynamic_range_stops(img) == pytest.approx(8, abs=0.2)


# ---------------- tiling / colour ----------------
def test_tiling_matches_untiled(photo):
    f = lambda x: np.clip(x * 0.5 + 0.1, 0, 1)
    assert np.allclose(process_tiled(photo, f, tile=128, overlap=16), f(photo), atol=1e-5)


def test_srgb_roundtrip(photo):
    assert np.allclose(linear_to_srgb(srgb_to_linear(photo)), photo, atol=1e-3)


# ---------------- Night ----------------
def test_night_pipeline_beats_baseline_and_burst_helps(photo):
    frames = night.simulate_low_light(photo, ev_drop=5, iso=3200, n_frames=6, shake_px=1.0, seed=3)
    assert M.psnr(frames[0], photo) < 12  # genuinely dark + noisy input
    base = night.process(frames[0], {"model": "opencv_baseline"})["image"]
    single = night.process(frames[0], {"burst_frames": 1})["image"]
    burst = night.process(frames[0], {"burst_frames": 6}, burst=frames)
    assert M.psnr(single, photo) > M.psnr(base, photo)
    assert M.ssim(burst["image"], photo) > M.ssim(single, photo)
    assert burst["report"]["burst"]["frames_used"] == 6
    assert burst["report"]["detection"]["is_low_light"]


def test_shot_noise_variance_scales_with_signal():
    flat = np.full((128, 128, 3), 0.5, np.float32)
    lin = srgb_to_linear(night.simulate_low_light(flat, 4, 100, seed=0)[0])
    lo = srgb_to_linear(night.simulate_low_light(np.full((128, 128, 3), 0.2, np.float32), 4, 100, seed=0)[0])
    assert lin.std() > lo.std()  # Poisson: variance grows with mean signal (read noise tiny at ISO 100)


# ---------------- ISP ----------------
@pytest.mark.parametrize("pattern", ["RGGB", "BGGR", "GRBG", "GBRG"])
def test_isp_all_bayer_patterns_roundtrip(pattern):
    img = samples.get_sample("astronaut", 256)
    sim = isp.simulate_raw(img, pattern, noise=False, hot_pct=0, kelvin=5000, seed=1)
    out = isp.process(sim["raw"], {"pattern": pattern, "wb_mode": "manual", "wb_gains": sim["meta"]["wb_gains_true"], "lens_shading": sim["meta"]["vignette"], "exposure": 1.5,
                                    "tone": "clip", "sharpen": 0, "sensor_nr": 0, "dpc": False}, meta=sim["meta"])
    assert M.psnr(out["image"], sim["reference"]) > 26  # limit set by demosaicing + CA resampling, not by the pipeline orientation
    assert out["diagnostics"]["wb_angular_error_deg"] < 0.01


def test_malvar_beats_bilinear():
    img = samples.get_sample("astronaut", 256)
    sim = isp.simulate_raw(img, "RGGB", noise=False, hot_pct=0, vignette=0, ca=0, exposure_ev=0)
    m = isp.black_level_correct(sim["raw"], 64, 1023)
    ref = srgb_to_linear(sim["reference"]) @ np.linalg.inv(isp.SENSOR_CCM).T * (np.linalg.inv(isp.SENSOR_CCM) @ isp.kelvin_rgb(4500) / (np.linalg.inv(isp.SENSOR_CCM) @ isp.kelvin_rgb(4500))[1])
    pb = M.psnr(np.clip(isp.demosaic(m, "RGGB", "bilinear"), 0, 1), np.clip(ref, 0, 1))
    pm = M.psnr(np.clip(isp.demosaic(m, "RGGB", "malvar"), 0, 1), np.clip(ref, 0, 1))
    assert pm > pb + 1.5


def test_dpc_removes_hot_pixels():
    img = samples.get_sample("coffee", 192)
    sim = isp.simulate_raw(img, "RGGB", noise=False, hot_pct=0.3)
    m = isp.black_level_correct(sim["raw"], 64, 1023)
    fixed, n = isp.defective_pixel_correct(m, "RGGB", 0.08)
    clean = isp.black_level_correct(isp.simulate_raw(img, "RGGB", noise=False, hot_pct=0)["raw"], 64, 1023)
    assert n > 0 and np.abs(fixed - clean).mean() < np.abs(m - clean).mean() * 0.4


def test_ca_estimator_recovers_injected_aberration():
    img = samples.get_sample("astronaut", 384)
    sim = isp.simulate_raw(img, "RGGB", noise=False, hot_pct=0, vignette=0, ca=0.002, exposure_ev=0)
    out = isp.process(sim["raw"], {"wb_mode": "manual", "wb_gains": sim["meta"]["wb_gains_true"], "tone": "clip", "sensor_nr": 0, "sharpen": 0, "dpc": False}, meta=sim["meta"])
    assert out["diagnostics"]["ca_scale"]["red"] == pytest.approx(-0.002, abs=0.001)
    assert out["diagnostics"]["ca_scale"]["blue"] == pytest.approx(0.002, abs=0.001)


def test_colorchecker_calibrated_pipeline_is_accurate():
    chart, centers = samples.colorchecker_chart()
    sim = isp.simulate_raw(chart, "RGGB", iso=200, kelvin=3500, vignette=0, ca=0, hot_pct=0, exposure_ev=-1)
    out = isp.process(sim["raw"], {"wb_mode": "manual", "wb_gains": sim["meta"]["wb_gains_true"], "exposure": 1.0, "tone": "clip", "sharpen": 0, "ca_correct": False, "sensor_nr": 0.2}, meta=sim["meta"])
    assert isp.colorchecker_evaluate(out["image"], centers)["mean"] < 1.0
    bad = isp.process(sim["raw"], {"wb_mode": "manual", "wb_gains": [1, 1, 1], "exposure": 1.0, "tone": "clip", "sharpen": 0, "ca_correct": False}, meta=sim["meta"])
    assert isp.colorchecker_evaluate(bad["image"], centers)["mean"] > 4


# ---------------- HDR ----------------
def test_ev_estimation():
    b = samples.hdr_bracket("astronaut", evs=(-2, 0, 2), seed=1)
    ev = hdr.estimate_evs(b["frames"])
    assert ev == pytest.approx([-2, 0, 2], abs=0.35)


def test_hdr_recovers_dynamic_range_and_radiance():
    b = samples.hdr_bracket("astronaut", evs=(-3, 0, 3), seed=2)
    r = hdr.process(b["frames"], {"method": "debevec"}, gt_radiance=b["radiance"])
    m = r["metrics"]
    assert m["dynamic_range_stops"] > m["input_dynamic_range_stops_max_single_frame"]
    assert m["radiance_log2_rmse_stops"] < 1.0
    assert r["metrics"]["hdr_vdp"]["available"] is False


def test_ghost_suppression_reduces_error():
    b = samples.hdr_bracket("astronaut", evs=(-3, 0, 3), ghost=True, seed=3)
    e0 = hdr.process(b["frames"], {"ghost_suppression": 0}, gt_radiance=b["radiance"], gt_ghost=b["ghost_mask"])["metrics"]["ghosting_error_stops"]
    e1 = hdr.process(b["frames"], {"ghost_suppression": 0.9}, gt_radiance=b["radiance"], gt_ghost=b["ghost_mask"])["metrics"]["ghosting_error_stops"]
    assert e1 < e0


def test_mertens_has_no_fake_radiance_metrics():
    b = samples.hdr_bracket("astronaut", evs=(-3, 0, 3), seed=2)
    r = hdr.process(b["frames"], {"method": "mertens"}, gt_radiance=b["radiance"])
    assert r["metrics"].get("radiance_log2_rmse_stops") is None


# ---------------- Deblur ----------------
def test_motion_psf_normalised_and_oriented():
    k = deblur.motion_psf(15, 0)
    assert k.sum() == pytest.approx(1)
    yy, xx = np.indices(k.shape)
    assert np.ptp(np.nonzero(k > 1e-4)[1]) > np.ptp(np.nonzero(k > 1e-4)[0]) * 3  # horizontal


def test_blur_detection_finds_direction():
    sharp = samples.get_sample("coffee", 384)
    d = deblur.simulate_degradation(sharp, "linear", 15, 30, noise=0.001)
    det = deblur.detect_blur(d["blurred"])
    assert det["likely_motion_blur"]
    assert min(abs(det["blur_angle_deg"] - 30), 180 - abs(det["blur_angle_deg"] - 30)) < 12


def test_rl_improves_psnr_and_recovers_kernel():
    sharp = samples.get_sample("coffee", 384)
    d = deblur.simulate_degradation(sharp, "linear", 15, 30, noise=0.002, seed=1)
    r = deblur.process(d["blurred"], {"algorithm": "rl", "strength": 0.85}, sharp=sharp, true_psf=d["psf"])
    assert M.psnr(r["image"], sharp) > M.psnr(d["blurred"], sharp) + 2
    assert r["metrics"]["kernel_similarity_ncc"] > 0.8


def test_wiener_reduces_error_and_tiny_nsr_is_unstable():
    sharp = samples.get_sample("coffee", 256)[..., 1]
    k = deblur.motion_psf(9, 10)
    b = deblur._conv(sharp, k)
    err = lambda x: np.abs(x - sharp)[20:-20, 20:-20].mean()
    assert err(deblur.wiener_deconv(b, k, 1e-2)) < err(b) * 0.7
    assert err(deblur.wiener_deconv(b, k, 1e-6)) > err(deblur.wiener_deconv(b, k, 1e-2))  # ill-conditioned PSF zeros amplify boundary error


def test_stabilisation_reduces_jitter():
    v = samples.shaky_video("rocket", 30, (320, 220), 10, 0)
    r = deblur.stabilize(v["frames"], 1.0, 15)
    assert r["metrics"]["jitter_reduction_pct"] > 40


def test_flow_recovers_translation(photo):
    shifted = np.roll(photo, (3, 5), (0, 1))
    f = align.dense_flow(photo, shifted, "dis")
    assert np.median(f[50:-50, 50:-50, 0]) == pytest.approx(5, abs=1.0)
    assert np.median(f[50:-50, 50:-50, 1]) == pytest.approx(3, abs=1.0)


# ---------------- tone ----------------
def test_tone_ops_ranges(photo):
    lin = srgb_to_linear(photo) * 4
    for out in (tone.reinhard(lin), tone.drago(lin), tone.filmic(lin), linear_to_srgb(np.clip(tone.local_tonemap(lin), 0, 1))):
        assert out.min() >= 0 and out.max() <= 1.0 + 1e-6 and np.isfinite(out).all()


def test_ghost_detector_recall_against_exact_inconsistency_mask():
    """Ground truth = pixels whose scene radiance really differs from the reference by > 0.45 stops (not just disc positions)."""
    rec, prec = [], []
    for photo, seed in (("astronaut", 1), ("coffee", 2), ("rocket", 3)):
        b = samples.hdr_bracket(photo, evs=(-3, 0, 3), ghost=True, seed=seed)
        fr = b["frames"]
        lins = [hdr.linearize(f, None) for f in fr]
        m = hdr.detect_ghosts(lins, fr, hdr.estimate_evs(fr), 1)["mask"]
        gt = b["ghost_inconsistent"]
        zr = fr[1] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        reliable = gt & (zr > 0.12) & (zr < 0.92)  # nothing can be inferred where the reference itself is clipped
        rec.append((reliable & m).sum() / reliable.sum())
        prec.append((gt & m).sum() / m.sum())
    assert np.mean(rec) > 0.7 and np.min(rec) > 0.5
    assert np.mean(prec) > 0.5  # includes the intentional 11 px blending margin around the mask
