#!/usr/bin/env python
"""Train the small residual U-Nets locally (MPS) on SYNTHETIC degradations of public-domain photos.

  python scripts/train_unet.py --task night|deblur|isp [--steps 1500] [--base 24]

Honest scope: only a handful of public-domain photos ship with scikit-image, and the two evaluation photos used by the app's
benchmarks (astronaut, coffee) are HELD OUT of training. These weights are a demonstration of the neural path, not a
state-of-the-art model. Training metadata is written next to the weights (models/<name>.json) and shown in the UI.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nil import deblur, isp, neural, night, samples  # noqa: E402
from nil.common import limit_size, linear_to_srgb, srgb_to_linear, torch_device, to_float  # noqa: E402

TRAIN_IMAGES = ["rocket", "cat", "retina", "hubble", "immunohistochemistry"]
HELD_OUT = ["astronaut", "coffee"]


def load_pool():
    import skimage.data as sd

    pool = []
    for n in TRAIN_IMAGES:
        fn = {"cat": "chelsea", "retina": "retina", "hubble": "hubble_deep_field", "immunohistochemistry": "immunohistochemistry", "rocket": "rocket"}[n]
        pool.append(to_float(getattr(sd, fn)()[..., :3]))
    return pool


def crop(img, rng, size, scale_range=(0.6, 1.4)):
    s = rng.uniform(*scale_range)
    im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC) if abs(s - 1) > 0.05 else img
    if min(im.shape[:2]) < size:
        im = cv2.resize(im, None, fx=size / min(im.shape[:2]) * 1.05, fy=size / min(im.shape[:2]) * 1.05)
    y, x = rng.integers(0, im.shape[0] - size + 1), rng.integers(0, im.shape[1] - size + 1)
    c = im[y : y + size, x : x + size]
    if rng.random() < 0.5:
        c = c[:, ::-1]
    return np.clip(c, 0, 1).astype(np.float32).copy()


def make_pair(task, pool, rng, size):
    clean = crop(pool[rng.integers(len(pool))], rng, size)
    seed = int(rng.integers(1 << 30))
    if task == "night":
        x = night.simulate_low_light(clean, float(rng.uniform(3, 6)), float(rng.choice([800, 1600, 3200, 6400])), seed=seed)[0]
        # the classical pipeline's exposure gain is applied first (same as at inference); the network learns the residual denoise/tone fix
        lin = srgb_to_linear(x)
        g = 2.0 ** night.estimate_exposure_ev(lin)
        return linear_to_srgb(np.clip(lin * g, 0, 1)), clean
    if task == "deblur":
        mode = rng.choice(["linear", "shake"])
        d = deblur.simulate_degradation(clean, str(mode), float(rng.uniform(5, 25)), float(rng.uniform(0, 180)), float(rng.uniform(0.3, 0.8)), float(rng.uniform(0, 0.004)), seed)
        return d["blurred"], clean
    if task in ("isp", "deepisp"):
        pat = str(rng.choice(list(isp.PATTERNS)))
        ev = float(rng.uniform(-2.0, -0.5))
        sim = isp.simulate_raw(clean, pat, float(rng.choice([200, 800, 3200])), float(rng.uniform(3000, 7500)), vignette=0.0, ca=0.0, exposure_ev=ev, seed=seed, hot_pct=0.0)
        m = isp.black_level_correct(sim["raw"], 64, 1023)
        m = isp.apply_wb(m, pat, np.asarray(sim["meta"]["wb_gains_true"]))
        rgb = isp.demosaic(np.clip(m, 0, 1), pat, "bilinear")
        # target: noise-free, fully demosaiced camera-space linear image after WB (the ISP applies CCM / tone afterwards)
        tgt = np.clip((srgb_to_linear(clean) * 2.0**ev) @ np.linalg.inv(isp.SENSOR_CCM).T, 0, 1).astype(np.float32)
        return np.sqrt(np.clip(rgb, 0, 1)).astype(np.float32), np.sqrt(tgt).astype(np.float32)
    if task == "hdrnet":  # distillation: radiance map -> the app's own Durand tone mapper
        from nil import hdr

        rad = hdr.neural.hdrnet_prepare(samples.synth_radiance(clean, float(rng.uniform(7, 13)), seed))
        return neural.hdrnet_input(rad), hdr.apply_tonemap(rad, "durand").astype(np.float32)
    raise ValueError(task)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["night", "deblur", "isp", "deepisp", "hdrnet"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--base", type=int, default=24)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--light", action="store_true", help="isp only: train the small 'light_cnn_isp' variant")
    a = ap.parse_args()
    name = {"night": "unet_night", "deblur": "unet_deblur", "isp": "light_cnn_isp" if a.light else "unet_isp", "deepisp": "deepisp", "hdrnet": "hdrnet"}[a.task]
    net = neural._build(name)
    dev = torch_device()
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    pool, rng = load_pool(), np.random.default_rng(0)
    t0, ema = time.time(), None
    for step in range(a.steps):
        xs, ys = zip(*[make_pair(a.task, pool, rng, a.size) for _ in range(a.batch)])
        x = torch.from_numpy(np.stack(xs).transpose(0, 3, 1, 2).copy()).to(dev)
        y = torch.from_numpy(np.stack(ys).transpose(0, 3, 1, 2).copy()).to(dev)
        out = net(x)
        loss = F.l1_loss(out, y) + 0.1 * (1 - F.cosine_similarity(out.flatten(1), y.flatten(1)).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if step % 100 == 0 or step == a.steps - 1:
            print(f"step {step:5d}/{a.steps} loss {ema:.4f} ({time.time() - t0:.0f}s) on {dev}")
    out_path = ROOT / "models" / neural.REGISTRY[name]["file"]
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out_path)
    out_path.with_suffix(".json").write_text(json.dumps({"task": a.task, "steps": a.steps, "final_loss_ema": ema, "train_images": TRAIN_IMAGES, "held_out": HELD_OUT, "device": str(dev),
                                                       "seconds": round(time.time() - t0), "data": "synthetic degradations of public-domain photos (skimage.data)"}, indent=1))
    print("saved", out_path)


if __name__ == "__main__":
    main()
