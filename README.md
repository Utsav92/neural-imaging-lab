# Neural Imaging Lab

A local computational-photography research workstation in **one HTML page** (`index.html`) backed by a FastAPI service.
Four projects + a research dashboard: **AI Night Mode · Smart HDR · Neural ISP · AI Motion Deblurring & Stabilization · Research & Evaluation**.
Everything runs on your Mac (Apple Silicon: PyTorch **MPS**, FP16 where supported, CPU fallback). No cloud, no paid APIs.

## Install (macOS) – one command
```bash
./install.sh        # creates .venv (Python 3.12 via uv) and installs requirements.txt
```
## Launch – one command
```bash
./run.sh            # → http://127.0.0.1:8765
```
Optional: `brew install ffmpeg` (H.264 video output; OpenCV mp4v is the fallback).
Tests: `.venv/bin/python -m pytest -q tests` (unit, integration, pretrained-model, MLX/Core ML tests; ~30 s).

## What is real, what is not (read this)
| Area | Status |
|---|---|
| Classical pipelines (night, HDR, ISP, deblur, stabilization), all metrics, benchmarking, ablation, sensitivity, history, batch, CSV/JSON export | **Implemented & tested** |
| **Pretrained networks that run** (official weights, strict key-checked, `weights_only` loading, SHA256-pinned download) | Zero-DCE++ · NAFNet-SIDD · NAFNet-GoPro · Restormer (real denoising) · Restormer (motion deblurring) · MPRNet (deblurring) · DeblurGAN-v2 (FPN-Inception) · PyNET (RAW→RGB, end-to-end ISP; Huawei-P20-trained, so out of domain on the simulated sensor) · RetinexNet (LOL) · AHDRNet (3-exposure HDR) · RAFT-small (flow) |
| Zero-reference / local | Zero-DCE (test-time, trains on the input), U-Net night / deblur / ISP and a light CNN ISP **trained locally** on synthetic degradations of 5 public-domain photos (demo-grade; they do **not** beat classical methods) |
| **Apple back-ends** | **MLX**: Zero-DCE++ re-implemented natively and run on the Apple GPU (numerically identical to a float64 PyTorch reference). **Core ML**: Zero-DCE++ converted with coremltools, ANE/GPU/CPU chosen by Core ML (max error 0.003, fp16). Other networks run on PyTorch MPS. |
| Perceptual metrics | LPIPS, NIQE, BRISQUE (via `pyiqa`) are computed. **HDR-VDP is never available** (closed MATLAB toolbox) and is reported as such. |
| **Not implemented** (listed in the UI as *unavailable*, with the reason; never emulated) | lightweight diffusion enhancement (no suitable small public model). **HDRNet-style** and **DeepISP-style** networks run but have NO public weights: they are trained locally by `scripts/train_unet.py` (about 4 minutes each, synthetic data) and are demonstration-grade. The HDRNet-style net is distilled from this app's own Durand tone mapper (27-30 dB fidelity to it on held-out photos), so it adds no new image quality; the DeepISP-style net reached 21.5 dB / SSIM 0.81 on the simulated-sensor ISP benchmark vs 21.1 dB for Malvar-He-Cutler (one simulated sensor). "Attention-based HDR fusion" *is* AHDRNet. |
| Datasets | **LOL-v2 (real captured), Test split, 100 pairs, is installed** and evaluated (see below). **GoPro (real motion blur): one test sequence, 100 pairs, 225 MB, is installed** (`GOPR0868_11_00`, 720p). SID, LOL, ELD, HDR+, Kalantari, Fairchild, Zurich, FiveK, SIDD, RealBlur, HIDE, REDS, DVD are **not installed** (6–29 GB each; licences). `scripts/download_datasets.py` lists them and fetches from a URL you give it; the dashboard says "not installed" until they exist. |
| Known weak spots | The blind multi-scale kernel estimator is experimental (mean kernel NCC 0.33; the parametric PSF search reaches 0.95 on linear blur). The ghost detector reaches recall 0.69 overall (0.83 where the reference frame is not itself clipped) and cannot see changes hidden by clipping. |

Licences: Zero-DCE++, AHDRNet and RetinexNet-PyTorch repos have **no LICENSE file** (research use only); Restormer and MPRNet are academic/non-commercial; NAFNet is MIT. **Do not redistribute the weights.** Run `python scripts/download_models.py --list` for the full licence table.

### Real-data result: GoPro test sequence GOPR0868_11_00, first 20 of 100 frame pairs, 1280x720
Input PSNR 21.84 dB. Computed by `nil.bench.dataset_eval`, no kernel needed (blind networks):

| Method | PSNR | SSIM | LPIPS |
|---|---|---|---|
| Restormer-deblur | 31.19 | 0.950 | 0.032 |
| MPRNet | 31.16 | 0.949 | 0.033 |
| NAFNet-GoPro | 30.02 | 0.937 | 0.043 |
| DeblurGAN-v2 | 26.51 | 0.871 | 0.081 |
| U-Net (local, synthetic PSFs) | 21.89 | 0.703 | 0.322 |

One sequence only, so these are below the papers' full-test-set numbers (32-33 dB) and are not comparable to them. The GoPro-trained nets win here because this is their training domain; on the synthetic-PSF benchmark below they rank differently. NAFNet-GoPro runs in fp32: in fp16 on MPS it collapsed to an identity output (21.6 dB), which an earlier version of this table wrongly reported as a result.

### Real-data result: LOL-v2 (real captured), Test split, 100 pairs, 600x400

Input PSNR before processing: 9.72 dB (mean). Computed by `nil.bench.dataset_eval`; single frame, default parameters.

| Method | PSNR dB | SSIM | LPIPS (lower better) |
|---|---|---|---|
| OpenCV baseline | 20.00 | 0.733 | 0.349 |
| Classical | 16.99 | 0.720 | 0.310 |
| Zero-DCE test-time | 15.69 | 0.675 | 0.353 |
| Zero-DCE++ (pretrained) | 18.63 | 0.690 | 0.272 |
| RetinexNet (pretrained, LOL) | 17.17 | 0.705 | 0.379 |
| U-Net (local, synthetic) | 15.49 | 0.468 | 0.486 |
| NAFNet-SIDD | 16.43 | 0.748 | 0.241 |
| Restormer-denoise | 16.39 | 0.763 | 0.261 |

Pretrained networks trained on real data lead on SSIM/LPIPS; the simple OpenCV baseline wins PSNR here because LOL targets are bright, and this app's classical pipeline is deliberately conservative. U-Net (synthetic-trained) transfers poorly.

Demonstration inputs are **simulations with known ground truth** (physical noise model, exposure bracketing from a synthetic radiance map, Bayer sensor, motion-blur PSFs) built from public-domain photos in `scikit-image`; they are labelled "SIMULATED" in the UI. Networks trained on real data (NAFNet, Restormer, MPRNet, AHDRNet, RetinexNet) are therefore *out of domain* on them, which is visible in the benchmark tables: classical methods lead on PSNR, the learned methods lead on SSIM/LPIPS.

### Fetching the pretrained weights
```bash
for m in zero_dce_pp nafnet_night nafnet_deblur restormer_denoise restormer_deblur mprnet deblurgan_v2 pynet retinexnet ahdrnet; do
  .venv/bin/python scripts/download_models.py --fetch $m --accept-license; done
```
Each download is hash-checked and key-checked; a mismatch is discarded. About 910 MB in total. PyNET is CC BY-NC-SA 4.0 (non-commercial).

## Using the app
Each tab: left = source + parameters (live processing toggle), centre = compare viewer (slider / side-by-side, wheel zoom, drag pan, hover pixel RGB + loupe, downloads PNG/16-bit PNG/TIFF/JPEG), right = metrics, histograms, execution profile. Header chips show CPU/RAM/GPU (Apple GPU utilisation from IORegistry) and backend. Process → progress bar + timings; identical requests are served from an LRU cache.
Reproducibility: every run is appended to `results/history.jsonl` with params, seeds, metrics, profile and a replay payload (↻ button in the dashboard). Export CSV/JSON from the dashboard or per result.

## Layout
```
index.html          single-page UI (5 tabs)            app.py            FastAPI routes
nil/common.py       I/O (RAW/DNG/HEIC/TIFF), tiling, profiler, cache, colour    nil/metrics.py   PSNR SSIM LPIPS ΔE00 MTF50 NR metrics …
nil/night.py hdr.py isp.py deblur.py    the four modules       nil/neural.py   model registry, architectures, single-resident manager
nil/bench.py        benchmarks / ablation / sensitivity / datasets      nil/samples.py  ground-truth simulators
scripts/            download_models.py download_datasets.py train_unet.py     tests/   pytest suite      docs/METHODOLOGY.md
```
See `docs/METHODOLOGY.md` for algorithms, noise model, metric definitions and known limitations.

## Licence of this repository

The project's own code is released under the **MIT licence** (see `LICENSE`). Third-party parts keep their own terms and are **not** relicensed by it: `nil/pynet_arch.py` is a transcription of the authors' PyTorch PyNET code and stays under CC BY-NC-SA 4.0 (non-commercial, share-alike); `static/chart.umd.min.js` is Chart.js (MIT). Model weights and datasets are **not** in this repository: each has its own research/non-commercial licence (see the model table above) and must be fetched with `scripts/download_models.py` / `scripts/download_datasets.py`. The MIT licence therefore covers the code, not the pretrained models you download for it.
