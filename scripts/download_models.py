#!/usr/bin/env python
"""Download pretrained weights into ./models and VERIFY them by loading into the matching architecture (strict).

Licences are shown before download; nothing is fetched without --accept-license. Weights are never bundled with this repo.

  python scripts/download_models.py --list
  python scripts/download_models.py --fetch zero_dce_pp --accept-license
  python scripts/download_models.py --fetch nafnet_night --accept-license   (hash-pinned mirror; --url overrides)
  python scripts/download_models.py --warm            # pre-fetch torchvision RAFT + LPIPS AlexNet backbones (BSD-3)
"""
import argparse
import sys
import shutil
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SOURCES = {
    "zero_dce_pp": dict(
        url="https://github.com/Li-Chongyi/Zero-DCE_extension/raw/main/Zero-DCE%2B%2B/snapshots_Zero_DCE%2B%2B/Epoch99.pth",
        licence="The repository has NO LICENSE file (checked via the GitHub tree API). Treat as academic/research use only; do NOT redistribute the weights.",
        home="https://github.com/Li-Chongyi/Zero-DCE_extension",
    ),
    # The official NAFNet weights live on Google Drive/Baidu. These are third-party Hugging Face mirrors of the *same* files;
    # provenance is established by SHA256 pins that two independent mirrors (nyanko7, mikestealth) publish identically.
    "nafnet_night": dict(url="https://huggingface.co/nyanko7/nafnet-models/resolve/main/NAFNet-SIDD-width32.pth",
                         sha256="89c70e808d1783b6c07911306e106aaf0d4f7f3da8c61078b99ff7f8929a26f4",
                         licence="MIT (megvii-research/NAFNet). Fetched from a third-party mirror, hash-pinned.", home="https://github.com/megvii-research/NAFNet"),
    # Official GitHub release assets (swz30/Restormer v1.0). SHA256 recorded on first download (trust-on-first-use).
    "restormer_denoise": dict(url="https://github.com/swz30/Restormer/releases/download/v1.0/real_denoising.pth",
                              sha256="4cae18bed8a291b9a5deeeab48756bbe6f61fcf7f31a4cca0969b24608601387",
                              licence="Restormer: academic / non-commercial research use only (swz30/Restormer). Do not redistribute.", home="https://github.com/swz30/Restormer"),
    "restormer_deblur": dict(url="https://github.com/swz30/Restormer/releases/download/v1.0/motion_deblurring.pth",
                             sha256="194e38fb5b607c9dc5a5b3e08e65b2e79ee2bf0ef5048e0612f6b2ff2f79da31",
                             licence="Restormer: academic / non-commercial research use only (swz30/Restormer). Do not redistribute.", home="https://github.com/swz30/Restormer"),
    # Single third-party mirror (no second source to cross-check); SHA256 equals the mirror's published LFS oid.
    "mprnet": dict(url="https://huggingface.co/AaronCIH/IR_modelzoo/resolve/main/MPRNet/model_deblurring.pth",
                   sha256="70a45be8899bc168bea8dae14be56f90b2343d7f674ee8c52d53ac51d6cb144b",
                   licence="MPRNet: Academic Public License (swz30/MPRNet), research use only.", home="https://github.com/swz30/MPRNet"),
    # Raw files from the authors' GitHub repos (no LICENSE file in either: research use, no redistribution).
    "ahdrnet": dict(url="https://raw.githubusercontent.com/qingsenyangit/AHDRNet/master/trained-model/ahdr_model.pt",
                    sha256="5757031b96a3dab900153909c67198f45f683a6b9ea3b1deefd2321b0267a56f",
                    licence="No LICENSE file in qingsenyangit/AHDRNet: research use only, do not redistribute.", home="https://github.com/qingsenyangit/AHDRNet"),
    "retinexnet": dict(urls={
        "retinexnet_decom.pth": ("https://raw.githubusercontent.com/aasharma90/RetinexNet_PyTorch/master/ckpts/Decom/9200.tar", "40c090e3bb884e697f6b396fe7fddade67172b30b428daa316c68a0b9247d4b5"),
        "retinexnet_relight.pth": ("https://raw.githubusercontent.com/aasharma90/RetinexNet_PyTorch/master/ckpts/Relight/9200.tar", "513ae3a0bf503b9a6ecce1a46112135aefcfeb393cf61531e18cc3356701efde")},
        licence="No LICENSE file in aasharma90/RetinexNet_PyTorch (original: MIT, TensorFlow): research use, do not redistribute.", home="https://github.com/aasharma90/RetinexNet_PyTorch"),
    # Single third-party mirror; SHA256 equals the mirror's published LFS oid. Needs `pretrainedmodels` for the backbone.
    "deblurgan_v2": dict(url="https://huggingface.co/sayed99/Image-Debluring/resolve/main/DeblurGanV2/fpn_inception.h5",
                         sha256="0ab85a0419534bca6c8bee65eff3c163313e647b4577d493d679aa31169b0eea",
                         licence="DeblurGAN-v2: BSD-3 per README, no LICENSE file detected: research use, do not redistribute.", home="https://github.com/VITA-Group/DeblurGANv2"),
    # Authors' own host (linked from the official repo). SHA256 recorded on first download (trust-on-first-use).
    "pynet": dict(url="https://download.ai-benchmark.com/s/A5wkJNztkpex8T4/download/pynet_level_0.pth",
                  sha256="0d399766ff4f61233e35831a48f6c959aab4085aead9444f9296e661d8db9965",
                  licence="PyNET: CC BY-NC-SA 4.0 (non-commercial research use only; share-alike; do not redistribute).", home="https://github.com/aiff22/pynet-pytorch"),
    "nafnet_deblur": dict(url="https://huggingface.co/nyanko7/nafnet-models/resolve/main/NAFNet-GoPro-width32.pth",
                          sha256="19394e6155d12ef6371d1d57496f87f0ec88f92bdffa27c0792690722d5d1a5c",
                          licence="MIT (megvii-research/NAFNet). Fetched from a third-party mirror, hash-pinned.", home="https://github.com/megvii-research/NAFNet"),
}


def verify(name: str, path: Path) -> str:
    import torch

    from nil import neural

    if neural.REGISTRY[name].get("files"):
        sd = {f"{pre}.{k}": v for pre, fn in neural.REGISTRY[name]["files"].items() for k, v in neural._load_state(path.parent / fn).items()}
    else:
        sd = neural._load_state(path)
    m = neural._build(name)
    res = m.load_state_dict(sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        return f"MISMATCH: {len(res.missing_keys)} missing, {len(res.unexpected_keys)} unexpected keys (e.g. {(res.missing_keys + res.unexpected_keys)[:3]})"
    return "OK (strict key match)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--fetch")
    ap.add_argument("--url")
    ap.add_argument("--accept-license", action="store_true")
    ap.add_argument("--warm", action="store_true")
    a = ap.parse_args()
    from nil import neural

    if a.list or not (a.fetch or a.warm):
        for m in neural.list_models():
            print(f"{m['id']:16s} {m['status']:12s} {m['label']}  | licence: {m['license']}")
        print("\nDownloadable sources:")
        for k, v in SOURCES.items():
            print(f"  {k}: {v['home']}\n     {v['licence']}")
        return
    if a.warm:
        import torch  # noqa
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

        raft_small(weights=Raft_Small_Weights.DEFAULT)
        import lpips

        lpips.LPIPS(net="alex", verbose=False)
        print("RAFT-small and LPIPS(alex) backbones cached.")
    if a.fetch:
        name = a.fetch
        src = SOURCES.get(name)
        if not src:
            sys.exit(f"no download source known for '{name}'. Known: {list(SOURCES)}")
        print(f"Licence: {src['licence']}\nHome: {src['home']}")
        if not a.accept_license:
            sys.exit("Re-run with --accept-license to confirm you have read the licence.")
        if src.get("urls"):
            import hashlib
            for fn, (u, want) in src["urls"].items():
                tmpf = Path(tempfile.mkdtemp()) / "dl"
                urllib.request.urlretrieve(u, tmpf)
                got = hashlib.sha256(tmpf.read_bytes()).hexdigest()
                if got != want:
                    sys.exit(f"SHA256 mismatch for {fn} (got {got}); discarded.")
                shutil.move(str(tmpf), ROOT / "models" / fn)
                print(f"  {fn}: SHA256 OK")
            print("Verification:", verify(name, ROOT / "models" / neural.REGISTRY[name]["file"]))
            return
        url = a.url or src["url"]
        if not url:
            sys.exit("No direct URL known: pass --url <direct link> or place the file manually in models/.")
        dest = ROOT / "models" / neural.REGISTRY[name]["file"]
        print(f"Downloading {url}\n  -> {dest}")
        import hashlib
        tmp = Path(tempfile.mkdtemp()) / "dl.pth"
        urllib.request.urlretrieve(url, tmp)
        want = None if a.url else src.get("sha256")
        if want:
            got = hashlib.sha256(tmp.read_bytes()).hexdigest()
            if got != want:
                sys.exit(f"SHA256 mismatch (got {got}, expected {want}); file discarded.")
            print("SHA256 matches pinned value.")
        shutil.move(str(tmp), dest)
        print("Verification:", verify(name, dest))
        if not verify(name, dest).startswith("OK"):
            print("The file was kept but the app will refuse to use it until the architecture matches.")


if __name__ == "__main__":
    main()
