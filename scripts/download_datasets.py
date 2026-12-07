#!/usr/bin/env python
"""Dataset helper. Most research datasets are hosted on Google Drive / institutional servers behind licence terms,
so this tool does NOT guess mirrors. It (a) lists datasets, licences and the folder layout the app expects,
(b) checks what is installed under ./data, (c) downloads from a URL YOU provide after you accept the licence,
(d) can extract an archive into the right folder.

  python scripts/download_datasets.py --list
  python scripts/download_datasets.py --check
  python scripts/download_datasets.py --fetch LOL --url https://…/LOLdataset.zip --accept-license
"""
import argparse
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nil import bench  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--fetch")
    ap.add_argument("--url")
    ap.add_argument("--accept-license", action="store_true")
    a = ap.parse_args()
    if a.fetch:
        d = bench.DATASETS.get(a.fetch)
        if not d:
            sys.exit(f"unknown dataset; choose from {list(bench.DATASETS)}")
        print(f"{a.fetch}: licence = {d['license']}\n  page: {d['url']}\n  expected layout: {d['layout']}")
        if not (a.url and a.accept_license):
            sys.exit("Provide --url <direct archive link> and --accept-license after reading the dataset terms.")
        dest = ROOT / "data" / a.fetch
        dest.mkdir(parents=True, exist_ok=True)
        arch = dest / Path(a.url.split("?")[0]).name
        urllib.request.urlretrieve(a.url, arch)
        if zipfile.is_zipfile(arch):
            zipfile.ZipFile(arch).extractall(dest)
        elif tarfile.is_tarfile(arch):
            tarfile.open(arch).extractall(dest, filter="data")
        print("Extracted to", dest)
        return
    for s in bench.dataset_status():
        flag = "installed" if s["installed"] else "missing  "
        print(f"[{flag}] {s['name']:16s} projects={','.join(s['projects']):12s} licence={s['license']}\n             {s['url']}\n             layout: {s['layout']}")


if __name__ == "__main__":
    main()
