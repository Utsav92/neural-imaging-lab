#!/usr/bin/env bash
# One-command install for macOS (Apple Silicon): creates .venv with Python 3.12 via uv and installs requirements.
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null 2>&1 || { echo "Installing uv…"; curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
uv venv --python 3.12 .venv
VIRTUAL_ENV=.venv uv pip install -r requirements.txt
command -v ffmpeg >/dev/null 2>&1 || echo "NOTE: ffmpeg not found – install with 'brew install ffmpeg' for H.264 video output (OpenCV mp4v fallback is used otherwise)."
echo "Done. Launch with: ./run.sh"
