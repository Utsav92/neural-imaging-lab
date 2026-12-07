#!/usr/bin/env bash
# Launch Neural Imaging Lab locally → http://127.0.0.1:8765
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "Run ./install.sh first"; exit 1; }
PYTORCH_ENABLE_MPS_FALLBACK=1 exec .venv/bin/python app.py
