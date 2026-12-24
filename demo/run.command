#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
export HF_HUB_DOWNLOAD_TIMEOUT=120
if ! command -v uv >/dev/null; then
  echo "Cần uv hoặc chạy python demo/app.py --download trong môi trường đã cài đủ thư viện."
  exit 1
fi
envdir=demo/.venv
if [ ! -x "$envdir/bin/python" ]; then
  uv venv --python 3.12 "$envdir"
fi
if ! "$envdir/bin/python" -c 'import torch, chess, huggingface_hub, numpy, h5py, pyarrow, yaml, tqdm' 2>/dev/null; then
  uv pip install --python "$envdir/bin/python" 'torch>=2.6' python-chess huggingface-hub numpy h5py pyarrow pyyaml tqdm
fi
exec "$envdir/bin/python" demo/app.py --download "$@"
