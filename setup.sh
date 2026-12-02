#!/usr/bin/env bash
# One-off setup (downloads and installs only, no GPU compute):
#   1. Python 3.11 environment from requirements.txt
#   2. WM-VLM's public code at the commit we used, with the patches in patches/ applied in order
#   3. Qwen2.5-VL base models, the released WM-VLM checkpoints and the Tetris datasets from the Hugging Face Hub
#
#   WMVLM_REPO=<WM-VLM git repository>  TORCH_INDEX=<PyTorch CUDA 12.8 wheel index>  bash setup.sh
#
# WMVLM_REPO is the official WM-VLM release cited in the paper (a local clone works too). TORCH_INDEX is PyTorch's
# cu128 wheel index, needed for torch==2.8.0+cu128.
set -euo pipefail
source "$(dirname "$0")/env.sh"
WMVLM_COMMIT=4fe16f2
mkdir -p "$DATA_DIR" "$RUNS_DIR"

if [ ! -x "$VENV/bin/python" ]; then
  if command -v uv >/dev/null; then uv venv -q --python 3.11 "$VENV"; else python3.11 -m venv "$VENV"; fi
fi
source "$VENV/bin/activate"
if command -v uv >/dev/null; then PIP=(uv pip install -q --index-strategy unsafe-best-match); else PIP=(pip install -q); fi
"${PIP[@]}" --extra-index-url "${TORCH_INDEX:?set TORCH_INDEX to the PyTorch cu128 wheel index}" -r "$CODE_DIR/requirements.txt"
python -c "import torch, transformers, trl, deepspeed; print('torch', torch.__version__, 'transformers', transformers.__version__)"

if [ ! -d "$WMVLM_DIR/.git" ]; then git clone -q "${WMVLM_REPO:?set WMVLM_REPO to the WM-VLM git repository}" "$WMVLM_DIR"; fi
git -C "$WMVLM_DIR" checkout -q "$WMVLM_COMMIT"
for p in wmvlm-resume-audit wmvlm-flow-t-shift wmvlm-flow-xpred wmvlm-multi-hypothesis wmvlm-mh-flow-mix \
         wmvlm-oracle-noise wmvlm-read-guidance; do
  if git -C "$WMVLM_DIR" apply --check "$CODE_DIR/patches/$p.patch" 2>/dev/null; then
    git -C "$WMVLM_DIR" apply "$CODE_DIR/patches/$p.patch"; echo "applied $p"
  else
    git -C "$WMVLM_DIR" apply --reverse --check "$CODE_DIR/patches/$p.patch" && echo "already applied $p"
  fi
done

for m in Qwen/Qwen2.5-VL-3B-Instruct Qwen/Qwen2.5-VL-7B-Instruct yzha/WM-VLM-Tetris-2D yzha/WM-VLM-Tetris-3D; do
  hf download "$m" >/dev/null
done
for name in Tetris-2D Tetris-2D-ID Tetris-2D-OOD Tetris-3D-SC-ID Tetris-3D-C-ID Tetris-3D-OOD; do
  hf download "yzha/$name" --repo-type dataset --local-dir "$DATA_DIR/wmvlm/$name" >/dev/null
done
echo SETUP-DONE
