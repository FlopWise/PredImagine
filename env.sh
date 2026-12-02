# Paths shared by every script:  source env.sh
# WORK holds the Python environment, the WM-VLM checkout, data and runs (default: ./work next to this file).
CODE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export CODE_DIR
export WORK=${WORK:-$CODE_DIR/work}
export VENV=${VENV:-$WORK/venv} WMVLM_DIR=${WMVLM_DIR:-$WORK/WM-VLM}
export DATA_DIR=${DATA_DIR:-$WORK/data} RUNS_DIR=${RUNS_DIR:-$WORK/runs}
# DeepSpeed needs CUDA_HOME (CUDA 12.8, matching the torch build in requirements.txt)
export CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)")")}
export WANDB_MODE=offline TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$CODE_DIR:$WMVLM_DIR:${PYTHONPATH:-}
if [ -f "$VENV/bin/activate" ]; then source "$VENV/bin/activate"; fi
