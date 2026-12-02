#!/usr/bin/env bash
# The shared consumer of a task:  bash scripts/consumer.sh <task> [3b|7b]
# Stage 2 on oracle latents (encoded from each sample's hidden intermediate image) with the producer frozen, otherwise
# WM-VLM's stage-2 recipe (15 epochs; 30k updates on 2 GPUs at 3B, 15k on 4 at 7B). Its pass uses only the original VLM
# layers on the oracle-filled block, so the frozen producer stays outside its loss. The frozen producer is the task's
# velocity regressor, trained first with:  bash scripts/train.sh vel_regr <task> 42 <size>
# IB-pos1 and IB-pos2 are read on the IB-pos4 consumer (their placements are a subset of IB-pos4's).
# NOISY=s trains on oracle latents plus N(0, s^2) instead (the noisy-latent consumers of the supplement, s = 0.5).
# Then the consumer's own reads (oracle, zeroed, plain) run as for any producer: scripts/read.sh <task> self ...
set -euo pipefail
source "$(dirname "$0")/../env.sh"
task=${1:?task}; size=${2:-3b}
case $size in
  3b) export MODEL=Qwen/Qwen2.5-VL-3B-Instruct ;;
  7b) export MODEL=Qwen/Qwen2.5-VL-7B-Instruct ;;
esac
case $task in
  tetris2d) export DATA_ROOT=$DATA_DIR/wmvlm/Tetris-2D ;;
  ib_cw|ib_both|ib_pos4)
    d=$DATA_DIR/ib_rot_${task#ib_}
    export DATA_ROOT=$d EVAL_ID=$d/parquet/eval.parquet EVAL_OOD=$d/parquet/held_out.parquet ;;
  *) echo "shared consumers exist for tetris2d, ib_cw, ib_both and ib_pos4" >&2; exit 2 ;;
esac
P=$RUNS_DIR/${size}_${task}_vel_regr_s42/stage1
[ -f $P/DONE ] || { echo "train the velocity regressor first: scripts/train.sh vel_regr $task 42 $size" >&2; exit 2; }
export STAGE1_FROM=$(ls -d $P/checkpoint-* | sort -V | tail -1)
export FIXED_FLOW=1 CE_CONSUMER_SOURCE=oracle_target STAGE2_EXTRA=--freeze-generation-branch
export TAG=${size}_${task}_consumer${NOISY:+_noisy$NOISY}
[ -n "${NOISY:-}" ] && export WMVLM_ORACLE_NOISE=$NOISY
bash "$CODE_DIR/scripts/chain.sh"
