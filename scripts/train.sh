#!/usr/bin/env bash
# Train one stage-1 arm of the paper (main paper, Tab. 1):  bash scripts/train.sh <arm> <task> [seed] [3b|7b]
#   arm   vel_regr       velocity regression (WM-VLM's default: one fixed noise draw, t = 0, velocity)
#         xpred_regr     x-prediction regression (PredImagine, fixed noise, rho = 1)
#         default_flow   default flow (fresh noise, uniform t, velocity)
#         repaired_flow  repaired flow (PredImagine, fresh noise, rho = 1/2, rest shifted with s = 3)
#         t0_flow        t = 0 flow (PredImagine, fresh noise, rho = 1)
#         codes<M>       M hypothesis codes, e.g. codes4
#   task  tetris2d | ib_cw | ib_both | ib_pos1 | ib_pos2 | ib_pos4
#   seed  trainer seed (default 42; the paper uses 42, 43 and 44)
# Runs stage 1 only, since producers are compared on the task's shared consumer (scripts/consumer.sh, scripts/read.sh);
# OWN=1 also trains the producer's own consumer and evaluates it (scripts/chain.sh). Step counts follow the paper:
# 200k updates at 3B on 2 GPUs, 100k at 7B on 4 GPUs, except the t = 0 flow and the hypothesis codes (100k at 3B) and
# x-prediction regression on ImagineBench (100k). STEPS=n overrides them. The run goes to $RUNS_DIR/<tag>.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
arm=${1:?arm}; task=${2:?task}; seed=${3:-42}; size=${4:-3b}
case $size in
  3b) export MODEL=Qwen/Qwen2.5-VL-3B-Instruct ;;
  7b) export MODEL=Qwen/Qwen2.5-VL-7B-Instruct ;;
  *) echo "size: 3b or 7b" >&2; exit 2 ;;
esac
case $task in
  tetris2d) export DATA_ROOT=$DATA_DIR/wmvlm/Tetris-2D ;;
  ib_cw|ib_both|ib_pos1|ib_pos2|ib_pos4)
    d=$DATA_DIR/ib_rot_${task#ib_}
    export DATA_ROOT=$d EVAL_ID=$d/parquet/eval.parquet EVAL_OOD=$d/parquet/held_out.parquet ;;
  *) echo "unknown task: $task" >&2; exit 2 ;;
esac
XP="WMVLM_FLOW_PRED=x WMVLM_FLOW_LOSS=x"
steps=""
case $arm in
  vel_regr)      env_arm="FIXED_FLOW=1" ;;
  xpred_regr)    env_arm="FIXED_FLOW=1 $XP"; if [ $task != tetris2d ]; then steps=100000; fi ;;
  default_flow)  env_arm="FIXED_FLOW=0" ;;
  repaired_flow) env_arm="FIXED_FLOW=0 $XP WMVLM_FLOW_T0_PROB=0.5 WMVLM_FLOW_T_SHIFT=3" ;;
  t0_flow)       env_arm="FIXED_FLOW=0 $XP WMVLM_FLOW_T0_PROB=1"; steps=100000 ;;
  codes*)        env_arm="FIXED_FLOW=0 $XP WMVLM_MH_CODES=${arm#codes} WMVLM_MH_WARMUP=5000"; steps=100000 ;;
  *) echo "unknown arm: $arm" >&2; exit 2 ;;
esac
steps=${STEPS:-$steps}
export TAG=${size}_${task}_${arm}_s${seed} TRAIN_SEED=$seed
[ -n "$steps" ] && export MAX_STEPS=$steps
[ -n "${OWN:-}" ] || export STAGE1_ONLY=1
echo "$TAG: $env_arm ${steps:+MAX_STEPS=$steps}"
env $env_arm bash "$CODE_DIR/scripts/chain.sh"
