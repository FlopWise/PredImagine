#!/usr/bin/env bash
# One WM-VLM run: stage 1 (producer) -> stage 2 (consumer) -> evaluation at K = 1 and 8 Euler steps, noise seeds 0 and 1.
# Uses every GPU in CUDA_VISIBLE_DEVICES (or every visible GPU); WM-VLM's launcher sets steps per epoch from their number,
# so 2 GPUs give 200k stage-1 updates at 3B (100 epochs) and 4 GPUs 100k at 7B. Settings come from the environment:
#   TAG            run name; the run goes to $RUNS_DIR/$TAG (required)
#   MODEL          base model or stage-1 checkpoint (default Qwen/Qwen2.5-VL-3B-Instruct)
#   DATA_ROOT      task directory with manifest_wm_vlm_train.jsonl (default Tetris-2D)
#   EVAL_ID, EVAL_OOD  evaluation parquets (default Tetris-2D ID / OOD)
#   FIXED_FLOW     1: one fixed noise draw (seed 0) at t = 0, i.e. regression (WM-VLM's default); 0: fresh noise
#   WMVLM_FLOW_PRED=x, WMVLM_FLOW_LOSS=x   clean-target prediction and loss (patches/wmvlm-flow-xpred.patch)
#   WMVLM_FLOW_T0_PROB=rho, WMVLM_FLOW_T_SHIFT=s   share of blocks at t = 0, time shift of the rest
#                  (patches/wmvlm-flow-t-shift.patch)
#   WMVLM_MH_CODES=M, WMVLM_MH_WARMUP=n   M hypothesis codes (patches/wmvlm-multi-hypothesis.patch)
#   TRAIN_SEED     trainer seed in both stages (default 42)
#   MAX_STEPS, SAVE_STEPS  override the launcher's epoch-based step counts (applies to the stage being trained)
#   STAGE1_ONLY=1  stop after stage 1 (producers read on a shared consumer, scripts/read.sh)
#   STAGE1_FROM=<stage-1 checkpoint>  skip stage 1 and train stage 2 from that checkpoint
#   CE_CONSUMER_SOURCE=oracle_target with STAGE2_EXTRA=--freeze-generation-branch: the shared consumer
#                  (scripts/consumer.sh); WMVLM_ORACLE_NOISE=s adds N(0, s^2) to its oracle latents
#   STAGE1_EXTRA, STAGE2_EXTRA  extra trainer arguments ("+" separates them, e.g. --gradient-accumulation-steps+2)
# Re-running resumes: finished stages are skipped, unfinished ones resume from their last checkpoint.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
nvidia-smi -L
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then DEVS=(${CUDA_VISIBLE_DEVICES//,/ }); else DEVS=($(nvidia-smi --query-gpu=index --format=csv,noheader)); fi
export WORLD_SIZE=${#DEVS[@]}
# PCIe nodes can hang in NCCL peer-to-peer init
if nvidia-smi -L | grep -qE "Ada|A6000"; then export NCCL_P2P_DISABLE=1; fi
export FIXED_FLOW=${FIXED_FLOW:-1}
MODEL=${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}
DATASET=tetris-2d  # every task uses the Tetris-2D launcher settings (4000 training examples, same schema)
export DATA_ROOT=${DATA_ROOT:-$DATA_DIR/wmvlm/Tetris-2D}
RUN_DIR=$RUNS_DIR/${TAG:?set TAG}
mkdir -p $RUN_DIR
cd $WMVLM_DIR
last_ckpt() { ls -d $1/checkpoint-* 2>/dev/null | sort -V | tail -1 || true; }
NS=(); [ -n "${TRAIN_SEED:-}" ] && NS+=(--seed $TRAIN_SEED)
STAGE1_EXTRA=${STAGE1_EXTRA:-}; STAGE1_EXTRA=${STAGE1_EXTRA//+/ }
STAGE2_EXTRA=${STAGE2_EXTRA:-}; STAGE2_EXTRA=${STAGE2_EXTRA//+/ }

# ---- stage 1
S1=$RUN_DIR/stage1; mkdir -p $S1
if [ -n "${STAGE1_FROM:-}" ] && [ ! -f $S1/DONE ]; then cp -al $STAGE1_FROM $S1/; touch $S1/DONE; fi
if [ ! -f $S1/DONE ]; then
  R=$(last_ckpt $S1); EXTRA=(); [ -n "$R" ] && EXTRA=(--resume-from-checkpoint "$R")
  bash scripts/reproduce/train_wm_vlm.sh $DATASET stage1 $S1 $MODEL $STAGE1_EXTRA "${NS[@]}" "${EXTRA[@]}" 2>&1 | tee -a $S1/train.log
  touch $S1/DONE
fi
[ -n "${STAGE1_ONLY:-}" ] && exit 0
# ---- stage 2
S2=$RUN_DIR/stage2; mkdir -p $S2
if [ ! -f $S2/DONE ]; then
  R=$(last_ckpt $S2); EXTRA=(); [ -n "$R" ] && EXTRA=(--resume-from-checkpoint "$R")
  bash scripts/reproduce/train_wm_vlm.sh $DATASET stage2 $S2 $(last_ckpt $S1) $STAGE2_EXTRA "${NS[@]}" "${EXTRA[@]}" 2>&1 | tee -a $S2/train.log
  touch $S2/DONE
fi
# ---- evaluation (own consumer)
CK=$(last_ckpt $S2)
D=$DATA_DIR/wmvlm
EVAL_ID=${EVAL_ID:-$D/Tetris-2D-ID/data/eval-00000-of-00001.parquet}
EVAL_OOD=${EVAL_OOD:-$D/Tetris-2D-OOD/data/held_out-00000-of-00001.parquet}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for K in 1 8; do
  for SEED in 0 1; do
    [ "$K" = 1 ] && [ "$SEED" = 1 ] && [ "$FIXED_FLOW" = 1 ] && continue
    out=$RUN_DIR/eval/K${K}_s${SEED}; [ -s $out/aggregated_metrics.json ] && continue; mkdir -p $out
    for ((i = 0; i < WORLD_SIZE; i++)); do
      CUDA_VISIBLE_DEVICES=${DEVS[i]} python scripts/eval/evaluate_wm_vlm_tetris.py --model $CK --output-dir $out/shard_$i \
        --parquet-split id=$EVAL_ID --parquet-split ood=$EVAL_OOD --splits id ood \
        --num-shards $WORLD_SIZE --shard-index $i --max-tokens 256 --max-latent-steps $K --flow-solver euler \
        --flow-seed $SEED --flow-noise-device cpu --flow-state-dtype bfloat16 --dtype bfloat16 \
        --device cuda:0 --attn-implementation sdpa --log-every 50 > $out.shard_$i.log 2>&1 &
    done
    wait
    python scripts/eval/aggregate_wm_vlm_tetris_shards.py --output $out/aggregated_metrics.json $out/shard_*/metrics.json
    echo "== $TAG K=$K seed=$SEED"; head -40 $out/aggregated_metrics.json
  done
done
