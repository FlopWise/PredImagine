#!/usr/bin/env bash
# The released WM-VLM checkpoints at their training draw and at a fresh one (main paper, release table):
# K Euler steps in {1, 8}, noise seeds {0, 1}, plus oracle and zeroed latents. Tetris-2D and Tetris-3D.
#   bash scripts/release_check.sh        (all visible GPUs; results in $RUNS_DIR/release/<condition>)
set -euo pipefail
source "$(dirname "$0")/../env.sh"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then DEVS=(${CUDA_VISIBLE_DEVICES//,/ }); else DEVS=($(nvidia-smi --query-gpu=index --format=csv,noheader)); fi
NGPU=${#DEVS[@]}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $WMVLM_DIR
D=$DATA_DIR/wmvlm
snap() { python -c "from huggingface_hub import snapshot_download as s; print(s('yzha/$1', local_files_only=True))"; }

run() {  # run NAME MODEL "SPLITS" extra args...
  local name=$1 model=$2 splits=$3; shift 3
  local out=$RUNS_DIR/release/$name
  if [ -s $out/aggregated_metrics.json ]; then echo "skip $name"; return; fi
  mkdir -p $out
  local pargs=(); local names=()
  for s in $splits; do pargs+=(--parquet-split "${s%%=*}=${s#*=}"); names+=("${s%%=*}"); done
  for ((i = 0; i < NGPU; i++)); do
    CUDA_VISIBLE_DEVICES=${DEVS[i]} python scripts/eval/evaluate_wm_vlm_tetris.py --model "$model" \
      --output-dir $out/shard_$i "${pargs[@]}" --splits "${names[@]}" --num-shards $NGPU --shard-index $i \
      --max-tokens 256 --flow-noise-device cpu --flow-state-dtype bfloat16 --dtype bfloat16 \
      --device cuda:0 --attn-implementation sdpa --log-every 50 "$@" > $out/shard_$i.log 2>&1 &
  done
  wait
  python scripts/eval/aggregate_wm_vlm_tetris_shards.py --output $out/aggregated_metrics.json $out/shard_*/metrics.json
  echo "== $name"; cat $out/aggregated_metrics.json
}

M2=$(snap WM-VLM-Tetris-2D); M3=$(snap WM-VLM-Tetris-3D)
S2="id=$D/Tetris-2D-ID/data/eval-00000-of-00001.parquet ood=$D/Tetris-2D-OOD/data/held_out-00000-of-00001.parquet"
S3="scid=$D/Tetris-3D-SC-ID/data/eval-00000-of-00001.parquet cid=$D/Tetris-3D-C-ID/data/eval-00000-of-00001.parquet ood=$(ls $D/Tetris-3D-OOD/data/*.parquet | head -1)"

for K in 1 8; do for s in 0 1; do
  run 2d_K${K}_s$s $M2 "$S2" --max-latent-steps $K --flow-solver euler --flow-seed $s
  run 3d_K${K}_s$s $M3 "$S3" --max-latent-steps $K --flow-solver euler --flow-seed $s
done; done
run 2d_oracle  $M2 "$S2" --max-latent-steps 1 --flow-solver euler --oracle-latents
run 2d_zero_K1 $M2 "$S2" --max-latent-steps 1 --flow-solver euler --generated-latent-ablation zero
run 3d_oracle  $M3 "$S3" --max-latent-steps 1 --flow-solver euler --oracle-latents
