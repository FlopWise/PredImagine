#!/usr/bin/env bash
# Read a producer on its task's shared consumer:  bash scripts/read.sh <task> <producer tag | self> [condition ...]
#   producer tag   a stage-1 run from scripts/train.sh (e.g. 3b_ib_cw_t0_flow_s42), or a path to any stage-1 checkpoint;
#                  its producer is grafted onto the consumer (predimagine/eval/swap_wmvlm_producer.py) once
#   self           the consumer as trained (its frozen velocity regressor; oracle reads)
#   conditions     K<k>_s<s>   k Euler steps from noise seed s (default: K1_s0 K1_s1 K8_s0 K8_s1)
#                  oracle      the consumer reads oracle latents (no producer)
#                  zero        the producer's latents (K=$K, seed $SEED) are zeroed before the consumer reads them
#                  G<w>_K<k>_s<s>  the read K<k>_s<s> with training-free t = 0 guidance z <- mu + w (z - mu)
#                              (patches/wmvlm-read-guidance.patch); needs READ_MEAN=<mu .pt> from scripts/oracle_mean.sh
#                  latdist_K<k>  distance of k-step latents to the sample's oracle latents and another sample's
# SIZE=3b|7b (default 3b); CONSUMER=<consumer tag> overrides the task's shared consumer (e.g. a noisy-latent one);
# FRESH=1 reads the fresh test set of an ImagineBench task instead; LIMIT=n reads the first n questions per split.
# Results: $RUNS_DIR/<consumer tag>/eval/<producer>/<condition>/aggregated_metrics.json, with per-question predictions
# under shard_*/ for the paired tests (predimagine/eval/wmvlm_paired.py).
set -euo pipefail
source "$(dirname "$0")/../env.sh"
task=${1:?task}; prod=${2:?producer}; shift 2
CONDS=("$@"); [ ${#CONDS[@]} = 0 ] && CONDS=(K1_s0 K1_s1 K8_s0 K8_s1)
SIZE=${SIZE:-3b}; K=${K:-1}; SEED=${SEED:-0}
D=$DATA_DIR/wmvlm
case $task in
  tetris2d) ctask=tetris2d
    EVAL_ID=$D/Tetris-2D-ID/data/eval-00000-of-00001.parquet; EVAL_OOD=$D/Tetris-2D-OOD/data/held_out-00000-of-00001.parquet
    LD_ID=$D/Tetris-2D-ID/eval.json; LD_OOD=$D/Tetris-2D-OOD/held_out.json ;;
  ib_cw|ib_both|ib_pos1|ib_pos2|ib_pos4)
    ctask=$task; if [ $task = ib_pos1 ] || [ $task = ib_pos2 ]; then ctask=ib_pos4; fi
    d=$DATA_DIR/ib_rot_${task#ib_}${FRESH:+_fresh}
    EVAL_ID=$d/parquet/eval.parquet; EVAL_OOD=$d/parquet/held_out.parquet; LD_ID=$d/eval.json; LD_OOD=$d/held_out.json ;;
  *) echo "unknown task: $task" >&2; exit 2 ;;
esac
C=$RUNS_DIR/${CONSUMER:-${SIZE}_${ctask}_consumer}
CK=$(ls -d $C/stage2/checkpoint-* | sort -V | tail -1)
if [ "$prod" = self ]; then name=self
else
  if [ -d $RUNS_DIR/$prod/stage1 ]; then P=$(ls -d $RUNS_DIR/$prod/stage1/checkpoint-* | sort -V | tail -1); name=$prod
  else P=$prod; name=$(basename $(dirname $prod))_$(basename $prod); fi
  G=$C/graft_$name
  [ -s $G/GRAFT.json ] || python $CODE_DIR/predimagine/eval/swap_wmvlm_producer.py --consumer $CK --producer $P --out $G
  CK=$G
fi
echo "checkpoint: $CK"
nvidia-smi -L
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then DEVS=(${CUDA_VISIBLE_DEVICES//,/ }); else DEVS=($(nvidia-smi --query-gpu=index --format=csv,noheader)); fi
N=${#DEVS[@]}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd $WMVLM_DIR
for c in "${CONDS[@]}"; do
  eval_py=scripts/eval/evaluate_wm_vlm_tetris.py
  data=(--parquet-split id=$EVAL_ID --parquet-split ood=$EVAL_OOD --splits id ood --max-tokens 256
        --flow-noise-device cpu --flow-state-dtype bfloat16 --log-every 50 ${LIMIT:+--limit $LIMIT})
  unset WMVLM_READ_GUIDE WMVLM_READ_MEAN
  case $c in
    oracle) args=(--oracle-latents --max-latent-steps 1 --flow-seed 0) ;;
    zero) args=(--generated-latent-ablation zero --max-latent-steps $K --flow-seed $SEED); c=zero_K${K}_s${SEED} ;;
    K*_s*) k=${c#K}; args=(--max-latent-steps ${k%_s*} --flow-seed ${c#*_s}) ;;
    G*_K*_s*) w=${c%%_K*}; k=${c#*_K}; args=(--max-latent-steps ${k%_s*} --flow-seed ${k#*_s})
      export WMVLM_READ_GUIDE=${w#G} WMVLM_READ_MEAN=${READ_MEAN:?G conditions need READ_MEAN} ;;
    latdist_K*) eval_py=scripts/eval/evaluate_wm_vlm_latent_distance.py; args=(--flow-steps ${c#latdist_K} --flow-seed 0)
      data=(--eval-json $LD_ID --held-out-json $LD_OOD --log-every 100) ;;
    *) echo "unknown condition: $c" >&2; exit 2 ;;
  esac
  out=$C/eval/$name/${FRESH:+fresh_}$c
  [ -s $out/aggregated_metrics.json ] && continue; mkdir -p $out
  for ((i = 0; i < N; i++)); do
    CUDA_VISIBLE_DEVICES=${DEVS[i]} python $eval_py --model $CK --output-dir $out/shard_$i "${data[@]}" \
      --num-shards $N --shard-index $i "${args[@]}" --flow-solver euler --dtype bfloat16 \
      --device cuda:0 --attn-implementation sdpa > $out.shard_$i.log 2>&1 &
  done
  wait
  if [[ $c == latdist_* ]]; then
    python scripts/eval/aggregate_wm_vlm_latent_distance.py --output-json $out/aggregated_metrics.json \
      --output-csv $out/aggregated_metrics.csv $out/shard_*/per_example.jsonl > /dev/null
  else
    python scripts/eval/aggregate_wm_vlm_tetris_shards.py --output $out/aggregated_metrics.json $out/shard_*/metrics.json
  fi
  echo "== $name on $(basename $C): ${FRESH:+fresh_}$c"; cat $out/aggregated_metrics.json
done
