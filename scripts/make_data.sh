#!/usr/bin/env bash
# Training manifests and evaluation files for every task (CPU only, a few minutes per task).
#   Tetris-2D            WM-VLM's dataset (downloaded by setup.sh): training manifest and JSON eval splits
#   ImagineBench-rotation  generated here (4000 train / 400 ID / 400 OOD, generator seed 0):
#     ib_rot_cw    IB-cw, clockwise strip (k = 1)
#     ib_rot_both  IB-both, clockwise or counter-clockwise strip (k = 2)
#     ib_rot_pos1, ib_rot_pos2, ib_rot_pos4  IB-pos-k, one panel with the answer shape at one of k placements
#     ib_rot_*_fresh  fresh test sets on the same shape split (sample seed 1000), for the fresh-split reads
set -euo pipefail
source "$(dirname "$0")/../env.sh"
cd "$CODE_DIR"
W=$DATA_DIR/wmvlm

# Tetris-2D: records and images out of the released parquet, then the WM-VLM schema-v4 manifest
[ -s $W/Tetris-2D/manifest_wm_vlm_train.jsonl ] || python -m predimagine.data.to_wmvlm_manifest \
  --split_json $W/Tetris-2D/train.json --source_format tetris_2d --from_parquet $W/Tetris-2D/data/train-*.parquet
# JSON eval splits (with images on disk) for the latent-distance and hypothesis-code diagnostics
python - <<PY
import glob, os
from predimagine.data.to_wmvlm_manifest import extract_parquet
for split, name in (("Tetris-2D-ID", "eval"), ("Tetris-2D-OOD", "held_out")):
    out = os.path.join("$W", split, f"{name}.json")
    if not os.path.exists(out):
        extract_parquet(sorted(glob.glob(os.path.join("$W", split, "data", f"{name}-*.parquet"))), out)
PY

ib() { # name path k_pos [sample_seed n_train]
  local d=$DATA_DIR/$1
  [ -s $d/parquet/held_out.parquet ] && { echo "$d exists"; return; }
  python -m predimagine.data.imaginebench.rotation --out $d --path $2 --k_pos $3 ${4:+--sample_seed $4 --n_train $5}
  python -m predimagine.data.to_wmvlm_manifest --split_json $d/train.json --source_format tetris_2d --eval_splits eval held_out
}
ib ib_rot_cw cw 1
ib ib_rot_both both 1
ib ib_rot_pos1 none 1
ib ib_rot_pos2 none 2
ib ib_rot_pos4 none 4
ib ib_rot_cw_fresh cw 1 1000 8
ib ib_rot_both_fresh both 1 1000 8
ib ib_rot_pos1_fresh none 1 1000 8
ib ib_rot_pos2_fresh none 2 1000 8
ib ib_rot_pos4_fresh none 4 1000 8
echo DATA-DONE
