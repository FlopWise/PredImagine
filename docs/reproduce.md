# Reproducing the paper's tables and figures

Each row gives the command that produces the number, the resources it needs, and the value the paper reports. Numbers are
ID / OOD accuracy unless stated otherwise (chance is 0.25 on the four-option tasks). Set up the environment first
(`README.md`, Setup); every command runs from the repository root after `source env.sh`.

Status of this document: the commands and their arguments are the ones the scripts implement. The values are the
paper's; a re-run has to be compared with them cell by cell, and the paper's own intervals (questions resampled 2000
times) say how far a re-run may differ before it is a different result.

## Hardware and time

| Item | Hardware | Time (measured) |
| --- | --- | --- |
| 3B stage 1 + stage 2 + evaluation | 2 H100, 80 GB | about 15 h per chain |
| 3B shared-consumer read | 1 GPU | not measured here |
| 7B stage 1 at 8 samples per update | 4 GPUs (the release launcher) | not measured here |
| Data generation, statistics, tests | CPU | minutes |

## Tables

### Release table (`tab:release`): the released WM-VLM-7B at two noise seeds

Command: `bash scripts/release_check.sh` (reads the released Tetris-2D checkpoint at K ∈ {1, 8} and noise seeds {0, 1},
with oracle and zeroed latents).

| Row | K1 (paper) | K8 (paper) |
| --- | --- | --- |
| Noise seed 0 | 0.870 / 0.736 | 0.738 / 0.620 |
| Noise seed 1 | 0.233 / 0.216 | 0.220 / 0.204 |
| Oracle latents | 0.860 / 0.884 | |
| Zeroed latents | 0.150 / 0.166 | |

### Stage-1 arms (`tab:arms`, `tab:param`): shared consumer, K1 s0, trainer seed 42

For each task, train the arm and read it on the task's shared consumer:

```bash
bash scripts/consumer.sh <task> 3b                             # after: scripts/train.sh vel_regr <task> 42
bash scripts/train.sh <arm> <task> 42 3b
bash scripts/read.sh <task> 3b_<task>_<arm>_s42 K1_s0          # the run tag as in the README example
```

Example for IB-cw with the $t=0$ flow: `bash scripts/train.sh t0_flow ib_cw 42 && bash scripts/read.sh ib_cw 3b_ib_cw_t0_flow_s42`.

| Task (shared K1 s0) | $x$-pred. regression | $t=0$ flow | Repaired flow | Velocity regression |
| --- | --- | --- | --- | --- |
| Tetris-2D | 0.578 / 0.524 | 0.542 / 0.458 | 0.537 / 0.528 | 0.562 / 0.482 |
| IB-pos1 ($k=1$) | 0.653 / 0.725 | 0.590 / 0.675 | 0.593 / 0.656 | 0.354 / 0.415 |
| IB-cw ($k=1$) | 0.768 / 0.791 | 0.628 / 0.655 | 0.698 / 0.765 | 0.721 / 0.775 |
| IB-both ($k=2$) | 0.598 / 0.642 | 0.468 / 0.518 | 0.483 / 0.550 | 0.649 / 0.672 |

IB-pos1 and IB-pos2 are read on the IB-pos4 consumer (`bash scripts/consumer.sh ib_pos4 3b`).

The paper's paired tests (exact McNemar, and the seed-paired differences with question-resampled intervals) are run with
`predimagine/eval/wmvlm_paired.py` and `predimagine/eval/seed_bootstrap.py` (see the README, step 5).

### 7B producers on their own consumers (`tab:7b`)

Stage 1 at 4 samples per update for 100k updates, or at the release launcher's 8 per update
(`STAGE1_EXTRA=--gradient-accumulation-steps+2 MAX_STEPS=50000`); stage 2 and reads with `SIZE=7b`:

```bash
bash scripts/train.sh <arm> <task> 42 7b
bash scripts/read.sh <task> <7B run tag> K1_s0 K8_s1 oracle zero
```

The run tag is the name of the run's directory under `$RUNS_DIR`.

The values are in the paper's `tab:7b`. The 7B arms are our reproduction; the release's own numbers are the reference row.

## Figures

| Figure | Command |
| --- | --- |
| Fig. 1(b) (every producer on its shared consumer, ID) | the reads of the stage-1 table above |
| Fig. 1(c) and Fig. 5 (IB-pos-$k$ placement) | `python predimagine/eval/wmvlm_pos_modes.py --data $DATA_DIR/ib_rot_pos<k>` from the WM-VLM checkout |
| Conditional gap $\Delta(t)$ (Fig. 3a) | `python predimagine/eval/wmvlm_flow_cond_gap.py --ckpt <stage-1 checkpoint> --manifest <task>/manifest_wm_vlm_train.jsonl` (regressors: `--fixed_noise_seed 0 --timesteps 0`) |
| IB-both strips and where noise draws land (supplement) | `python predimagine/eval/wmvlm_both_modes.py --read` and `--draws 16 --conds K1 K8` |
| Hypothesis codes (closest code per sample) | `python predimagine/eval/wmvlm_code_best.py --codes 0 1 2 3` |
| Majority vote over noise draws or codes | `python predimagine/eval/wmvlm_vote.py` |
| Qualitative figure (Fig. 4) | `python predimagine/eval/wmvlm_qual.py` |

Each diagnostic documents its arguments at the top of its file.

## Known differences

- Trainer seeds: the paper uses 42, 43 and 44 where a cell shows three, and one seed otherwise; single-seed differences of a
  few points should be checked with the paired tests before they are read as a result.
