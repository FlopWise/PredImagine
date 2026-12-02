# PredImagine: Latent Visual Imagination by Clean-Target Prediction, and What Flow Matching Adds

Project page: https://flopwise.github.io/PredImagine/

Code for the paper of the same name. PredImagine changes only the stage-1 training of WM-VLM's producer, so the code is a
set of patches to WM-VLM's public release plus our task generator, launch scripts and evaluation tools.

## At a glance

- **Failure 1.** The released WM-VLM-7B producer acts as a fixed-noise regressor: on Tetris-2D its one-step accuracy falls
  from 0.870 at noise seed 0 to 0.233 at seed 1 (near chance, 0.25). Table `tab:release` in the paper.
- **Failure 2.** A default rectified flow largely ignores the question; its output barely depends on it (conditional gap
  figure in the paper).
- **PredImagine.** Trains the producer to predict the clean intermediate state with a share of training at t = 0. The
  flow variant keeps its accuracy under every noise draw we tested; the regression variant does not.

## Quick start

These commands need only CPU and Python 3.11 (the data generator and the evaluation tools; no GPU or WM-VLM checkout).

```bash
git clone <this repository> && cd PredImagine
python3 -m venv .venv && . .venv/bin/activate && pip install pytest
python -m pytest -q
```

## Contents

| Path | What |
| --- | --- |
| `patches/` | Patches to WM-VLM (commit `4fe16f2`), applied in order by `setup.sh` |
| `predimagine/data/imaginebench/rotation.py` | ImagineBench-rotation generator (IB-cw, IB-both, IB-pos-k) |
| `predimagine/data/to_wmvlm_manifest.py` | Training manifests and evaluation parquets in WM-VLM's format |
| `predimagine/eval/` | Producer grafting, paired tests and the diagnostics of the paper |
| `scripts/` | Data, training, shared consumers, reads and the release check |
| `env.sh`, `setup.sh`, `requirements.txt` | Paths, one-off setup, pinned Python packages |
| `docs/reproduce.md` | Each paper table and figure: the command, the hardware and the expected numbers |
| `tests/` | CPU tests: the patches, the scripts and the documentation refer to each other consistently |

The patches, each switched on by an environment variable (unset leaves WM-VLM unchanged):

| Patch | Variable | Effect |
| --- | --- | --- |
| `wmvlm-flow-xpred` | `WMVLM_FLOW_PRED=x`, `WMVLM_FLOW_LOSS=x` | clean-target prediction, $\hat v=(\hat x-z_t)/(1-t)$ with $1-t$ clipped at 0.05, loss on $\hat x$ |
| `wmvlm-flow-t-shift` | `WMVLM_FLOW_T0_PROB=ρ`, `WMVLM_FLOW_T_SHIFT=s` | share ρ of blocks at $t=0$; time shift $s$ for the rest |
| `wmvlm-multi-hypothesis` | `WMVLM_MH_CODES=M`, `WMVLM_MH_WARMUP`, `WMVLM_MH_EXPLORE`, `WMVLM_MH_FRESH` | $M$ hypothesis codes, only the closest trained (a random one 10% of the time); `WMVLM_MH_FRESH=1` draws $M$ new noises every step instead (conditional IMLE, a control in the paper) |
| `wmvlm-mh-flow-mix` | `WMVLM_MH_FLOW=p` | a share $p$ of plain flow steps beside the codes |
| `wmvlm-oracle-noise` | `WMVLM_ORACLE_NOISE=s` | consumer trained on oracle latents plus $\mathcal N(0,s^2)$ |
| `wmvlm-read-guidance` | `WMVLM_READ_GUIDE=w`, `WMVLM_READ_MEAN` | training-free $t=0$ guidance at read time, $z\leftarrow\mu+w(z-\mu)$ |
| `wmvlm-resume-audit` | none | lets WM-VLM's resume check accept the checkpoint key layout of transformers ≥ 4.52 |

## Setup

Linux with NVIDIA GPUs (80 GB; a 3B chain of stage 1, stage 2 and evaluation takes about 15 h on two H100s), CUDA 12.8
and Python 3.11. `uv` is used if present, otherwise `venv` and `pip`.

```bash
export WORK=/path/with/space          # environment, WM-VLM checkout, data and runs (default: ./work)
WMVLM_REPO=<WM-VLM git repository> TORCH_INDEX=<PyTorch cu128 wheel index> bash setup.sh
bash scripts/make_data.sh             # Tetris-2D manifests and the ImagineBench-rotation tasks (CPU)
```

`setup.sh` clones WM-VLM's official release (cited in the paper), checks out commit `4fe16f2`, applies the patches,
installs `requirements.txt`, and downloads Qwen2.5-VL-3B/7B-Instruct, the released WM-VLM checkpoints and the Tetris
datasets from the Hugging Face Hub. All scripts read their paths from `env.sh`; run them on a node whose GPUs are
listed in `CUDA_VISIBLE_DEVICES` (they use every listed GPU).

## Reproducing the paper

The commands, the hardware and the expected numbers of every table and figure are in [`docs/reproduce.md`](docs/reproduce.md).
The short version:

**1. The release at a fresh draw** (release table): `bash scripts/release_check.sh` reads the released Tetris-2D and
Tetris-3D checkpoints at K ∈ {1, 8} Euler steps and noise seeds {0, 1}, and with oracle and zeroed latents.

**2. Stage-1 arms** (main paper, Tab. 1): `bash scripts/train.sh <arm> <task> [seed] [3b|7b]` trains one producer.

| Arm | `<arm>` | Settings |
| --- | --- | --- |
| Velocity regression (WM-VLM default) | `vel_regr` | `FIXED_FLOW=1` |
| $x$-pred. regression (PredImagine) | `xpred_regr` | `FIXED_FLOW=1 WMVLM_FLOW_PRED=x WMVLM_FLOW_LOSS=x` |
| Default flow | `default_flow` | `FIXED_FLOW=0` |
| Repaired flow (PredImagine) | `repaired_flow` | `FIXED_FLOW=0`, $x$-prediction, `WMVLM_FLOW_T0_PROB=0.5 WMVLM_FLOW_T_SHIFT=3` |
| $t=0$ flow (PredImagine) | `t0_flow` | `FIXED_FLOW=0`, $x$-prediction, `WMVLM_FLOW_T0_PROB=1` |
| Hypothesis codes | `codes<M>` | `FIXED_FLOW=0`, $x$-prediction, `WMVLM_MH_CODES=M WMVLM_MH_WARMUP=5000` |

Tasks: `tetris2d`, `ib_cw`, `ib_both`, `ib_pos1`, `ib_pos2`, `ib_pos4`. Trainer seeds in the paper: 42, 43, 44. 3B runs
use 2 GPUs and 7B runs 4 (WM-VLM's launcher sets the steps per epoch from the GPU count). Step counts follow the paper
and can be overridden with `STEPS=n`. `OWN=1` also trains and evaluates the producer's own consumer. Other settings in
the supplement go through `scripts/chain.sh` directly (documented at its top), e.g. 4 latent tokens with
`VISUAL_TOKENS=4`, or 7B at the release launcher's 8 samples per update with
`STAGE1_EXTRA=--gradient-accumulation-steps+2 MAX_STEPS=50000`.

**3. Shared consumers**: `bash scripts/consumer.sh <task> [3b|7b]` after `scripts/train.sh vel_regr <task> 42`, for
`tetris2d`, `ib_cw`, `ib_both` and `ib_pos4` (IB-pos1 and IB-pos2 are read on the IB-pos4 consumer). `NOISY=0.5`
trains the noisy-latent consumer of the supplement.

**4. Reads** (Fig. 1b, the result tables): `bash scripts/read.sh <task> <producer tag> [conditions]` grafts the
producer onto the task's shared consumer and reads it at `K1_s0 K1_s1 K8_s0 K8_s1` (K1 s0 is every regressor's training
draw, K8 s1 a fresh draw). Further conditions: `oracle`, `zero`, `G<w>_K<k>_s<s>` (guided read),
`latdist_K<k>`; `FRESH=1` reads the fresh ImagineBench test sets; `SIZE=7b` the 7B consumer. Example:

```bash
bash scripts/train.sh t0_flow ib_cw 42 && bash scripts/read.sh ib_cw 3b_ib_cw_t0_flow_s42
bash scripts/read.sh ib_cw self oracle               # the consumer on oracle latents
```

Each read writes `aggregated_metrics.json` with the ID and OOD accuracy and the number of questions.

**5. Statistics.** Exact McNemar tests and accuracy differences between two reads of the same questions:

```bash
source env.sh
R=$RUNS_DIR/3b_ib_cw_consumer/eval
python -m predimagine.eval.wmvlm_paired --eval_dir $R --base 3b_ib_cw_t0_flow_s42/K1_s0 \
  --conds 3b_ib_cw_xpred_regr_s42/K1_s0 --out paired.json
```

Seed-paired differences with intervals that resample questions (2000 draws):
`python -m predimagine.eval.seed_bootstrap --pair <A seed 42 read> <B seed 42 read> --pair ...`.

**6. Diagnostics.** Each tool documents its arguments at the top of the file; `--ckpt` is a stage-1 checkpoint
(conditional gap) or a consumer with a grafted producer, `$RUNS_DIR/<consumer>/graft_<producer>` (the others).

| Paper item | Tool |
| --- | --- |
| Conditional gap $\Delta$ | `predimagine/eval/wmvlm_flow_cond_gap.py --ckpt <stage-1 checkpoint> --manifest <task>/manifest_wm_vlm_train.jsonl` (regressors: `--fixed_noise_seed 0 --timesteps 0`) |
| Placement diagnostic (IB-pos-k) | `predimagine/eval/wmvlm_pos_modes.py --data $DATA_DIR/ib_rot_pos<k>` |
| IB-both: reads of each strip and their mean; where noise draws land | `predimagine/eval/wmvlm_both_modes.py --read` / `--draws 16 --conds K1 K8` |
| Hypothesis codes: closest code per sample | `predimagine/eval/wmvlm_code_best.py --codes 0 1 2 3` |
| Guided read: mean oracle latent $\mu$ | `predimagine/eval/wmvlm_oracle_mean.py`, then `READ_MEAN=<mu.pt> scripts/read.sh ... G<w>_K1_s0` |
| Majority vote over noise draws or codes | `predimagine/eval/wmvlm_vote.py` |
| Qualitative figure | `predimagine/eval/wmvlm_qual.py` |

Run the tools from the WM-VLM checkout with the environment of `env.sh`, e.g.
`cd $WMVLM_DIR && python $CODE_DIR/predimagine/eval/wmvlm_pos_modes.py --ckpt ... --data ... --out ...`.

## Notes

- Runs, grafts and reads go to `$RUNS_DIR`; a 3B checkpoint is about 8 GB without optimizer state.
- Re-running a script resumes it: finished stages and reads are skipped, unfinished stages resume from their last
  checkpoint.
- `rotation.py` is deterministic for a given `--seed` (shape split and training/test samples) and `--sample_seed`
  (fresh test samples on the same shape split).
- WM-VLM is not included; `setup.sh` fetches it from the repository given in `WMVLM_REPO`.

## Citation

See [`CITATION.cff`](CITATION.cff). The BibTeX entry will be added with the arXiv identifier.

## License

MIT, see [`LICENSE`](LICENSE). WM-VLM, Qwen2.5-VL and the datasets keep their own licenses.
