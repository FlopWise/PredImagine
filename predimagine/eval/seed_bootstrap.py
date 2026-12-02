"""Seed-paired accuracy difference between two producers, with a 95% interval that resamples questions.

Each argument pairs one trainer seed's read of producer A with the same seed's read of producer B, as evaluator
condition directories with shard_*/{id,ood}_predictions.jsonl (scripts/read.sh). On the questions every read answered,
the difference A - B is averaged over seeds; the interval redraws the questions with replacement (the same draw for every
seed, 2000 draws, random seed 0) and keeps the trainer seeds as they are.

    python -m predimagine.eval.seed_bootstrap --pair <A seed 42> <B seed 42> --pair <A seed 43> <B seed 43> ... [--out <json>]
"""

import argparse
import json
import random

from predimagine.eval.wmvlm_vote import load


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", nargs=2, action="append", required=True, metavar=("A", "B"))
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    args = p.parse_args()
    result = {}
    for split in ("id", "ood"):
        reads = [
            ({i: r[1] for i, r in load(*_split_path(a), split).items()}, {i: r[1] for i, r in load(*_split_path(b), split).items()})
            for a, b in args.pair
        ]
        ids = sorted(set.intersection(*(set(a) & set(b) for a, b in reads)))
        n = len(ids)
        per_seed = [sum(a[i] - b[i] for i in ids) / n for a, b in reads]
        rng = random.Random(args.seed)
        diffs = []
        for _ in range(args.draws):
            draw = [rng.choice(ids) for _ in ids]
            diffs.append(sum(sum(a[i] - b[i] for i in draw) / n for a, b in reads) / len(reads))
        diffs.sort()
        lo, hi = diffs[int(0.025 * args.draws)], diffs[int(0.975 * args.draws) - 1]
        result[split] = {
            "n": n,
            "acc_a": [sum(a[i] for i in ids) / n for a, _ in reads],
            "acc_b": [sum(b[i] for i in ids) / n for _, b in reads],
            "diff_per_seed": per_seed,
            "diff_mean": sum(per_seed) / len(per_seed),
            "ci95": [lo, hi],
        }
        print(f"{split}: n {n}, A - B per seed {[round(100 * d, 1) for d in per_seed]}, "
              f"mean {100 * result[split]['diff_mean']:.1f}, 95% interval {100 * lo:.1f} to {100 * hi:.1f} points")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)


def _split_path(path):
    """A condition directory as (eval_dir, condition), the arguments of wmvlm_vote.load."""
    path = path.rstrip("/")
    head, _, cond = path.rpartition("/")
    return head or ".", cond


if __name__ == "__main__":
    main()
