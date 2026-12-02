"""Paired comparison of evaluator conditions on the same questions: accuracy difference, 95% interval, exact McNemar p.

Each condition is a directory written by the evaluator (scripts/chain.sh, scripts/read.sh) with
shard_*/{id,ood}_predictions.jsonl. Every condition in --conds is compared with --base on the questions both answered.

    python -m predimagine.eval.wmvlm_paired --eval_dir <run>/eval --base K1_s0 --conds diag_G1.25_K1_s0 ... [--out <json>]
"""

import argparse
import json
import math
import os

from predimagine.eval.wmvlm_vote import load, mcnemar


def paired(base, other):
    ids = sorted(set(base) & set(other))
    n = len(ids)
    b = sum(other[i][1] and not base[i][1] for i in ids)
    c = sum(base[i][1] and not other[i][1] for i in ids)
    diff = (b - c) / n
    half = 1.96 * math.sqrt(max(b + c - (b - c) ** 2 / n, 0)) / n
    return {
        "n": n,
        "base": sum(base[i][1] for i in ids) / n,
        "other": sum(other[i][1] for i in ids) / n,
        "diff": diff,
        "ci95": [diff - half, diff + half],
        "only_other_right": b,
        "only_base_right": c,
        "p": mcnemar(b, c),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--conds", nargs="+", required=True)
    p.add_argument("--out")
    a = p.parse_args()

    summary = {"eval_dir": a.eval_dir, "base": a.base, "conds": {}}
    for cond in a.conds:
        summary["conds"][cond] = {
            split: paired(load(a.eval_dir, a.base, split), load(a.eval_dir, cond, split)) for split in ("id", "ood")
        }
        row = summary["conds"][cond]
        print(f"{cond:40s}", "  ".join(
            f"{s} {r['base']:.4f}->{r['other']:.4f} {100 * r['diff']:+.2f} [{100 * r['ci95'][0]:+.1f},{100 * r['ci95'][1]:+.1f}]"
            f" p={r['p']:.3f}" for s, r in row.items()))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(summary, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
