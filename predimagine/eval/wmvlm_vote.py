"""Does reading several imaginations of one question add accuracy? Majority vote over evaluator predictions.

Each condition is a directory written by the evaluator (scripts/chain.sh, scripts/read.sh), one noise seed or hypothesis
code each, with shard_*/{id,ood}_predictions.jsonl. For N = 1, 2, 4, ... the first N conditions vote per question; a tie
goes to the earliest of the tied answers in condition order. The single condition is the first one, so the McNemar test
compares the vote with what one imagination would have answered.

    python -m predimagine.eval.wmvlm_vote --eval_dir <run>/eval --conds K8_s0 K8_s1 ... --out <json>
"""

import argparse
import glob
import json
import math
import os
from collections import Counter


def load(eval_dir, cond, split):
    rows = {}
    for path in glob.glob(os.path.join(eval_dir, cond, "shard_*", f"{split}_predictions.jsonl")):
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                rows[row["sample_id"]] = (row["predicted"], bool(row["correct"]))
    return rows


def vote(answers):
    """answers in condition order; None is an unparsed answer and does not vote."""
    counts = Counter(a for a in answers if a is not None)
    if not counts:
        return None
    best = max(counts.values())
    return next(a for a in answers if a is not None and counts[a] == best)


def mcnemar(x, y):
    n = x + y
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2**n) if n else 1.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--conds", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    summary = {"eval_dir": a.eval_dir, "conds": a.conds, "splits": {}}
    for split in ("id", "ood"):
        preds = [load(a.eval_dir, c, split) for c in a.conds]
        ids = sorted(set.intersection(*(set(r) for r in preds)))
        # The gold answer is whatever any condition got right; a question nobody got right cannot gain from a vote
        gold = {i: next((r[i][0] for r in preds if r[i][1]), None) for i in ids}
        single = [r[i][1] for r in preds[:1] for i in ids]
        by_n = {}
        n = 1
        sizes = []
        while n < len(preds):
            sizes.append(n)
            n *= 2
        sizes.append(len(preds))
        for size in sizes:
            voted = [vote([r[i][0] for r in preds[:size]]) == gold[i] and gold[i] is not None for i in ids]
            only_vote = sum(v and not s for v, s in zip(voted, single))
            only_single = sum(s and not v for v, s in zip(voted, single))
            by_n[size] = {
                "accuracy": sum(voted) / len(ids),
                "only_vote_right": only_vote,
                "only_single_right": only_single,
                "p": mcnemar(only_vote, only_single),
            }
        agree = [
            len({r[i][0] for r in preds}) == 1 for i in ids
        ]
        summary["splits"][split] = {
            "n": len(ids),
            "single_accuracy": [sum(r[i][1] for i in ids) / len(ids) for r in preds],
            "all_agree": sum(agree) / len(ids),
            "best_possible": sum(gold[i] is not None for i in ids) / len(ids),
            "vote": by_n,
        }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(summary, open(a.out, "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
