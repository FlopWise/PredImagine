"""What did a producer imagine? The candidate intermediate nearest to each generated latent, for the paper's qualitative figure.

On ImagineBench pos-k data the candidates are the answer shape at its four rotations and k placements (rotation 0 is
the answer), drawn with the dataset generator as in wmvlm_pos_modes.py. A fixed random subset of eval questions
(--seed) is read at each condition; the first --show of them are the figure's examples, the rest give the share whose
nearest candidate has the answer's rotation. Latents are not decoded: the figure shows the nearest candidate's image.

    PYTHONPATH=$WMVLM_DIR:$CODE_DIR python wmvlm_qual.py --ckpt <checkpoint> --data <ib dir> --out <json>
"""

import argparse
import json
import os
import random

import torch
import torch.nn.functional as F
from PIL import Image

from evaluate_vlm.wm_vlm_backend import WMVLMBackend
from wm_vlm.inference import encode_oracle_image_latents

from predimagine.eval.wmvlm_pos_modes import candidates, cells_from_intermediate, check_candidates, sample_latent, velocity_inputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", required=True, help="ImagineBench dir with eval.json and images/")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=100, help="questions read, ID split")
    p.add_argument("--show", type=int, default=4, help="the first of them, kept per example for the figure")
    p.add_argument("--seed", type=int, default=0, help="draws the questions; the same for every producer")
    p.add_argument("--conds", nargs="+", default=["K1_s0", "K1_s1"])
    p.add_argument("--max_tokens", type=int, default=128)
    a = p.parse_args()

    backend = WMVLMBackend(a.ckpt, max_tokens=a.max_tokens, max_latent_steps=8, dtype="bfloat16", device="cuda:0",
                           attn_implementation="sdpa")
    model = backend.model
    rows = json.load(open(os.path.join(a.data, "eval.json")))
    picked = random.Random(a.seed).sample(range(len(rows)), a.n)
    right = {c: [] for c in a.conds}
    examples, no_block = [], 0
    for n, i in enumerate(picked):
        row = rows[i]
        gold = Image.open(os.path.join(a.data, row["reasoning_traces"]["intermediate_img_path"])).convert("RGB")
        gold_slot, k = check_candidates(a.data, row, gold)
        cells = cells_from_intermediate(gold)
        with torch.inference_mode():
            cands = torch.stack([
                torch.stack([encode_oracle_image_latents(model, backend.processor, img,
                                                         image_processor=backend.helper_image_processor)[0].float().flatten()
                             for img in placements])
                for placements in candidates(cells, k)])
        problem = Image.open(os.path.join(a.data, row["img_path"])).convert("RGB")
        inputs = velocity_inputs(backend, row["question"], problem, a.max_tokens)
        if inputs is None:
            no_block += 1
            continue
        ex = {"sample_id": row["sample_id"], "img_path": row["img_path"],
              "intermediate_img_path": row["reasoning_traces"]["intermediate_img_path"],
              "cells": cells, "k": k, "gold_slot": gold_slot}
        for c in a.conds:
            latent = sample_latent(model, inputs, int(c[1:].split("_s")[0]), int(c.split("_s")[1]))
            cos = F.cosine_similarity(latent[None, None], cands, dim=-1)
            near = cos.flatten().argmax().item()
            rotation, slot = divmod(near, cands.shape[1])
            right[c].append(rotation == 0)
            ex[c] = {"rotation": rotation, "slot": slot, "cos": cos.flatten()[near].item(),
                     "cos_gold": cos[0, gold_slot].item()}
        if n < a.show:
            examples.append(ex)
        print(f"[qual] {n + 1}/{a.n}", flush=True)
    summary = {"ckpt": a.ckpt, "data": a.data, "n": a.n, "seed": a.seed, "no_latent_block": no_block,
               "rotation_right": {c: sum(r) / len(r) for c, r in right.items() if r}, "examples": examples}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(summary, open(a.out, "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "examples"}, indent=2))


if __name__ == "__main__":
    main()
