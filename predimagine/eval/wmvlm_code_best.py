"""Which hypothesis code lands closest to each sample's oracle latent, on data with any intermediate format?

On IB-pos data wmvlm_pos_modes.py can name the modes. Elsewhere the modes are unknown, so this compares each code's latent
with the sample's oracle latent, and records the closest code overall and per rotation angle. Codes that each stay close to
the target are interchangeable; codes where only the closest is close have split the data, and reading a fixed code then
fails on the samples it did not win.

    PYTHONPATH=$WMVLM_DIR:$CODE_DIR python wmvlm_code_best.py --ckpt <checkpoint> --split id=<dir>/eval.json --out <json>

A split is a LanteRn-style JSON with images on disk (ImagineBench) or a WM-VLM parquet with images inside (Tetris).
"""

import argparse
import io
import json
import os
import re
from collections import Counter

import torch
import torch.nn.functional as F
from PIL import Image

from evaluate_vlm.wm_vlm_backend import WMVLMBackend
from wm_vlm.inference import encode_oracle_image_latents

from predimagine.eval.wmvlm_pos_modes import sample_latent, velocity_inputs


def samples(path, n):
    """(question, problem image, gold intermediate image) for the first n rows of a split."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        for row in pq.read_table(path).slice(0, n).to_pylist():
            problem = Image.open(io.BytesIO(row["composite_image"]["bytes"])).convert("RGB")
            gold = Image.open(io.BytesIO(row["intermediate_rotation_image"]["bytes"])).convert("RGB")
            yield row["question"], problem, gold
        return
    root = os.path.dirname(path)
    for row in json.load(open(path))[:n]:
        problem = Image.open(os.path.join(root, row["img_path"])).convert("RGB")
        gold = Image.open(os.path.join(root, row["reasoning_traces"]["intermediate_img_path"])).convert("RGB")
        yield row["question"], problem, gold


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", action="append", required=True, help="name=path to a JSON or parquet split")
    p.add_argument("--codes", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--max_tokens", type=int, default=128)
    a = p.parse_args()

    backend = WMVLMBackend(a.ckpt, max_tokens=a.max_tokens, max_latent_steps=1, dtype="bfloat16", device="cuda:0",
                           attn_implementation="sdpa")
    model = backend.model
    summary = {"ckpt": a.ckpt, "codes": a.codes, "splits": {}}
    for spec in a.split:
        name, path = spec.split("=", 1)
        per_code, best_cos, best_code, between, by_angle, skipped, per_sample = [], [], [], [], {}, 0, []
        for index, (question, problem, gold) in enumerate(samples(path, a.n)):
            inputs = velocity_inputs(backend, question, problem, a.max_tokens)
            if inputs is None:
                skipped += 1
                continue
            with torch.inference_mode():
                oracle = encode_oracle_image_latents(model, backend.processor, gold,
                                                     image_processor=backend.helper_image_processor)[0].float().flatten()
            latents = torch.stack([sample_latent(model, inputs, 1, c) for c in a.codes])
            cos = F.cosine_similarity(latents, oracle[None], dim=-1)
            per_code.append(cos.tolist())
            per_sample.append({"index": index, "cos": cos.tolist()})
            best_cos.append(cos.max().item())
            best_code.append(a.codes[cos.argmax().item()])
            if len(a.codes) > 1:
                unit = F.normalize(latents, dim=-1)
                k = len(a.codes)
                between.append((((unit @ unit.T).sum() - k) / (k * (k - 1))).item())
            angle = re.search(r"(\d+)\s*°", question)
            by_angle.setdefault(angle.group(1) if angle else "none", []).append(best_code[-1])
        n = len(per_code)
        summary["splits"][name] = {
            "n": n,
            "no_latent_block": skipped,
            "cos_per_code": [sum(r[i] for r in per_code) / n for i in range(len(a.codes))],
            "cos_best_of_codes": sum(best_cos) / n,
            "cos_between_codes": sum(between) / len(between) if between else None,
            "best_code_hist": dict(Counter(best_code)),
            "best_code_by_angle": {k: dict(Counter(v)) for k, v in by_angle.items()},
            "per_sample": per_sample,
        }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(summary, open(a.out, "w"), indent=2)
    for split in summary["splits"].values():
        split.pop("per_sample")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
