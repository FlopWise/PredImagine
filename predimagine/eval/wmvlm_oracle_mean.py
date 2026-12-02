"""Mean oracle latent of a task's training set, for training-free t = 0 guidance at read time.

At t = 0 the unconditional squared-error optimum is the data mean E[z] (main paper, Proposition 1), so classifier-free
guidance at t = 0, z <- mu + w (z - mu), needs only mu (patches/wmvlm-read-guidance.patch, WMVLM_READ_GUIDE and
WMVLM_READ_MEAN). mu depends on the backbone's frozen vision encoder and the task's intermediate images, not on the
producer, so one file serves every producer of a task at one model size. The JSON beside the .pt also records the
oracle latents' per-element variance about mu, to compare with how far producers' outputs spread.

    PYTHONPATH=$WMVLM_DIR python wmvlm_oracle_mean.py --ckpt <checkpoint> --data_json <train.json> --out <mu.pt>
"""

import argparse
import json
import os
import random

import torch
from PIL import Image

from evaluate_vlm.wm_vlm_backend import WMVLMBackend
from wm_vlm.inference import encode_oracle_image_latents


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data_json", required=True, help="train.json; reasoning_traces.intermediate_img_path is relative to its dir")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=0, help="training samples to average (0: all)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    rows = json.load(open(a.data_json))
    if 0 < a.n < len(rows):
        rows = random.Random(a.seed).sample(rows, a.n)
    root = os.path.dirname(os.path.abspath(a.data_json))
    backend = WMVLMBackend(a.ckpt, max_tokens=8, max_latent_steps=1, dtype="bfloat16", device="cuda:0",
                           attn_implementation="sdpa")
    config = backend.model.config
    shape = (int(config.wm_vlm_latent_size), int(config.text_config.hidden_size))
    total = torch.zeros(shape, dtype=torch.float64)
    total_sq = torch.zeros(shape, dtype=torch.float64)
    with torch.inference_mode():
        for i, row in enumerate(rows):
            image = Image.open(os.path.join(root, row["reasoning_traces"]["intermediate_img_path"])).convert("RGB")
            z = encode_oracle_image_latents(backend.model, backend.processor, image,
                                            image_processor=backend.helper_image_processor)[0].double().cpu()
            assert tuple(z.shape) == shape, f"oracle latent {tuple(z.shape)}, expected {shape}"
            total += z
            total_sq += z * z
            if (i + 1) % 500 == 0:
                print(f"[oracle-mean] {i + 1}/{len(rows)}", flush=True)
    mean = total / len(rows)
    variance = (total_sq / len(rows) - mean * mean).clamp_min(0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(mean.float(), a.out)
    info = {"ckpt": a.ckpt, "data_json": a.data_json, "n": len(rows), "shape": list(shape),
            "mean_rms": mean.pow(2).mean().sqrt().item(), "variance_about_mean": variance.mean().item()}
    json.dump(info, open(a.out + ".json", "w"), indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
