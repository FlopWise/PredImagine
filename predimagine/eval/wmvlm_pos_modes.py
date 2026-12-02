"""Does a WM-VLM producer sample one placement or blur them? Generated latents on IB-pos data against every candidate.

On ImagineBench pos-k data (predimagine.data.imaginebench.rotation, path none) the gold intermediate draws the answer shape
at one of k placements. Each generated latent is compared with the oracle latents of all candidates: the four
rotations of the answer, each at the k placements, and with their mean over placements. A producer that samples a
placement ends closest to one placement and moves between placements with the noise; one that regresses ends closest
to the mean. The rotation of the nearest candidate says whether the latent carries the answer, whatever the consumer
does with it (rotation 0 is the answer, chance 0.25). Noise and solver match the evaluator's flags in scripts/read.sh.

    PYTHONPATH=$WMVLM_DIR python wmvlm_pos_modes.py --ckpt <stage-2 or grafted checkpoint> --data <ib dir> --out <json>
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from evaluate_vlm.wm_vlm_backend import WMVLMBackend
from wm_vlm.data import build_user_messages, preprocess_with_qwen_vl_utils
from wm_vlm.generation import _cached_problem_features, _sample_token, _stock_text_logits, integrate_flow_tokens
from wm_vlm.inference import encode_oracle_image_latents

from predimagine.data.imaginebench.rotation import fit_square, normalize, render_placed, rot90


class _Slot:
    """Stands in for the generator's rng, to draw a chosen placement."""

    def __init__(self, slot):
        self.slot = slot

    def randrange(self, k):
        return self.slot


def cells_from_intermediate(img):
    """Answer cells from a stored pos intermediate: a 296 px panel (8 x 8 grid at offset 20, cell 32) fit to 512 px."""
    s = img.width / 296
    filled = [(r, c) for r in range(8) for c in range(8)
              if img.getpixel((round((20 + 32 * c + 16) * s), round((20 + 32 * r + 16) * s)))[0] > 100]
    return normalize(filled)


def candidates(cells, k):
    """[rotation][placement] images; rotation 0 is the answer."""
    return [[fit_square(render_placed(_Slot(slot), rot90(cells, t), k)[0]) for slot in range(k)] for t in range(4)]


def check_candidates(data, row, img):
    """Re-rendering the gold placement has to give the stored image, or the candidates are not the data's."""
    slot, k = int(row["intermediate_mode"][3:]), int(row["ambiguity_k"])
    drawn = fit_square(render_placed(_Slot(slot), cells_from_intermediate(img), k)[0])
    diff = np.abs(np.asarray(drawn, dtype=float) - np.asarray(img, dtype=float)).mean()
    assert diff < 2.0, f"{data} sample {row['sample_id']}: re-render differs from the stored image by {diff:.2f}"
    return slot, k


@torch.inference_mode()
def velocity_inputs(backend, question, image, max_tokens):
    """Greedy decoding up to the latent block, as in WM-VLM's evaluate_wm_vlm_latent_distance.py."""
    model, processor = backend.model, backend.processor
    style = getattr(model.config, "wm_vlm_prompt_style", "wm_vlm")
    images = [image]
    messages = build_user_messages(question, len(images), prompt_style=style)
    if bool(getattr(model.config, "wm_vlm_problem_qwen_vl_utils_preprocess",
                    getattr(model.config, "wm_vlm_vl_utils_preprocess", False))):
        images = [preprocess_with_qwen_vl_utils(x) for x in images]
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    device = next(model.parameters()).device
    batch = processor(text=[rendered], images=images, padding=True, return_tensors="pt")
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    input_ids, attention_mask = batch["input_ids"], batch["attention_mask"]
    grid = batch.get("image_grid_thw")
    features = _cached_problem_features(model, batch)
    model.reset_rope_deltas()
    latent_size = int(model.config.wm_vlm_latent_size)
    for _ in range(max_tokens):
        logits = _stock_text_logits(model, input_ids=input_ids, attention_mask=attention_mask,
                                    image_grid_thw=grid, image_features=features)
        emitted = _sample_token(logits[:, -1, :], temperature=0.0, top_p=1.0)
        new = torch.tensor([[emitted]], dtype=input_ids.dtype, device=device)
        input_ids = torch.cat((input_ids, new), dim=1)
        attention_mask = torch.cat((attention_mask, torch.ones_like(new)), dim=1)
        if emitted == int(model.config.wm_vlm_latent_start_id):
            block = torch.full((1, latent_size), int(model.config.wm_vlm_latent_token_id),
                               dtype=input_ids.dtype, device=device)
            return dict(input_ids=torch.cat((input_ids, block), dim=1),
                        attention_mask=torch.cat((attention_mask, torch.ones_like(block)), dim=1),
                        image_grid_thw=grid, image_features=features)
    return None


@torch.inference_mode()
def sample_latent(model, inputs, k, seed):
    shape = (1, int(model.config.wm_vlm_latent_size), int(model.config.text_config.hidden_size))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    initial = torch.randn(shape, generator=generator, dtype=torch.float32) * float(model.config.wm_vlm_flow_noise_scale)
    initial = initial.to(device=next(model.parameters()).device, dtype=torch.bfloat16)

    def velocity(states, times):
        return model.predict_next_flow_velocity(flow_states=states, flow_timesteps=times, prior_visual_tokens=None, **inputs)

    endpoint, _ = integrate_flow_tokens(velocity, initial, num_steps=k, solver="euler", state_dtype=torch.bfloat16)
    return endpoint[0].float().flatten()


def score(latent, cands, means, gold_slot):
    """cands [rotations, placements, dim], means [rotations, dim]; rotation 0 is the answer."""
    cos = F.cosine_similarity(latent[None, None], cands, dim=-1)
    cos_mean = F.cosine_similarity(latent[None], means, dim=-1)
    mse = ((cands[0] - latent) ** 2).mean(-1)
    near = cos.flatten().argmax().item()
    return {
        "cos_gold": cos[0, gold_slot].item(),
        "cos_best": cos[0].max().item(),
        "cos_mean": cos_mean[0].item(),
        "mse_best": mse.min().item(),
        "mse_mean": ((means[0] - latent) ** 2).mean().item(),
        "slot": cos[0].argmax().item(),
        "rotation_right_nearest": near // cands.shape[1] == 0,
        "rotation_right_mean": cos_mean.argmax().item() == 0,
    }


def mean_of(rows, key):
    return sum(float(r[key]) for r in rows) / len(rows) if rows else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", required=True, help="ImagineBench dir with eval.json, held_out.json, images/")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=100, help="samples per split")
    p.add_argument("--conds", nargs="+", default=["K1_s0", "K1_s1", "K8_s0", "K8_s1"])
    p.add_argument("--noise_pair", default="K8_s0+K8_s1", help="two conds compared across noise seeds")
    p.add_argument("--max_tokens", type=int, default=128)
    a = p.parse_args()
    pair_a, pair_b = a.noise_pair.split("+")

    backend = WMVLMBackend(a.ckpt, max_tokens=a.max_tokens, max_latent_steps=8, dtype="bfloat16", device="cuda:0",
                           attn_implementation="sdpa")
    model = backend.model
    summary = {"ckpt": a.ckpt, "data": a.data, "n": a.n, "splits": {}}
    per_example = []
    for split, name in (("id", "eval.json"), ("ood", "held_out.json")):
        rows = json.load(open(os.path.join(a.data, name)))[: a.n]
        out = {c: [] for c in a.conds}
        refs, noise_cos, same_slot, no_block = [], [], [], 0
        for i, row in enumerate(rows):
            gold = Image.open(os.path.join(a.data, row["reasoning_traces"]["intermediate_img_path"])).convert("RGB")
            gold_slot, k = check_candidates(a.data, row, gold)
            with torch.inference_mode():
                cands = torch.stack([
                    torch.stack([
                        encode_oracle_image_latents(model, backend.processor, img,
                                                    image_processor=backend.helper_image_processor)[0].float().flatten()
                        for img in placements])
                    for placements in candidates(cells_from_intermediate(gold), k)])
            means = cands.mean(1)
            problem = Image.open(os.path.join(a.data, row["img_path"])).convert("RGB")
            inputs = velocity_inputs(backend, row["question"], problem, a.max_tokens)
            if inputs is None:
                no_block += 1
                continue
            latents = {c: sample_latent(model, inputs, int(c[1:].split("_s")[0]), int(c.split("_s")[1])) for c in a.conds}
            ex = {"split": split, "sample_id": row["sample_id"], "gold_slot": gold_slot}
            for c, latent in latents.items():
                ex[c] = score(latent, cands, means, gold_slot)
                out[c].append(ex[c])
            # How far apart the targets are: a sample would score cos_best 1, a blur cos_mean 1
            placements = F.normalize(cands[0], dim=-1)
            pair = placements @ placements.T
            ref = {
                "cos_between_rotations": F.cosine_similarity(cands[0, gold_slot][None], cands[1:, gold_slot], dim=-1).mean().item(),
                "cos_gold_to_mean": F.cosine_similarity(cands[0, gold_slot], means[0], dim=-1).item(),
            }
            if k > 1:  # k = 1 is the positive control: one placement, so nothing to compare between
                ref["cos_between_placements"] = ((pair.sum() - k) / (k * (k - 1))).item()
            refs.append(ref)
            if pair_a in latents and pair_b in latents:
                noise_cos.append(F.cosine_similarity(latents[pair_a], latents[pair_b], dim=-1).item())
                same_slot.append(ex[pair_a]["slot"] == ex[pair_b]["slot"])
            per_example.append(ex)
            if (i + 1) % 20 == 0:
                print(f"[pos-modes] {split} {i + 1}/{len(rows)}", flush=True)
        summary["splits"][split] = {
            "n": len(refs),
            "no_latent_block": no_block,
            "references": {key: mean_of(refs, key) for key in refs[0]} if refs else {},
            "noise_pair": a.noise_pair,
            "noise_cos": mean_of([{"x": x} for x in noise_cos], "x"),
            "noise_same_slot": mean_of([{"x": x} for x in same_slot], "x"),
            "conds": {c: {**{key: mean_of(rs, key) for key in ("cos_gold", "cos_best", "cos_mean", "mse_best", "mse_mean",
                                                               "rotation_right_nearest", "rotation_right_mean")},
                          "slot_hist": [sum(r["slot"] == s for r in rs) for s in range(k)]}
                      for c, rs in out.items()},
        }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(summary, open(a.out, "w"), indent=2)
    with open(a.out + "l", "w") as f:
        for ex in per_example:
            f.write(json.dumps(ex) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
