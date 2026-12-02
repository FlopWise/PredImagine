"""Two valid intermediates on IB-both: can the consumer read their mean, and where do a producer's noise draws land?

An IB-both question has two valid strips, t quarter turns clockwise and 4 - t counter-clockwise; the dataset stores
one at random. Both are redrawn with the dataset generator (the stored one pixel for pixel, checked) and encoded as
oracle latents. --read: the consumer answers every eval question from the stored strip's latent, the other strip's,
and their exact mean, the squared-error optimum when both are valid (main paper, Prop. 1). --draws n: a producer's
K-step latents at noise seeds 0..n-1 on the first --n questions per split, each compared with both strips and their
mean: which strip is nearest (and in which direction), whether the draws reach both, and how far apart they are.

    PYTHONPATH=$WMVLM_DIR:$CODE_DIR python wmvlm_both_modes.py --ckpt <checkpoint> --data <ib_rot_both dir> --out <json>
"""

import argparse
import importlib.util
import itertools
import json
import os

import torch
import torch.nn.functional as F
from PIL import Image, ImageChops

from evaluate_vlm.wm_vlm_backend import WMVLMBackend
from wm_vlm.inference import encode_oracle_image_latents, generate_wm_vlm_answer

from predimagine.data.imaginebench.rotation import GRID_BG, fit_square, normalize, render_strip
from predimagine.eval.wmvlm_pos_modes import mean_of, sample_latent, velocity_inputs


def _extract_answer():
    """The evaluator's answer parser (evaluate_wm_vlm_tetris.py is a script, not a module)."""
    path = os.path.join(os.environ.get("WMVLM_DIR", "."), "scripts", "eval", "evaluate_wm_vlm_tetris.py")
    spec = importlib.util.spec_from_file_location("evaluate_wm_vlm_tetris", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.extract_answer


def query_cells(problem):
    """render_problem draws C on an 8 x 8 grid at (90, 210) with 32 px cells."""
    return normalize([(r, c) for r in range(8) for c in range(8)
                      if problem.getpixel((90 + c * 32 + 16, 210 + r * 32 + 16)) != GRID_BG])


def strips(data, row, problem):
    """(stored, other) strip images, each with its direction; the stored one must re-render pixel for pixel."""
    step = int(row["transform_description"].split("°")[0]) // 90
    ways = {"cw": (step, True), "ccw": (4 - step, False)}
    cells = query_cells(problem)
    stored = row["intermediate_mode"]
    other = "ccw" if stored == "cw" else "cw"
    gold = Image.open(os.path.join(data, row["reasoning_traces"]["intermediate_img_path"])).convert("RGB")
    drawn = fit_square(render_strip(cells, *ways[stored]))
    assert ImageChops.difference(drawn, gold).getbbox() is None, f"{data} sample {row['sample_id']}: re-render differs"
    return [(stored, gold), (other, fit_square(render_strip(cells, *ways[other])))]


def encode(backend, img):
    return encode_oracle_image_latents(backend.model, backend.processor, img, image_processor=backend.helper_image_processor)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", required=True, help="ib_rot_both dir with eval.json, held_out.json, images/")
    p.add_argument("--out", required=True)
    p.add_argument("--read", action="store_true", help="consumer accuracy from the stored strip, the other, their mean")
    p.add_argument("--draws", type=int, default=0, help="noise seeds per question for the producer's latents")
    p.add_argument("--conds", nargs="+", default=["K8"], help="Euler steps of the producer's reads, as K<k>")
    p.add_argument("--n", type=int, default=100, help="questions per split for --draws (--read uses all)")
    p.add_argument("--max_tokens", type=int, default=256)
    p.add_argument("--limit", type=int, default=0, help="first n questions per split for everything (smoke tests)")
    p.add_argument("--num_shards", type=int, default=1, help="split each split's questions over jobs (--read)")
    p.add_argument("--shard_index", type=int, default=0)
    a = p.parse_args()
    if a.num_shards > 1:
        a.out = a.out.replace(".json", f"_shard{a.shard_index}of{a.num_shards}.json")

    backend = WMVLMBackend(a.ckpt, max_tokens=a.max_tokens, max_latent_steps=8, dtype="bfloat16", device="cuda:0",
                           attn_implementation="sdpa")
    model = backend.model
    extract_answer = _extract_answer() if a.read else None
    summary = {"ckpt": a.ckpt, "data": a.data, "splits": {}}
    per_example = []
    for split, name in (("id", "eval.json"), ("ood", "held_out.json")):
        rows = json.load(open(os.path.join(a.data, name)))[: a.limit or None][a.shard_index :: a.num_shards]
        reads = {c: [] for c in ("stored", "other", "mean")}
        draws = {c: [] for c in a.conds}
        refs = []
        for i, row in enumerate(rows):
            if not a.read and i >= a.n:
                break
            problem = Image.open(os.path.join(a.data, row["img_path"])).convert("RGB")
            (stored, img_s), (other, img_o) = strips(a.data, row, problem)
            with torch.inference_mode():
                lat_s, lat_o = encode(backend, img_s), encode(backend, img_o)
            mean = ((lat_s.float() + lat_o.float()) / 2).to(lat_s.dtype)
            flat = {"stored": lat_s.float().flatten(), "other": lat_o.float().flatten(), "mean": mean.float().flatten()}
            ex = {"split": split, "sample_id": row["sample_id"], "stored": stored}
            refs.append({"cos_between_strips": F.cosine_similarity(flat["stored"], flat["other"], dim=0).item(),
                         "cos_strip_to_mean": F.cosine_similarity(flat["stored"], flat["mean"], dim=0).item()})
            if a.read:
                gold = str(row["answer"]).strip().upper()
                for c, lat in (("stored", lat_s), ("other", lat_o), ("mean", mean)):
                    text = generate_wm_vlm_answer(model, backend.processor, question=row["question"], images=[problem],
                                                  max_new_tokens=a.max_tokens, flow_steps=1, flow_solver="euler",
                                                  flow_seed=0, flow_noise_device="cpu", flow_state_dtype=torch.bfloat16,
                                                  oracle_latents=lat, max_latent_blocks=int(lat.shape[0]))
                    ex[f"read_{c}"] = extract_answer(text) == gold
                    reads[c].append({"correct": ex[f"read_{c}"]})
            if a.draws and i < a.n:
                inputs = velocity_inputs(backend, row["question"], problem, 128)
                if inputs is not None:
                    for c in a.conds:
                        zs = [sample_latent(model, inputs, int(c[1:]), s) for s in range(a.draws)]
                        rec = []
                        for z in zs:
                            cos = {k: F.cosine_similarity(z, v, dim=0).item() for k, v in flat.items()}
                            near = "stored" if cos["stored"] >= cos["other"] else "other"
                            rec.append({"near_stored": near == "stored", "near_cw": (stored if near == "stored" else other) == "cw",
                                        "cos_best": max(cos["stored"], cos["other"]), "cos_mean": cos["mean"]})
                        pair = [F.cosine_similarity(x, y, dim=0).item() for x, y in itertools.combinations(zs, 2)]
                        q = {"near_stored": mean_of(rec, "near_stored"), "near_cw": mean_of(rec, "near_cw"),
                             "cos_best": mean_of(rec, "cos_best"), "cos_mean": mean_of(rec, "cos_mean"),
                             "both_reached": 0 < sum(r["near_stored"] for r in rec) < len(rec),
                             "cos_between_draws": sum(pair) / len(pair) if pair else None}
                        ex[c] = q
                        draws[c].append(q)
            per_example.append(ex)
            if (i + 1) % 50 == 0:
                print(f"[both-modes] {split} {i + 1}", flush=True)
        summary["splits"][split] = {
            "n": len(refs),
            "references": {k: mean_of(refs, k) for k in refs[0]},
            "read_accuracy": {c: mean_of(rs, "correct") for c, rs in reads.items() if rs},
            "draws": {c: {"n_draws": a.draws, **{k: mean_of(qs, k) for k in qs[0] if qs[0][k] is not None}}
                      for c, qs in draws.items() if qs},
        }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(summary, open(a.out, "w"), indent=2)
    with open(a.out + "l", "w") as f:
        for ex in per_example:
            f.write(json.dumps(ex) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
