"""Does a WM-VLM producer use its condition? Stage-1 flow loss with the right vs a mismatched target, per timestep.

Each of N training examples is scored at timesteps t with fixed noise twice: with its own helper image as
the flow target, and with the next example's (same prompt, so the condition no longer matches). A producer
that ignores its condition has equal expected losses; the gap is what it takes from the prompt at that
noise level. At t = 0 the endpoint is the one-step (K = 1) sample. For a fixed-flow (regression)
checkpoint only t = 0 with its training noise is meaningful: --fixed_noise_seed 0 --timesteps 0.

    PYTHONPATH=$WMVLM_DIR python wmvlm_flow_cond_gap.py --ckpt <stage-1 dir> --manifest <train manifest> --out <json>
"""

import argparse
import json
import os

import torch
from transformers import AutoConfig, AutoProcessor

from wm_vlm.configuration_wm_vlm import WMVLMConfig
from wm_vlm.data import WMVLMDataCollator, WMVLMManifestDataset
from wm_vlm.modeling import WMVLMForConditionalGeneration


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--run_config", default=None, help="default: <ckpt>/wm_vlm_run_config.json or its parent's")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--timesteps", type=float, nargs="+", default=[0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9])
    p.add_argument("--fixed_noise_seed", type=int, default=None, help="one noise for every example (fixed-flow training)")
    a = p.parse_args()

    rc_path = a.run_config or next(
        f for f in (os.path.join(d, "wm_vlm_run_config.json") for d in (a.ckpt, os.path.dirname(a.ckpt))) if os.path.exists(f)
    )
    rc = json.load(open(rc_path))
    loaded = AutoConfig.from_pretrained(a.ckpt)
    config = loaded if isinstance(loaded, WMVLMConfig) else WMVLMConfig(**loaded.to_dict())
    config.wm_vlm_ce_weight = 0.0  # flow pass only
    config.wm_vlm_pixel_loss_weight = 0.0
    model = WMVLMForConditionalGeneration.from_pretrained(
        a.ckpt, config=config, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()

    def proc(lo, hi):
        return AutoProcessor.from_pretrained(a.ckpt, use_fast=rc["processor_use_fast"], min_pixels=lo, max_pixels=hi)

    processor = proc(rc["problem_min_pixels"], rc["problem_max_pixels"])
    helper = proc(rc["helper_min_pixels"], rc["helper_max_pixels"]).image_processor
    ds = WMVLMManifestDataset(
        a.manifest,
        root_dir=os.path.dirname(a.manifest),
        minimum_input_images=rc["minimum_input_images"],
        exact_input_images=rc["exact_input_images"],
        expected_source_format=rc["expected_source_format"],
        task_name=rc["task"],
    )
    collate = WMVLMDataCollator(
        processor,
        stage="stage1",
        latent_size=rc["latent_size"],
        helper_image_processor=helper,
        flow_source_image_processor=helper,
        prompt_style=rc["prompt_style"],
        token_style=rc["token_style"],
        padding=rc["padding"],
        max_length=rc["max_length"],
        qwen_vl_utils_preprocess=rc["qwen_vl_utils_preprocess"],
        pixel_reconstruction=False,
        pixel_patch_size=rc["pixel_patch_size"],
        spatial_merge_size=int(model.config.vision_config.spatial_merge_size),
    )
    shape = (1, int(model.config.wm_vlm_latent_size), int(model.config.text_config.hidden_size))
    scale = float(getattr(model.config, "wm_vlm_flow_noise_scale", 1.0))

    def noise(seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn(shape, generator=g, dtype=torch.float32) * scale

    fixed = None if a.fixed_noise_seed is None else noise(a.fixed_noise_seed)
    n = min(a.n, len(ds) - 1)
    batches = [{k: v.cuda() if torch.is_tensor(v) else v for k, v in collate([ds[i]]).items()} for i in range(n + 1)]
    rows = {t: [] for t in a.timesteps}
    with torch.no_grad():
        for i in range(n):
            own = batches[i]
            mis = dict(own, pixel_values_latent=batches[i + 1]["pixel_values_latent"],
                       image_grid_thw_latent=batches[i + 1]["image_grid_thw_latent"])
            eps = (fixed if fixed is not None else noise(1000 + i)).cuda()
            for t in a.timesteps:
                ts = torch.tensor([t], device="cuda")
                r = {}
                for name, batch in (("own", own), ("mis", mis)):
                    out = model(**batch, flow_timesteps=ts, flow_noise=eps, return_dict=True)
                    r[name] = (out.flow_loss.item(), out.endpoint_mse.item(), out.endpoint_cosine.item())
                rows[t].append(r)
            if (i + 1) % 16 == 0:
                print(f"[cond-gap] {i + 1}/{n}", flush=True)

    summary = {"ckpt": a.ckpt, "n": n, "fixed_noise_seed": a.fixed_noise_seed, "timesteps": {}}
    for t, rs in rows.items():
        mean = lambda name, k: sum(r[name][k] for r in rs) / len(rs)
        summary["timesteps"][str(t)] = {
            "flow_loss_own": mean("own", 0), "flow_loss_mis": mean("mis", 0),
            "endpoint_mse_own": mean("own", 1), "endpoint_mse_mis": mean("mis", 1),
            "endpoint_cos_own": mean("own", 2), "endpoint_cos_mis": mean("mis", 2),
            "own_better": sum(r["own"][0] < r["mis"][0] for r in rs) / len(rs),
        }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(summary, open(a.out, "w"), indent=2)
    print(f"{'t':>5} {'loss own':>9} {'loss mis':>9} {'gap':>7} {'own<mis':>7} {'cos own':>8} {'cos mis':>8}")
    for t, s in summary["timesteps"].items():
        print(f"{float(t):5.2f} {s['flow_loss_own']:9.4f} {s['flow_loss_mis']:9.4f} "
              f"{s['flow_loss_mis'] - s['flow_loss_own']:7.4f} {s['own_better']:7.2f} "
              f"{s['endpoint_cos_own']:8.4f} {s['endpoint_cos_mis']:8.4f}")


if __name__ == "__main__":
    main()
