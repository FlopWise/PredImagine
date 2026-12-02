"""Graft one WM-VLM run's producer (generation branch) onto another run's consumer.

Stage 1 trains only the producer: the generation_* modules of layers 16-19, flow_time_embedding,
flow_velocity_head and generation_final_norm; every other weight stays at the base model. A stage-2 run
whose CE consumer reads oracle targets with the branch frozen (the shared consumer) has a consumer that never saw
any producer's output, so grafting a different stage-1 producer onto it compares producers under one
consumer: fixed0 vs fixed1 without the train/test mismatch of the generated-endpoint consumer.
The producer's sampling settings (x-prediction, flow noise scale) replace the consumer's in the grafted config.

    # producer weights only (small; to move between clusters)
    python swap_wmvlm_producer.py --producer <stage1 ckpt> --out <dir> --extract
    # consumer checkpoint with the producer replaced
    python swap_wmvlm_producer.py --consumer <stage2 ckpt> --producer <stage1 ckpt or extract> --out <dir>
"""

import argparse
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

INDEX = "model.safetensors.index.json"
# trainer state, not needed to load the model
SKIP = ("optimizer.pt", "scheduler.pt", "trainer_state.json", "training_args.bin")
# config keys that decide how the producer samples; they follow the producer into the graft
SAMPLING_KEYS = ("wm_vlm_flow_prediction", "wm_vlm_flow_noise_scale")


def producer_sampling(producer):
    for name in ("config.json", "producer_config.json"):  # a checkpoint, or an --extract
        path = os.path.join(producer, name)
        if os.path.exists(path):
            c = json.load(open(path))
            return {k: c[k] for k in SAMPLING_KEYS if k in c}
    return {}


def is_producer(key):
    return key.startswith(("flow_", "generation_")) or ".generation_" in key


def weight_map(ckpt):
    return json.load(open(os.path.join(ckpt, INDEX)))["weight_map"]


def load(ckpt, keys):
    wm, out = weight_map(ckpt), {}
    for shard in sorted({wm[k] for k in keys}):
        with safe_open(os.path.join(ckpt, shard), "pt") as f:
            out.update({k: f.get_tensor(k) for k in keys if wm[k] == shard})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--producer", required=True)
    p.add_argument("--consumer")
    p.add_argument("--out", required=True)
    p.add_argument("--extract", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)
    keys = sorted(k for k in weight_map(a.producer) if is_producer(k))
    producer = load(a.producer, keys)
    if a.extract:
        save_file(producer, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
        json.dump({"metadata": {}, "weight_map": {k: "model.safetensors" for k in keys}},
                  open(os.path.join(a.out, INDEX), "w"), indent=2)
        json.dump(producer_sampling(a.producer), open(os.path.join(a.out, "producer_config.json"), "w"), indent=2)
        print(f"extracted {len(keys)} producer tensors from {a.producer}")
        return
    wm = weight_map(a.consumer)
    if sorted(k for k in wm if is_producer(k)) != keys:
        raise ValueError("producer key sets differ between consumer and producer")
    for shard in sorted(set(wm.values())):
        with safe_open(os.path.join(a.consumer, shard), "pt") as f:
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        for k in tensors:
            if k in producer:
                if producer[k].shape != tensors[k].shape:
                    raise ValueError(f"shape mismatch for {k}")
                tensors[k] = producer[k].to(tensors[k].dtype)
        save_file(tensors, os.path.join(a.out, shard), metadata={"format": "pt"})
    for name in os.listdir(a.consumer):
        src = os.path.join(a.consumer, name)
        if os.path.isfile(src) and not name.endswith(".safetensors") and not name.startswith("rng_state") and name not in SKIP:
            shutil.copy2(src, os.path.join(a.out, name))
    sampling = producer_sampling(a.producer)
    config = json.load(open(os.path.join(a.out, "config.json")))
    config.update(sampling)
    json.dump(config, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    json.dump({"consumer": a.consumer, "producer": a.producer, "producer_tensors": len(keys), "sampling": sampling},
              open(os.path.join(a.out, "GRAFT.json"), "w"), indent=2)
    print(f"grafted {len(keys)} producer tensors from {a.producer} onto {a.consumer} -> {a.out}")


if __name__ == "__main__":
    main()
