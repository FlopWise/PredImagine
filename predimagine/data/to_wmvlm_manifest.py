"""Write a WM-VLM schema-v4 training manifest from a LanteRn-style JSON split
(the format of LanteRn Tetris, WM-VLM Tetris-2D train.json and our ImagineBench).

    python -m predimagine.data.to_wmvlm_manifest --split_json $DATA_DIR/wmvlm/Tetris-2D/train.json \
        --source_format tetris_2d
writes manifest_wm_vlm_train.jsonl next to the split JSON; image paths stay relative to it.
"""

import argparse
import json
import os


def to_row(rec, source_format):
    tr = rec["reasoning_traces"]
    answer = tr.get("answer", rec["answer"])
    post = next((t for t in tr.get("post_visual_text_think", []) if t), "")
    tail = " ".join(t for t in (post, tr.get("text_think", "")) if t)
    segments = [
        {"type": "image", "path": rec["img_path"], "loss": False},
        {"type": "text", "text": f"Question: {rec['question']}\nReasoning so far:", "loss": False},
        {"type": "text", "text": tr["pre_visual_text_think"], "loss": True},
        {"type": "image", "path": tr["intermediate_img_path"], "loss": True},
        {"type": "text", "text": f"{tail}\n<answer>{answer}</answer>", "loss": True},
    ]
    return {
        "schema_version": 4,
        "id": str(rec["sample_id"]),
        "source_format": source_format,
        "assistant_start": 2,
        "segments": segments,
    }


def extract_parquet(parquet_paths, split_json):
    """Released WM-VLM data embeds images in parquet; write them out next to split_json."""
    import pyarrow.parquet as pq

    root = os.path.dirname(split_json)
    records = []
    for path in parquet_paths:
        for row in pq.read_table(path).to_pylist():
            rec = json.loads(row["record_json"])
            for key, col in (("img_path", "composite_image"), (None, "intermediate_rotation_image")):
                rel = rec[key] if key else rec["reasoning_traces"]["intermediate_img_path"]
                os.makedirs(os.path.join(root, os.path.dirname(rel)), exist_ok=True)
                with open(os.path.join(root, rel), "wb") as f:
                    f.write(row[col]["bytes"])
            records.append(rec)
    with open(split_json, "w") as f:
        json.dump(records, f)


def write_eval_parquet(split_json, out_path):
    """Export an eval split in the column layout of the released WM-VLM eval parquet.

    The image columns are typed datasets.Image (stored in the parquet's huggingface metadata),
    since the WM-VLM evaluator expects load_dataset to decode them to PIL images.
    """
    from datasets import Dataset, Features, Image, Value

    root = os.path.dirname(split_json)
    with open(split_json) as f:
        records = json.load(f)

    def blob(rel):
        with open(os.path.join(root, rel), "rb") as f:
            return {"bytes": f.read(), "path": os.path.basename(rel)}

    rows = [
        {
            "sample_id": rec["sample_id"],
            "question": rec["question"],
            "answer": rec["answer"],
            "record_json": json.dumps(rec, ensure_ascii=False),
            "composite_image": blob(rec["img_path"]),
            "intermediate_rotation_image": blob(rec["reasoning_traces"]["intermediate_img_path"]),
        }
        for rec in records
    ]
    features = Features(
        {
            "sample_id": Value("int64"),
            "question": Value("string"),
            "answer": Value("string"),
            "record_json": Value("string"),
            "composite_image": Image(),
            "intermediate_rotation_image": Image(),
        }
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # write then rename, so a job reading the old file never sees a partial one
    Dataset.from_list(rows, features=features).to_parquet(out_path + ".tmp")
    os.replace(out_path + ".tmp", out_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split_json", required=True)
    p.add_argument("--source_format", default="tetris_2d")
    p.add_argument("--from_parquet", nargs="*", default=None, help="extract images + records from these first")
    p.add_argument("--out", default=None)
    p.add_argument("--eval_splits", nargs="*", default=(), help="also export these split names (e.g. eval held_out) to parquet")
    p.add_argument("--eval_only", action="store_true", help="only export --eval_splits, leave the training manifest alone")
    args = p.parse_args()
    for split in args.eval_splits:
        path = os.path.join(os.path.dirname(args.split_json), f"{split}.json")
        write_eval_parquet(path, os.path.join(os.path.dirname(args.split_json), "parquet", f"{split}.parquet"))
    if args.eval_only:
        return
    if args.from_parquet:
        extract_parquet(args.from_parquet, args.split_json)
    with open(args.split_json) as f:
        records = json.load(f)
    out = args.out or os.path.join(os.path.dirname(args.split_json), "manifest_wm_vlm_train.jsonl")
    with open(out, "w") as f:
        for rec in records:
            f.write(json.dumps(to_row(rec, args.source_format), ensure_ascii=False) + "\n")
    print(out, len(records))


if __name__ == "__main__":
    main()
