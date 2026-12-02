"""ImagineBench v0 — rotation analogy with an ambiguity knob on the gold intermediate image.

Same task as the LanteRn / WM-VLM Tetris data (A is rotated to B; apply the same rotation to C;
pick among the four rotations of C), but the gold intermediate image can be made multimodal
while the answer stays unique:

    path   "cw"   always draws the clockwise strip (deterministic, like LanteRn)
           "both" draws a clockwise or counter-clockwise strip at random; for 90/270 degree
                  steps the two paths have different lengths, for 180 degrees different middle states
    k_pos  number of grid placements the imagined final shape can take in a single-panel
           intermediate (1 = always centred). Used when path == "none".

k (the number of valid intermediates for a sample) is recorded per sample so accuracy and
collapse can be plotted against it. Output follows LanteRn's SFTTetrisDataset schema.

    python -m predimagine.data.imaginebench.rotation --out $DATA_DIR/ib_rot_both --path both
    python -m predimagine.data.imaginebench.rotation --out $DATA_DIR/ib_rot_pos4 --path none --k_pos 4
"""

import argparse
import json
import math
import os
import random

from PIL import Image, ImageDraw, ImageFont

BG = (18, 18, 22)
GRID_BG = (28, 28, 32)
GRID_LINE = (48, 48, 54)
TEXT = (215, 215, 222)
PALETTE = [(160, 0, 230), (230, 120, 0), (0, 170, 90), (220, 40, 60), (40, 120, 230), (200, 180, 0)]
REF_COLOR = (80, 205, 205)
GRAY = (170, 170, 170)


# ---------------------------------------------------------------------------
# Polyominoes
# ---------------------------------------------------------------------------


def normalize(cells):
    mr = min(r for r, _ in cells)
    mc = min(c for _, c in cells)
    return tuple(sorted((r - mr, c - mc) for r, c in cells))


def rot90(cells, times=1):
    """Rotate clockwise by 90 degrees `times` times."""
    out = cells
    for _ in range(times % 4):
        out = normalize([(c, -r) for r, c in out])
    return out


def mirror(cells):
    return normalize([(r, -c) for r, c in cells])


def free_polyominoes(n):
    """All free polyominoes with n cells (up to rotation and reflection)."""
    shapes = {((0, 0),)}
    for _ in range(n - 1):
        grown = set()
        for s in shapes:
            for r, c in s:
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    cell = (r + dr, c + dc)
                    if cell not in s:
                        grown.add(normalize(list(s) + [cell]))
        shapes = {canonical(s) for s in grown}
    return sorted(shapes)


def canonical(cells):
    variants = []
    for m in (cells, mirror(cells)):
        for t in range(4):
            variants.append(rot90(m, t))
    return min(variants)


def rotation_distinct(cells):
    """True if all four rotations are pairwise different (no rotational symmetry)."""
    return len({rot90(cells, t) for t in range(4)}) == 4


def shape_pool():
    pool = []
    for n in (4, 5, 6):
        for s in free_polyominoes(n):
            if rotation_distinct(s) and max(max(r for r, _ in s), max(c for _, c in s)) < 5:
                pool.append(s)
    return pool


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _font(size):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_cells(draw, cells, x0, y0, cell, color):
    for r, c in cells:
        x, y = x0 + c * cell, y0 + r * cell
        draw.rectangle([x + 1, y + 1, x + cell - 2, y + cell - 2], fill=color)
        hi = tuple(min(255, v + 50) for v in color)
        draw.line([x + 2, y + 2, x + cell - 3, y + 2], fill=hi, width=2)


def draw_grid(draw, x0, y0, n, cell):
    draw.rectangle([x0, y0, x0 + n * cell, y0 + n * cell], fill=GRID_BG, outline=GRID_LINE)
    for i in range(1, n):
        draw.line([x0 + i * cell, y0, x0 + i * cell, y0 + n * cell], fill=GRID_LINE)
        draw.line([x0, y0 + i * cell, x0 + n * cell, y0 + i * cell], fill=GRID_LINE)


def extent(cells):
    return max(r for r, _ in cells) + 1, max(c for _, c in cells) + 1


def random_offset(rng, cells, n):
    h, w = extent(cells)
    return rng.randint(0, n - h), rng.randint(0, n - w)


def render_problem(rng, a_cells, b_cells, c_cells, option_cells, color):
    W, H = 616, 668
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    big, small = _font(30), _font(24)
    draw_cells(d, a_cells, 48, 48, 32, REF_COLOR)
    draw_cells(d, b_cells, 472, 48, 32, REF_COLOR)
    d.text((196, 84), "is rotated to", fill=TEXT, font=big)
    d.line([16, 192, 600, 192], fill=GRID_LINE, width=2)
    d.text((32, 326), "As", fill=TEXT, font=big)
    draw_grid(d, 90, 210, 8, 32)
    r0, c0 = random_offset(rng, c_cells, 8)
    draw_cells(d, [(r + r0, c + c0) for r, c in c_cells], 90, 210, 32, color)
    d.text((358, 326), "is rotated to", fill=TEXT, font=big)
    for i, cells in enumerate(option_cells):
        x0 = 22 + i * 148
        d.text((x0 + 42, 490), f"({'abcd'[i]})", fill=TEXT, font=small)
        draw_grid(d, x0, 524, 8, 16)
        r0, c0 = random_offset(rng, cells, 8)
        draw_cells(d, [(r + r0, c + c0) for r, c in cells], x0, 524, 16, color)
    return img


def _arrow(d, x, y, label, clockwise, font):
    d.text((x - 36, 20), label, fill=TEXT, font=font)
    pts = [(x - 36 + 72 * t / 20, y - 48 * math.sin(math.pi * t / 20)) for t in range(21)]
    if not clockwise:
        pts = pts[::-1]
    d.line(pts, fill=(150, 175, 205), width=2)
    ex, ey = pts[-1]
    d.polygon([(ex - 7, ey - 10), (ex + 7, ey - 10), (ex, ey + 2)], fill=(150, 175, 205))


def render_strip(c_cells, quarter_turns, clockwise):
    """Rotation strip: C, then one panel per 90-degree turn (gray, as in LanteRn)."""
    states = [c_cells]
    for _ in range(quarter_turns):
        states.append(rot90(states[-1], 1 if clockwise else 3))
    panel, gap = 130, 100
    W = 40 + len(states) * panel + (len(states) - 1) * gap
    img = Image.new("RGB", (W, 236), BG)
    d = ImageDraw.Draw(img)
    font = _font(16)
    for i, s in enumerate(states):
        h, w = extent(s)
        x0 = 20 + i * (panel + gap) + (panel - w * 32) // 2
        draw_cells(d, s, x0, 140 - h * 16, 32, GRAY)
        if i < len(states) - 1:
            _arrow(d, x0 + w * 32 + 30 + gap // 2, 130, "90° right" if clockwise else "90° left", clockwise, font)
    return img


def fit_square(img, size=512):
    """Letterbox onto a fixed square canvas so every intermediate encodes to the same token count."""
    scale = min(size / img.width, size / img.height)
    resized = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), BG)
    canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return canvas


def render_placed(rng, cells, k_pos):
    """Single panel with the imagined final shape at one of k_pos fixed placements."""
    n, cell = 8, 32
    img = Image.new("RGB", (n * cell + 40, n * cell + 40), BG)
    d = ImageDraw.Draw(img)
    draw_grid(d, 20, 20, n, cell)
    h, w = extent(cells)
    slots = [((n - h) // 2, (n - w) // 2), (0, 0), (0, n - w), (n - h, 0), (n - h, n - w), (0, (n - w) // 2), (n - h, (n - w) // 2), ((n - h) // 2, 0)]
    slot = rng.randrange(k_pos)
    r0, c0 = slots[slot]
    draw_cells(d, [(r + r0, c + c0) for r, c in cells], 20, 20, cell, GRAY)
    return img, slot


# ---------------------------------------------------------------------------
# Samples
# ---------------------------------------------------------------------------

QUESTION = (
    "Image (A) is to image (B) as image (C) is to which of the following options?\n"
    "The transformation from (A) to (B) is: {angle}° clockwise rotation.\n"
    "Note: the colours of the options are random and irrelevant — answer based on shape only.\n"
    "Options:\n(a) Option a\n(b) Option b\n(c) Option c\n(d) Option d"
)


def make_sample(rng, sid, pool_a, pool_c, path, k_pos, img_dir):
    a, c = rng.sample(pool_a, 1)[0], rng.sample(pool_c, 1)[0]
    while c == a:
        c = rng.choice(pool_c)
    a = rot90(a, rng.randrange(4))
    c = rot90(c, rng.randrange(4))
    step = rng.choice((1, 2, 3))  # quarter turns clockwise
    b = rot90(a, step)
    answer_cells = rot90(c, step)
    turns = [0, 1, 2, 3]
    rng.shuffle(turns)
    options = [rot90(c, t) for t in turns]
    answer = "abcd"[options.index(answer_cells)]
    color = rng.choice(PALETTE)

    problem = render_problem(rng, a, b, c, options, color)
    if path == "none":
        inter, slot = render_placed(rng, answer_cells, k_pos)
        k, mode = k_pos, f"pos{slot}"
    else:
        clockwise = path == "cw" or rng.random() < 0.5
        turns_drawn = step if clockwise else 4 - step
        inter = render_strip(c, turns_drawn, clockwise)
        k, mode = (1 if path == "cw" else 2), ("cw" if clockwise else "ccw")

    img_rel, inter_rel = f"images/{sid:06d}.png", f"images/intermediate_{sid:06d}.png"
    problem.save(os.path.join(img_dir, os.path.basename(img_rel)))
    fit_square(inter).save(os.path.join(img_dir, os.path.basename(inter_rel)))
    angle = 90 * step
    post = ["", "", "", ""]
    post["abcd".index(answer)] = f"The shape here is consistent with rotating the query object {angle}° clockwise as shown in A→B."
    return {
        "sample_id": sid,
        "img_path": img_rel,
        "question": QUESTION.format(angle=angle),
        "answer": answer,
        "reasoning_traces": {
            "pre_visual_text_think": f"The reference pair shows a {angle}° clockwise rotation. Applying that same rotation to the query object in my mind,",
            "intermediate_img_path": inter_rel,
            "post_visual_text_think": post,
            "text_think": f"The {angle}° clockwise rotation seen in A→B, when applied to the query, gives option ({answer}).",
            "answer": answer,
        },
        "dataset": "imaginebench_rotation",
        "transform_type": "rotation",
        "transform_description": f"{angle}° clockwise rotation",
        "shape_A_name": "".join(f"{r}{c}" for r, c in canonical(a)),
        "shape_C_name": "".join(f"{r}{c}" for r, c in canonical(c)),
        "ambiguity_k": k,
        "intermediate_mode": mode,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--path", choices=("cw", "both", "none"), default="cw")
    p.add_argument("--k_pos", type=int, default=1)
    p.add_argument("--n_train", type=int, default=4000)
    p.add_argument("--n_eval", type=int, default=400)
    p.add_argument("--n_ood", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sample_seed", type=int, default=None,
                   help="draw samples from this seed, keeping --seed's shape split: a fresh test set for a model trained on --seed")
    args = p.parse_args()
    assert 1 <= args.k_pos <= 8

    rng = random.Random(args.seed)
    pool = shape_pool()
    rng.shuffle(pool)
    n_ood = max(4, len(pool) // 6)
    ood_c, id_c = pool[:n_ood], pool[n_ood:]  # query shapes never seen in training
    if args.sample_seed is not None:
        rng = random.Random(args.sample_seed)
    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)

    sid = 0
    splits = {"train": (args.n_train, id_c), "eval": (args.n_eval, id_c), "held_out": (args.n_ood, ood_c)}
    for split, (n, pool_c) in splits.items():
        records = []
        for _ in range(n):
            records.append(make_sample(rng, sid, id_c, pool_c, args.path, args.k_pos, img_dir))
            sid += 1
        with open(os.path.join(args.out, f"{split}.json"), "w") as f:
            json.dump(records, f)
        print(split, len(records))
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump({**vars(args), "n_shapes": len(pool), "n_ood_shapes": n_ood}, f, indent=2)


if __name__ == "__main__":
    main()
