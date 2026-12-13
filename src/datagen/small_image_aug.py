"""Assign readable small-image sizes to a share of SFT rows.

The vanilla Qwen3-VL processor only upscales images below 65,536 px, while the model was trained with a 262,144 px
floor. Rows selected here carry `resize_to`, which the collator applies to the (dirty) training image only, so the
audit trail stays in the JSONL and no image copies are written. An image is only shrunk as far as its printed text
stays at least `min_text_px` tall; images whose text would become unreadable keep their original size.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.datagen.build_sft_data import _assert_no_val_leakage

NATIVE_MIN_PIXELS = 65536


def text_height_px(img: Image.Image) -> float | None:
    """Lower-quartile height of glyph-like connected components, or None if too few are found."""
    from scipy import ndimage

    gray = np.asarray(img.convert("L"), dtype=np.float32)
    local = ndimage.uniform_filter(gray, size=31)
    best: np.ndarray = np.array([])
    for mask in (gray < local - 18, gray > local + 18):
        lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
        if n == 0:
            continue
        area = np.bincount(lab.ravel())[1:]
        box = ndimage.find_objects(lab)
        h = np.array([b[0].stop - b[0].start for b in box])
        w = np.array([b[1].stop - b[1].start for b in box])
        fill = area / (h * w)
        ok = (h >= 5) & (h <= gray.shape[0] * 0.12) & (w >= 2) & (w <= 2.2 * h) & (w >= 0.25 * h) & (fill > 0.2) & (fill < 0.9)
        if ok.sum() > best.size:
            best = h[ok]
    return float(np.percentile(best, 25)) if best.size >= 12 else None


def choose_size(
    size: tuple[int, int], text_px: float | None, rng: random.Random, lo: int, hi: int, min_text_px: float
) -> tuple[int, int] | None:
    """Log-uniform target area in [lo, hi] that keeps text readable; None if the image cannot be shrunk."""
    w, h = size
    area = w * h
    if text_px is None:
        return None
    floor = max(lo, area * (min_text_px / text_px) ** 2)
    ceil = min(hi, area * 0.8)
    if floor > ceil:
        return None
    scale = math.sqrt(math.exp(rng.uniform(math.log(floor), math.log(ceil))) / area)
    return max(32, round(w * scale)), max(32, round(h * scale))


def assign_small_sizes(
    rows: list[dict[str, Any]], share: float, lo: int, hi: int, min_text_px: float, seed: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return rows with `resize_to` on about `share` of them, drawn at random from the images that can be shrunk."""
    rng = random.Random(seed)
    info: dict[str, tuple[tuple[int, int], float | None]] = {}
    for r in rows:
        p = r["images"][0]
        if p not in info:
            with Image.open(p) as im:
                info[p] = (im.size, text_height_px(im))
    eligible: dict[int, tuple[int, int]] = {}
    for i, r in enumerate(rows):
        target = choose_size(*info[r["images"][0]], rng, lo, hi, min_text_px)
        if target:
            eligible[i] = target
    picked = set(rng.sample(sorted(eligible), min(len(eligible), round(share * len(rows)))))
    out = [{**r, "resize_to": list(eligible[i])} if i in picked else dict(r) for i, r in enumerate(rows)]
    areas = np.array([eligible[i][0] * eligible[i][1] for i in picked]) if picked else np.array([0])
    stats = {
        "rows": len(rows), "eligible": len(eligible), "shrunk": len(picked), "share": len(picked) / max(1, len(rows)),
        "native_below_262144": sum(a * b < 262144 for (a, b), _ in (info[r["images"][0]] for r in rows)),
        "shrunk_px_p5_p50_p95": [int(x) for x in np.percentile(areas, [5, 50, 95])],
        "shrunk_below_262144": int((areas < 262144).sum()),
        "shrunk_by_task": {t: sum(rows[i].get("task") == t for i in picked) for t in {r.get("task") for r in rows}},
    }
    return out, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="train_sft.jsonl")
    ap.add_argument("--output", required=True)
    ap.add_argument("--share", type=float, default=0.35)
    ap.add_argument("--min-area", type=int, default=100_000)
    ap.add_argument("--max-area", type=int, default=350_000)
    ap.add_argument("--min-text-px", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=2032)
    ap.add_argument("--check-no-leak-against", nargs="+", required=True)
    args = ap.parse_args()
    for p in args.check_no_leak_against:
        if not Path(p).is_file():
            raise FileNotFoundError(p)
    rows = [json.loads(line) for line in Path(args.input).open(encoding="utf-8") if line.strip()]
    _assert_no_val_leakage(
        [{"sample_id": r.get("sample_id"), "image_path": r["images"][0]} for r in rows], args.check_no_leak_against
    )
    out, stats = assign_small_sizes(rows, args.share, args.min_area, args.max_area, args.min_text_px, args.seed)
    Path(args.output).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
