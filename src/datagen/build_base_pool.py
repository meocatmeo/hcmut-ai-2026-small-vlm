"""Rebuild the 4,440-row base raw corpus (fixed seed, order and caps)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def _load(path: str) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_pool(seed: int = 2032) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    v3 = _load("data/patch_v3/v3_train_raw.jsonl")
    v2 = _load("data/patch_v2/surgical_raw.jsonl")
    rng.shuffle(v2)
    v1 = _load("data/train_v1/train_raw.jsonl")
    p1_v1 = [r for r in v1 if r["task"] == "part1_schema_guided"]
    p2_v1 = [r for r in v1 if r["task"] == "part2_schema_induction"]
    rng.shuffle(p1_v1)
    rng.shuffle(p2_v1)
    pub1 = _load("data/public_real/public_part1_raw.jsonl")
    pubx = _load("data/public_real_extra/public_extra_p1_raw.jsonl")
    rng.shuffle(pub1)
    rng.shuffle(pubx)
    buckets = [
        ("v3", v3),
        ("v2", v2[:500]),
        ("v1_p1", p1_v1[:450]),
        ("v1_p2", p2_v1[:850]),
        ("pub1", pub1[:550]),
        ("pubx", pubx[:650]),
    ]
    seen: set[str] = set()
    merged: list[dict[str, Any]] = []
    for name, rows in buckets:
        for r in rows:
            sid = str(r.get("sample_id", ""))
            if sid in seen:
                sid = f"{name}_{sid}"
                r["sample_id"] = sid
            seen.add(sid)
            r["micro_think"] = ""
            merged.append(r)
        print(f"Included {len(rows)} rows from {name}")
    return merged


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", default="data/base_pool/combined_raw.jsonl")
    args = ap.parse_args()
    rows = build_pool()
    missing = [r["image_path"] for r in rows if not Path(r["image_path"]).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[:3]}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Total rows: {len(rows)} -> {out}")


if __name__ == "__main__":
    main()
