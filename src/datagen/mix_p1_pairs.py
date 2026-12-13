"""Corpus mixer: replace N ordinary synthetic Part-1 rows with Part-1 image pairs. Size, real photos and Part-2 rows stay the same."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

REPLACEABLE = ("synthetic", "synthetic_v3", "synthetic_patch")


def mix(base: list[dict], new: list[dict], seed: int = 2021, n_drop: int | None = None) -> list[dict]:
    n_drop = len(new) if n_drop is None else n_drop
    pool = [i for i, r in enumerate(base) if r["source"] in REPLACEABLE and r["task"].startswith("part1")]
    if len(pool) < n_drop:
        raise ValueError(f"only {len(pool)} replaceable rows, asked to drop {n_drop}")
    drop = set(random.Random(seed).sample(pool, n_drop))
    return [r for i, r in enumerate(base) if i not in drop] + new


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop", type=int, default=None, help="rows to replace; default: as many as are added")
    a = ap.parse_args()
    read = lambda p: [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines()]
    rows = mix(read(a.base), [r for p in a.new for r in read(p)], n_drop=a.drop)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    real = sum(r["source"].startswith("public") for r in rows)
    print(f"{len(rows)} rows, real {real} ({real / len(rows):.1%}),", Counter(r["task"][:5] for r in rows))


if __name__ == "__main__":
    main()
