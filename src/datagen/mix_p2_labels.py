"""Corpus mixer: replace N ordinary synthetic Part-2 rows of the base pool with label-transliteration rows."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

REPLACEABLE = ("synthetic", "synthetic_v3", "synthetic_patch")


def mix(base: list[dict], new: list[dict], seed: int = 2018) -> list[dict]:
    """Same size as `base`; real photos, Part-1 rows, negatives and counterfactuals are never dropped."""
    pool = [i for i, r in enumerate(base) if r["source"] in REPLACEABLE and r["task"].startswith("part2")]
    if len(pool) < len(new):
        raise ValueError(f"only {len(pool)} replaceable rows for {len(new)} new rows")
    drop = set(random.Random(seed).sample(pool, len(new)))
    return [r for i, r in enumerate(base) if i not in drop] + new


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base, new = ([json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines()] for p in (a.base, a.new))
    rows = mix(base, new)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    real = sum(r["source"].startswith("public") for r in rows)
    print(f"{len(rows)} rows, real {real} ({real / len(rows):.1%}),", Counter(r["task"][:5] for r in rows))


if __name__ == "__main__":
    main()
