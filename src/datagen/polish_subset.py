"""Pick a small balanced subset of an SFT file: real photos first for Part 2, portal-format pairs plus real photos for Part 1."""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path


def pick(rows: list[dict], p1_pairs: int, p1_real: int, p2_real: int, p2_other: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        real = str(r.get("source", "")).startswith("public_")
        if r["task"].startswith("part1"):
            groups["p1_real" if real else "p1_pairs" if "p1_pairs" in str(r.get("source")) else "skip"].append(r)
        else:
            groups["p2_real" if real else "p2_other"].append(r)
    out: list[dict] = []
    for name, n in (("p1_pairs", p1_pairs), ("p1_real", p1_real), ("p2_real", p2_real), ("p2_other", p2_other)):
        out += rng.sample(groups[name], min(n, len(groups[name])))
    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    for k, v in (("p1-pairs", 450), ("p1-real", 250), ("p2-real", 600), ("p2-other", 300), ("seed", 2036)):
        ap.add_argument(f"--{k}", type=int, default=v)
    a = ap.parse_args()
    rows = [json.loads(x) for x in Path(a.input).read_text(encoding="utf-8").splitlines() if x.strip()]
    out = pick(rows, a.p1_pairs, a.p1_real, a.p2_real, a.p2_other, a.seed)
    Path(a.output).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    real = sum(str(r.get("source", "")).startswith("public_") for r in out)
    print(json.dumps({"rows": len(out), "real_share": round(real / len(out), 3), "by_task": collections.Counter(r["task"] for r in out)}))


if __name__ == "__main__":
    main()
