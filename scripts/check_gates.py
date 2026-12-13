"""Print the hard local gates for one eval tag; exit 1 if any gate fails."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def check_gates(prefix: str) -> list[tuple[str, float, bool]]:
    rep = {s: json.loads(Path(f"{prefix}_{s}.json").read_text(encoding="utf-8")) for s in ("golden", "unseen", "stress")}
    g, u = rep["golden"]["summary"], rep["unseen"]["summary"]
    rows = [
        ("golden final >= 0.930", g["final_score"], g["final_score"] >= 0.930),
        ("unseen short_string_acc >= 0.970", (v := rep["unseen"]["failure_buckets"]["short_string_acc"]), v >= 0.970),
        ("unseen P1 >= 0.965", u["score_p1"], u["score_p1"] >= 0.965),
        ("unseen P2 >= 0.945", u["score_p2"], u["score_p2"] >= 0.945),
    ]
    for s, r in rep.items():
        rows.append((f"{s} valid_json == 1", r["summary"]["valid_json_rate"], r["summary"]["valid_json_rate"] == 1.0))
        rows.append((f"{s} truncated == 0", r["summary"]["truncated_json_count"], r["summary"]["truncated_json_count"] == 0))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prefix", help="e.g. outputs/dpo_nll")
    rows = check_gates(ap.parse_args().prefix)
    for name, val, ok in rows:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {val:.4f}")
    raise SystemExit(0 if all(r[2] for r in rows) else 1)


if __name__ == "__main__":
    main()
