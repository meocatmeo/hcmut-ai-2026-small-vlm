"""A/B diff & regression gate comparing two evaluated runs (inspired by Zalophobia's compare_arms)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .error_analyzer import analyze_errors


def _load_records_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _opt_delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return float(b - a)


def compare_run_records(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    label_a: str = "run_a",
    label_b: str = "run_b",
    eps: float = 1e-6,
    top_k: int = 15,
) -> dict[str, Any]:
    """Compare two sets of evaluated sample records aligned by sample_id."""
    rep_a = analyze_errors(records_a)
    rep_b = analyze_errors(records_b)

    map_a = {str(r["sample_id"]): r for r in records_a}
    map_b = {str(r["sample_id"]): r for r in records_b}
    common_ids = [sid for sid in map_a if sid in map_b]

    improved: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    unchanged_count = 0

    for sid in common_ids:
        ra, rb = map_a[sid], map_b[sid]
        sa = float(ra.get("metrics", {}).get("score", 0.0))
        sb = float(rb.get("metrics", {}).get("score", 0.0))
        diff = sb - sa
        entry = {
            "sample_id": sid,
            "task": rb.get("task", ra.get("task", "")),
            "domain": rb.get("domain", ra.get("domain", "")),
            "difficulty": rb.get("difficulty", ra.get("difficulty", "")),
            "score_a": sa,
            "score_b": sb,
            "delta": diff,
        }
        if diff > eps:
            improved.append(entry)
        elif diff < -eps:
            regressed.append(entry)
        else:
            unchanged_count += 1

    improved.sort(key=lambda x: x["delta"], reverse=True)
    regressed.sort(key=lambda x: x["delta"])

    sa_sum, sb_sum = rep_a["summary"], rep_b["summary"]
    fba, fbb = rep_a["failure_buckets"], rep_b["failure_buckets"]

    deltas = {
        "final_score": sb_sum["final_score"] - sa_sum["final_score"],
        "score_p1": sb_sum["score_p1"] - sa_sum["score_p1"],
        "score_p2": sb_sum["score_p2"] - sa_sum["score_p2"],
        "score_p2_f1_schema": sb_sum["score_p2_f1_schema"] - sa_sum["score_p2_f1_schema"],
        "score_p2_f1_pair": sb_sum["score_p2_f1_pair"] - sa_sum["score_p2_f1_pair"],
        "valid_json_rate": sb_sum["valid_json_rate"] - sa_sum["valid_json_rate"],
        "null_hallucination_rate": fbb["null_hallucination_rate"] - fba["null_hallucination_rate"],
        "is_total_valid_acc": _opt_delta(fba["is_total_valid_acc"], fbb["is_total_valid_acc"]),
        "negative_empty_acc": _opt_delta(fba["negative_empty_acc"], fbb["negative_empty_acc"]),
        "short_string_misses": fbb["short_string_misses"] - fba["short_string_misses"],
        "key_only_mismatch_count": fbb["key_only_mismatch_count"] - fba["key_only_mismatch_count"],
    }

    return {
        "label_a": label_a,
        "label_b": label_b,
        "aligned_samples": len(common_ids),
        "counts": {
            "improved": len(improved),
            "regressed": len(regressed),
            "unchanged": unchanged_count,
        },
        "summary_a": sa_sum,
        "summary_b": sb_sum,
        "deltas": deltas,
        "top_improvements": improved[:top_k],
        "top_regressions": regressed[:top_k],
    }


def format_comparison_report(comp: dict[str, Any]) -> str:
    """Format A/B run comparison into a crisp console summary."""
    sa, sb, d = comp["summary_a"], comp["summary_b"], comp["deltas"]
    c = comp["counts"]
    lines = [
        f"=== A/B RUN COMPARISON: {comp['label_a']}  vs  {comp['label_b']} ===",
        f"Aligned samples : {comp['aligned_samples']} | improved={c['improved']} | regressed={c['regressed']} | unchanged={c['unchanged']}",
        f"Final Score     : {sa['final_score']:.4f} -> {sb['final_score']:.4f} ({d['final_score']:+.4f})",
        f"Part 1 Score    : {sa['score_p1']:.4f} -> {sb['score_p1']:.4f} ({d['score_p1']:+.4f})",
        f"Part 2 Score    : {sa['score_p2']:.4f} -> {sb['score_p2']:.4f} ({d['score_p2']:+.4f})",
        f"P2 F1_schema    : {sa['score_p2_f1_schema']:.4f} -> {sb['score_p2_f1_schema']:.4f} ({d['score_p2_f1_schema']:+.4f})",
        f"P2 F1_pair      : {sa['score_p2_f1_pair']:.4f} -> {sb['score_p2_f1_pair']:.4f} ({d['score_p2_f1_pair']:+.4f})",
        f"Valid JSON Rate : {sa['valid_json_rate']:.4f} -> {sb['valid_json_rate']:.4f} ({d['valid_json_rate']:+.4f})",
        f"Null Halluc Diff: {d['null_hallucination_rate']:+.2%} | Short<10 Miss Diff: {d['short_string_misses']:+d} | P2 Key Mismatch Diff: {d['key_only_mismatch_count']:+d}",
    ]
    if comp["top_regressions"]:
        lines.append("")
        lines.append("--- Top Regressions ---")
        for r in comp["top_regressions"][:5]:
            lines.append(f"  {r['sample_id']} ({r['task']}, {r['domain']}): {r['score_a']:.4f} -> {r['score_b']:.4f} ({r['delta']:+.4f})")
    if comp["top_improvements"]:
        lines.append("")
        lines.append("--- Top Improvements ---")
        for r in comp["top_improvements"][:5]:
            lines.append(f"  {r['sample_id']} ({r['task']}, {r['domain']}): {r['score_a']:.4f} -> {r['score_b']:.4f} ({r['delta']:+.4f})")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="A/B compare two evaluated .records.jsonl runs.")
    parser.add_argument("--run-a", type=str, required=True, help="Baseline .records.jsonl")
    parser.add_argument("--run-b", type=str, required=True, help="Candidate .records.jsonl")
    parser.add_argument("--label-a", type=str, default="baseline")
    parser.add_argument("--label-b", type=str, default="candidate")
    parser.add_argument("--max-regressions", type=int, default=None, help="Fail if regressed > limit or final_score drops.")
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    rec_a = _load_records_jsonl(args.run_a)
    rec_b = _load_records_jsonl(args.run_b)
    comp = compare_run_records(rec_a, rec_b, label_a=args.label_a, label_b=args.label_b)
    print(format_comparison_report(comp))

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(comp, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.max_regressions is not None:
        failed = False
        if comp["deltas"]["final_score"] < -1e-6:
            print(f"[GATE FAIL] final_score dropped by {comp['deltas']['final_score']:+.4f}")
            failed = True
        if comp["counts"]["regressed"] > args.max_regressions:
            print(f"[GATE FAIL] regressed={comp['counts']['regressed']} > max_regressions={args.max_regressions}")
            failed = True
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
