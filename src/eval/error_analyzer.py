"""Diagnostic error breakdown tailored to BTC's Hybrid Rulebook and ANLS >= 0.9 rules."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from .scorer import _align_flatten, _norm_val, evaluate_predictions, values_match


def analyze_errors(records: list[dict[str, Any]], top_k_worst: int = 10) -> dict[str, Any]:
    """Analyze prediction failures by task, domain, difficulty, challenge, and error bucket."""
    summary = evaluate_predictions(records)

    by_difficulty: dict[str, list[float]] = defaultdict(list)
    by_domain: dict[str, list[float]] = defaultdict(list)
    by_challenge: dict[str, list[float]] = defaultdict(list)
    p2_f1_schema: list[float] = []
    p2_f1_pair: list[float] = []

    null_total = 0
    null_hallucinations = 0
    neg_total = 0
    neg_correct = 0
    total_valid_checks = 0
    total_valid_correct = 0
    short_string_total = 0
    short_string_misses = 0
    truncated_outputs = 0
    key_only_mismatches: list[dict[str, Any]] = []

    for rec in records:
        score = float(rec.get("metrics", {}).get("score", 0.0))
        task = rec.get("task", "")
        raw_out = str(rec.get("raw_output", "") or "")
        pred_dict = rec.get("pred_dict") or {}
        gt_dict = rec.get("gt_dict") or {}

        if raw_out and not rec.get("valid_json", False):
            stripped = raw_out.strip()
            if not stripped.endswith("}"):
                truncated_outputs += 1

        if rec.get("difficulty"):
            by_difficulty[str(rec["difficulty"])].append(score)
        if rec.get("domain"):
            by_domain[str(rec["domain"])].append(score)
        for ch in rec.get("challenges") or []:
            by_challenge[str(ch)].append(score)

        if task == "part2_schema_induction":
            p2_f1_schema.append(float(rec.get("metrics", {}).get("f1_schema", 0.0)))
            p2_f1_pair.append(float(rec.get("metrics", {}).get("f1_pair", 0.0)))

        # Empty negative doc check
        if task == "part2_schema_induction" and isinstance(gt_dict, dict) and len(gt_dict) == 0:
            neg_total += 1
            if isinstance(pred_dict, dict) and len(pred_dict) == 0 and rec.get("valid_json", False):
                neg_correct += 1

        # Leaf-level diagnostics
        if isinstance(gt_dict, dict) and gt_dict:
            pf, gf = _align_flatten(pred_dict if isinstance(pred_dict, dict) else {}, gt_dict)
            for k, gv in gf.items():
                if gv is None:
                    null_total += 1
                    if k in pf and pf[k] is not None:
                        null_hallucinations += 1
                elif isinstance(gv, bool) or k.endswith("is_total_valid"):
                    total_valid_checks += 1
                    if k in pf and values_match(pf[k], gv):
                        total_valid_correct += 1
                else:
                    gs = str(_norm_val(gv))
                    if len(gs) < 10:
                        short_string_total += 1
                        if k not in pf or not values_match(pf[k], gv):
                            short_string_misses += 1
            for k, pv in pf.items():
                if k not in gf and pv is not None:
                    null_total += 1
                    null_hallucinations += 1

            # Diagnose Part 2 key naming errors (value exists in pred with different key)
            if task == "part2_schema_induction":
                missing_keys = [k for k in gf.keys() if k not in pf]
                extra_keys = [k for k in pf.keys() if k not in gf]
                for mk in missing_keys:
                    gv = gf[mk]
                    if gv is None:
                        continue
                    for ek in extra_keys:
                        if values_match(pf[ek], gv):
                            key_only_mismatches.append(
                                {
                                    "sample_id": rec.get("sample_id"),
                                    "expected_key": mk,
                                    "predicted_key": ek,
                                    "value": gv,
                                }
                            )
                            break

    worst = sorted(
        records,
        key=lambda r: float(r.get("metrics", {}).get("score", 0.0)),
    )[:top_k_worst]

    return {
        "summary": {
            **summary,
            "score_p2_f1_schema": float(np.mean(p2_f1_schema)) if p2_f1_schema else 0.0,
            "score_p2_f1_pair": float(np.mean(p2_f1_pair)) if p2_f1_pair else 0.0,
            "truncated_json_count": truncated_outputs,
        },
        "failure_buckets": {
            "null_total": null_total,
            "null_hallucinations": null_hallucinations,
            "null_hallucination_rate": (null_hallucinations / null_total) if null_total else 0.0,
            "negative_empty_total": neg_total,
            "negative_empty_acc": (neg_correct / neg_total) if neg_total else None,
            "is_total_valid_total": total_valid_checks,
            "is_total_valid_acc": (total_valid_correct / total_valid_checks) if total_valid_checks else None,
            "short_string_total": short_string_total,
            "short_string_misses": short_string_misses,
            "short_string_acc": (1.0 - short_string_misses / short_string_total) if short_string_total else None,
            "key_only_mismatch_count": len(key_only_mismatches),
            "key_only_mismatch_examples": key_only_mismatches[:15],
        },
        "by_difficulty": {k: float(np.mean(v)) for k, v in sorted(by_difficulty.items())},
        "by_challenge": {k: float(np.mean(v)) for k, v in sorted(by_challenge.items())},
        "by_domain": {k: float(np.mean(v)) for k, v in sorted(by_domain.items())},
        "worst_samples": [
            {
                "sample_id": w.get("sample_id"),
                "task": w.get("task"),
                "domain": w.get("domain"),
                "difficulty": w.get("difficulty"),
                "score": float(w.get("metrics", {}).get("score", 0.0)),
                "valid_json": bool(w.get("valid_json", False)),
            }
            for w in worst
        ],
    }


def format_error_report(report: dict[str, Any]) -> str:
    """Format diagnostic error report into a readable summary string."""
    s = report["summary"]
    fb = report["failure_buckets"]
    lines = [
        "=== BTC OFFICIAL SCORE & DIAGNOSTIC REPORT ===",
        f"Samples        : {s['num_samples']}",
        f"Final Score    : {s['final_score']:.4f} (0.4*P1 + 0.6*P2)",
        f"Part 1 Score   : {s['score_p1']:.4f}",
        f"Part 2 Score   : {s['score_p2']:.4f} (F1_schema={s['score_p2_f1_schema']:.4f}, F1_pair={s['score_p2_f1_pair']:.4f})",
        f"Valid JSON Rate: {s['valid_json_rate']:.4f} (truncated={s['truncated_json_count']})",
        "",
        "--- Failure Buckets ---",
        f"Null Hallucinations : {fb['null_hallucinations']}/{fb['null_total']} ({fb['null_hallucination_rate']:.2%})",
        f"Negative {{}} Acc     : {fb['negative_empty_acc']}" if fb["negative_empty_acc"] is not None else "Negative {} Acc     : N/A",
        f"is_total_valid Acc  : {fb['is_total_valid_acc']}" if fb["is_total_valid_acc"] is not None else "is_total_valid Acc  : N/A",
        f"Short String (<10)  : {fb['short_string_misses']}/{fb['short_string_total']} misses",
        f"P2 Key-Only Mismatch: {fb['key_only_mismatch_count']}",
    ]
    if report["by_difficulty"]:
        lines.append("")
        lines.append("--- By Difficulty ---")
        for k, v in report["by_difficulty"].items():
            lines.append(f"  {k}: {v:.4f}")
    if report["by_challenge"]:
        lines.append("")
        lines.append("--- By Challenge ---")
        for k, v in report["by_challenge"].items():
            lines.append(f"  {k}: {v:.4f}")
    if report["worst_samples"]:
        lines.append("")
        lines.append("--- Worst Samples ---")
        for w in report["worst_samples"][:5]:
            lines.append(f"  {w['sample_id']} ({w['task']}, {w['domain']}, {w['difficulty']}): {w['score']:.4f} | valid={w['valid_json']}")
    return "\n".join(lines)
