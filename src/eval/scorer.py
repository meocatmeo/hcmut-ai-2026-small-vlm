"""Exact official BTC scorer, Hungarian table matcher, and RLVR reward function."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    from rapidfuzz.distance import Levenshtein as _RFLevenshtein

    def _levenshtein_distance(a: str, b: str) -> int:
        return int(_RFLevenshtein.distance(a, b))

except Exception:

    def _levenshtein_distance(a: str, b: str) -> int:
        """Pure-Python Wagner-Fischer Levenshtein edit distance fallback."""
        if a == b:
            return 0
        if len(a) < len(b):
            a, b = b, a
        if not b:
            return len(a)
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, start=1):
            curr = [i]
            for j, cb in enumerate(b, start=1):
                cost = 0 if ca == cb else 1
                curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
            prev = curr
        return prev[-1]


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def normalize_key(text: str) -> str:
    """Official BTC key normalization function for Part 2 (Schema Induction)."""
    if not text:
        return ""
    s = str(text).strip().lower().replace("đ", "d").replace("Đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_")


def parse_model_output(raw_text: str) -> tuple[dict[str, Any], bool]:
    """Strip optional <think> block and code fence, then parse the final JSON object."""
    if not raw_text or not isinstance(raw_text, str):
        return {}, False
    text = _THINK_RE.sub("", raw_text).strip()
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    sliced = text[text.find("{") : text.rfind("}") + 1] if "{" in text and "}" in text else ""
    for candidate in (text, sliced):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj, True
        except Exception:
            pass
    return {}, False


def _norm_val(v: Any) -> Any:
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return str(v)
    return re.sub(r"\s+", " ", str(v)).strip()


def values_match(p: Any, g: Any, threshold: float = 0.9) -> bool:
    """Exact official BTC leaf matching (null, boolean, or ANLS >= 0.9)."""
    p, g = _norm_val(p), _norm_val(g)
    if g is None:
        return p is None
    if p is None:
        return False
    if isinstance(g, bool):
        return p == g if isinstance(p, bool) else (str(p).lower() == str(g).lower())
    ps, gs = str(p), str(g)
    if ps == gs:
        return True
    ml = max(len(ps), len(gs))
    return (1.0 - _levenshtein_distance(ps, gs) / ml) >= threshold if ml > 0 else True


def _align_flatten(pred: Any, gt: Any, prefix: str = "") -> tuple[dict[str, Any], dict[str, Any]]:
    """Flatten nested dicts/lists while aligning List[Dict] tables via Hungarian matching."""
    pf: dict[str, Any] = {}
    gf: dict[str, Any] = {}
    if isinstance(gt, dict):
        pd = pred if isinstance(pred, dict) else {}
        for k in list(gt.keys()) + [x for x in pd.keys() if x not in gt]:
            path = f"{prefix}.{k}" if prefix else str(k)
            a, b = _align_flatten(pd.get(k), gt.get(k), path)
            pf.update(a)
            gf.update(b)
        return pf, gf
    if isinstance(gt, list):
        pl = pred if isinstance(pred, list) else []
        if all(isinstance(x, dict) for x in gt) and all(isinstance(x, dict) for x in pl) and pl and gt:
            sim = np.zeros((len(pl), len(gt)))
            for i, pr in enumerate(pl):
                for j, gr in enumerate(gt):
                    ks = set(gr.keys())
                    sim[i, j] = sum(1 for k in ks if k in pr and values_match(pr[k], gr[k])) / max(len(ks), len(pr), 1)
            ri, ci = linear_sum_assignment(-sim)
            mp, mg = set(ri.tolist()), set(ci.tolist())
            for r, c in zip(ri, ci):
                a, b = _align_flatten(pl[r], gt[c], f"{prefix}[{c}]")
                pf.update(a)
                gf.update(b)
            for j in range(len(gt)):
                if j not in mg:
                    _, b = _align_flatten(None, gt[j], f"{prefix}[{j}]")
                    gf.update(b)
            for i in range(len(pl)):
                if i not in mp:
                    a, _ = _align_flatten(pl[i], None, f"{prefix}[extra_{i}]")
                    pf.update(a)
            return pf, gf
        for idx in range(max(len(pl), len(gt))):
            a, b = _align_flatten(
                pl[idx] if idx < len(pl) else None,
                gt[idx] if idx < len(gt) else None,
                f"{prefix}[{idx}]",
            )
            pf.update(a)
            gf.update(b)
        return pf, gf
    if pred is not None:
        pf[prefix] = pred
    if gt is not None or (prefix and pred is None):
        if not (gt is None and pred is not None):
            gf[prefix] = gt
    return pf, gf


def flatten_leaves(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten a JSON object cleanly into path -> leaf value for inspection."""
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten_leaves(v, path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            out.update(flatten_leaves(item, f"{prefix}[{idx}]"))
    else:
        out[prefix] = obj
    return out


def score_part1_sample(pred: dict[str, Any], gt: dict[str, Any]) -> dict[str, float]:
    """Official Part 1 scorer: Value F1 across schema leaves."""
    pf, gf = _align_flatten(pred if isinstance(pred, dict) else {}, gt)
    tp = fp = fn = 0
    for k, gv in gf.items():
        if gv is None:
            if k in pf and pf[k] is not None:
                fp += 1
        elif k in pf and pf[k] is not None:
            if values_match(pf[k], gv):
                tp += 1
            else:
                fp += 1
                fn += 1
        else:
            fn += 1
    for k, pv in pf.items():
        if k not in gf and pv is not None:
            fp += 1
    if tp == fp == fn == 0:
        return {"score": 1.0}
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return {"score": (2 * p * r / (p + r)) if (p + r) else 0.0}


def score_part2_sample(pred: dict[str, Any], gt: dict[str, Any]) -> dict[str, float]:
    """Official Part 2 scorer: 0.3 * F1_schema + 0.7 * F1_pair."""
    pd = pred if isinstance(pred, dict) else {}
    if not gt:
        return (
            {"f1_schema": 1.0, "f1_pair": 1.0, "score": 1.0}
            if not pd
            else {"f1_schema": 0.0, "f1_pair": 0.0, "score": 0.0}
        )
    pf, gf = _align_flatten(pd, gt)
    pk, gk = set(pf.keys()), set(gf.keys())
    ktp = len(pk & gk)
    ps, rs = (ktp / len(pk) if pk else 0.0), (ktp / len(gk) if gk else 0.0)
    f1_s = (2 * ps * rs / (ps + rs)) if (ps + rs) else 0.0
    ptp = sum(1 for k in (pk & gk) if values_match(pf[k], gf[k]))
    pp, rp = (ptp / len(pk) if pk else 0.0), (ptp / len(gk) if gk else 0.0)
    f1_p = (2 * pp * rp / (pp + rp)) if (pp + rp) else 0.0
    return {"f1_schema": f1_s, "f1_pair": f1_p, "score": 0.3 * f1_s + 0.7 * f1_p}


def evaluate_predictions(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Official overall competition evaluation summary."""
    p1 = [r["metrics"]["score"] for r in records if r["task"] == "part1_schema_guided"]
    p2 = [r["metrics"]["score"] for r in records if r["task"] == "part2_schema_induction"]
    m1, m2 = (float(np.mean(p1)) if p1 else 0.0), (float(np.mean(p2)) if p2 else 0.0)
    final = 0.4 * m1 + 0.6 * m2 if (p1 and p2) else (m1 or m2)
    valid_rate = float(np.mean([1.0 if r.get("valid_json", False) else 0.0 for r in records])) if records else 0.0
    return {
        "num_samples": len(records),
        "score_p1": m1,
        "score_p2": m2,
        "final_score": final,
        "valid_json_rate": valid_rate,
    }


def _count_null_hallucinations(pred: dict[str, Any], gt: dict[str, Any]) -> int:
    """Count fields where GT is null/absent but prediction invented a non-null value."""
    pf, gf = _align_flatten(pred if isinstance(pred, dict) else {}, gt)
    hallucinations = 0
    for k, gv in gf.items():
        if gv is None and k in pf and pf[k] is not None:
            hallucinations += 1
    for k, pv in pf.items():
        if k not in gf and pv is not None:
            hallucinations += 1
    return hallucinations


def compute_btc_reward(raw_output: str, gt_dict: dict[str, Any], task: str) -> float:
    """Verifiable reward for Stage-2 GRPO/GSPO/DPO aligned directly with BTC scorer."""
    pred_dict, valid = parse_model_output(raw_output)
    if not valid:
        return -0.5

    if task == "part1_schema_guided":
        base_score = score_part1_sample(pred_dict, gt_dict)["score"]
    else:
        base_score = score_part2_sample(pred_dict, gt_dict)["score"]

    # Extra penalty for hallucinating non-null values on null/empty GT fields
    if not gt_dict:
        hallucination_penalty = 1.0 if pred_dict else 0.0
    else:
        n_halluc = _count_null_hallucinations(pred_dict, gt_dict)
        hallucination_penalty = min(1.0, 0.25 * n_halluc)

    return float(base_score + 0.15 - 0.25 * hallucination_penalty)
