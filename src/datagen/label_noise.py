"""Guards that keep mislabeled real-photo rows out of on-policy preference pairs.

On-policy mining treats ground truth as `chosen`. Public real-photo labels (notably MC-OCR) often say
`null` for fields that are clearly printed, so a correct model answer would be mined as a "mistake".
"""

from __future__ import annotations

import json
from typing import Any

from src.eval.scorer import _align_flatten, _norm_val, flatten_leaves, parse_model_output, values_match

# Fields that are printed on practically every document of the domain: a null label is annotation noise.
ALWAYS_PRINTED_KEYS: dict[str, tuple[str, ...]] = {
    "public_vietnamese_mcocr": ("ten_cua_hang", "dia_chi", "ngay_gio", "tong_tien"),
    "public_vietnamese_invoices": ("sohoadon", "kho", "diachikho", "ngaynhapkho", "nguoigiao", "tong"),
}


def is_real_photo_row(row: dict[str, Any]) -> bool:
    """True for rows imported from public real-document datasets."""
    return str(row.get("domain", "")).startswith("public_")


def has_null_on_printed_field(row: dict[str, Any]) -> bool:
    """True if a real-photo label is null for a requested field its domain always prints."""
    gt = json.loads(row["ground_truth_json"])
    return any(k in gt and gt[k] is None for k in ALWAYS_PRINTED_KEYS.get(str(row.get("domain", "")), ()))


def rollouts_contradict_label(texts: list[str], gt: dict[str, Any]) -> bool:
    """True if every rollout agrees on the same non-null leaf value that the label rejects."""
    if len(texts) < 2:
        return False
    flats: list[dict[str, Any]] = []
    for txt in texts:
        pred, valid = parse_model_output(txt)
        if not valid:
            return False
        pf, _ = _align_flatten(pred, gt)
        flats.append(pf)
    # _align_flatten omits a null label once a value is predicted, so walk the label's own leaves instead.
    for key, gv in flatten_leaves(gt).items():
        vals = [_norm_val(pf.get(key)) for pf in flats]
        if vals[0] is not None and all(v == vals[0] for v in vals) and not values_match(vals[0], gv):
            return True
    return False
