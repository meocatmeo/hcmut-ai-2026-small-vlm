"""Build a filtered copy of the ChatGPT-labeled real documents for training (original labels are never modified).

Filters target defects measured on the raw labels: artificial `null` traps (the model already over-predicts null),
unreadable/redacted placeholders, printed labels copied as values, pre-discount/pre-VAT totals, incomplete Part-2
trees for government documents, and (by default) identity cards of real people.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.datagen.build_sft_data import _assert_no_val_leakage
from src.datagen.import_chatgpt_labels import _schema_from_value, _sanitize_part1_value, sanitize_part2_dict
from src.eval.scorer import flatten_leaves, normalize_key, parse_model_output

_PLACEHOLDER_RE = re.compile(
    r"không (?:đọc|rõ|thể đọc)|bị che|che khuất|\[che\]|\.\.\.|…|\*\*|☐|☒|\?(?=\s)|ghi rõ họ", re.IGNORECASE
)
_TRAP_NULL_RE = re.compile(r"phone|^tel$|fax|e?mail|tax_id|tax_code|^patient_(?:name|id|code|address)$|^address$")
_LABELS_AS_VALUES = frozenset({"y_bac_si_dieu_tri", "bac_si_dieu_tri", "ma_so_nguoi_benh", "benh_nhan_ky_nhan"})
_PAYABLE_KEYS = (
    "tong_cong_tien_thanh_toan_grand_total", "so_tien_thanh_toan_tong", "tong_tien_phai_t_toan",
    "tong_tien_phai_thanh_toan", "tong_phai_tra", "khach_phai_tra", "tong_so_thanh_toan", "tong_thanh_toan",
    "tong_so_tien_thanh_toan", "so_tien_thanh_toan", "tien_thanh_toan", "thanh_toan",
)
_PAID_KEYS = ("tien_khach_dua", "tien_khach_tra", "khach_dua", "khach_tra", "khach_thanh_toan")
_UNLABELED_P2 = frozenset({"header_info", "footer_note", "document_title"})
_FRAGMENT_KEYS = frozenset({"nam", "nu", "mmhg", "lan_phut", "nam_nu", "ky_ghi_ro_ho_ten", "do_c", "o_c", "thang"})
# Government pages have an incomplete Part 2, so natural Vietnamese requests come from the verified Part-1 facts.
_GOV_VI_KEYS = {
    "document_type": "loai_van_ban", "document_number": "so_van_ban", "document_id": "so_van_ban",
    "issue_date": "ngay_ban_hanh", "issuing_authority": "co_quan_ban_hanh", "issuing_agency": "co_quan_ban_hanh",
    "document_title": "trich_yeu", "title": "trich_yeu", "subject": "trich_yeu", "signer": "nguoi_ky",
    "signatory": "nguoi_ky", "email": "email", "signing_time": "thoi_gian_ky", "effective_date": "ngay_hieu_luc",
}
_MAX_P1_CHARS = 600
_MIN_P1_KEYS = 3


def amount(val: Any) -> int | None:
    """Digits of a printed VND amount, ignoring a decimal `.00` tail."""
    digits = re.sub(r"\D", "", re.sub(r"[.,]00$", "", str(val).strip())) if isinstance(val, str) else ""
    return int(digits) if digits else None


def is_bad_cell(key: str, val: Any) -> bool:
    """True for placeholders, label text copied as a value, and punctuation-only strings."""
    if not isinstance(val, str):
        return False
    nk = normalize_key(val)
    return bool(_PLACEHOLDER_RE.search(val)) or not nk or (len(nk) > 5 and nk in _LABELS_AS_VALUES | {key})


def has_bad_cell(val: Any, key: str = "") -> bool:
    if isinstance(val, dict):
        return any(has_bad_cell(v, normalize_key(str(k))) for k, v in val.items())
    if isinstance(val, list):
        return any(has_bad_cell(v, key) for v in val)
    return is_bad_cell(key, val)


def payable_amount(p2: dict[str, Any]) -> str | None:
    """The amount actually due as printed (after discount/VAT), if Part 2 labels it explicitly."""
    return next((p2[k] for k in _PAYABLE_KEYS if amount(p2.get(k)) is not None and ";" not in p2[k]), None)


def payment_is_inconsistent(p2: dict[str, Any]) -> bool:
    """True if the customer paid less than the amount due: the totals column was read one line off."""
    due = amount(payable_amount(p2))
    paid = next((a for a in (amount(p2.get(k)) for k in _PAID_KEYS) if a is not None), None)
    return due is not None and paid is not None and paid < due


def disputed_values(p1: dict[str, Any], reread: dict[str, Any]) -> set[str]:
    """Label strings whose digits differ from an independent reread in exactly one position.

    Wider disagreements are kept on purpose: 18 were checked against the photos and the label was right in 15;
    all 3 label errors were single-digit slips on photographed receipts. Dropping every disagreement would remove
    exactly the cells the model still gets wrong.
    """
    out: set[str] = set()
    pred = flatten_leaves(reread)
    for path, val in flatten_leaves(p1).items():
        a, b = re.sub(r"\D", "", str(val or "")), re.sub(r"\D", "", str(pred.get(path) or ""))
        if len(a) >= 4 and len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1:
            out.add(str(val))
    return out


def contains_value(val: Any, values: set[str]) -> bool:
    if isinstance(val, dict):
        return any(contains_value(v, values) for v in val.values())
    if isinstance(val, list):
        return any(contains_value(v, values) for v in val)
    return isinstance(val, str) and any(v in val for v in values)


def clean_part1(p1: dict[str, Any], p2: dict[str, Any], stats: Counter[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    shifted = payment_is_inconsistent(p2)
    for k, v in p1.items():
        nk = normalize_key(k)
        if v is None and _TRAP_NULL_RE.search(nk):
            stats["p1_trap_null_dropped"] += 1
        elif has_bad_cell(v, nk):
            stats["p1_bad_cell_dropped"] += 1
        elif len(json.dumps(v, ensure_ascii=False)) > _MAX_P1_CHARS and isinstance(v, str):
            stats["p1_body_text_dropped"] += 1
        elif nk == "email" and str(v).lower().startswith("congthongtin"):
            stats["p1_misread_email_dropped"] += 1
        elif nk == "total_amount" and shifted:
            stats["p1_shifted_total_dropped"] += 1
        elif nk == "total_amount" and payable_amount(p2) and amount(payable_amount(p2)) != amount(v):
            out[k] = payable_amount(p2)
            stats["p1_total_set_to_payable"] += 1
        elif v not in ("", [], {}):
            out[k] = v
    return out


def vietnamese_part1(bucket: str, p1: dict[str, Any], p2: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Second Part-1 request with Vietnamese keys taken from the printed labels (5-12 fields, at most one null)."""
    if bucket == "vn_gov_docs":
        out: dict[str, Any] = {}
        for k, v in p1.items():
            if k in _GOV_VI_KEYS and v is not None:
                out.setdefault(_GOV_VI_KEYS[k], v)
        return out if len(out) >= _MIN_P1_KEYS else {}
    if payment_is_inconsistent(p2):
        return {}
    split_date = "thang" in p2  # "ngay": "15", "thang": "10": a lone day number is not a meaningful request
    usable = {
        k: v for k, v in p2.items()
        if not (split_date and k == "ngay")
    }
    usable = {
        k: v for k, v in usable.items()
        if k not in _UNLABELED_P2 | _FRAGMENT_KEYS and 3 <= len(k) <= 40 and not has_bad_cell(v, k)
    }
    filled = [k for k, v in usable.items() if v is not None]
    blank = [k for k, v in usable.items() if v is None]
    tables = [k for k in filled if isinstance(usable[k], (list, dict))]
    rest = [k for k in filled if k not in tables]
    rng.shuffle(rest)
    keep = set((tables + rest)[: rng.randint(6, 11)])
    if blank and rng.random() < 0.3:
        keep.add(rng.choice(blank))
    out = {k: v for k, v in usable.items() if k in keep}
    return out if sum(v is not None for v in out.values()) >= _MIN_P1_KEYS else {}


def part2_is_usable(bucket: str, p2: dict[str, Any]) -> bool:
    if bucket == "vn_gov_docs" or has_bad_cell(p2) or payment_is_inconsistent(p2):
        return False
    if bucket == "vaipe_prescriptions":  # one printed template: keep only its majority key layout
        return {"thuoc", "nam", "nu"} <= p2.keys() and not p2.keys() & {"gioi_tinh", "mmhg", "lan_phut", "do_c"}
    return len(p2) >= 3


def build_clean_rows(
    manifest: dict[str, dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    rereads: dict[str, dict[str, Any]] | None = None,
    drop_buckets: tuple[str, ...] = ("cccd_raw",),
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Return filtered raw rows plus per-filter counts."""
    rows: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    for img_id, entry in sorted(labels.items()):
        meta = manifest[img_id]
        bucket = str(meta["source_bucket"])
        if bucket in drop_buckets:
            stats[f"image_dropped_{bucket}"] += 1
            continue
        p2 = sanitize_part2_dict(entry["part2_json"]) or {}
        p1 = clean_part1(_sanitize_part1_value(entry["part1_json"]), p2, stats)
        disputed = disputed_values(p1, (rereads or {}).get(img_id, {})) if bucket.startswith("mcocr") else set()
        if disputed:
            stats["images_with_disputed_digit"] += 1
            stats["p1_disputed_key_dropped"] += sum(contains_value(v, disputed) for v in p1.values())
            p1 = {k: v for k, v in p1.items() if not contains_value(v, disputed)}
        has_table = any(isinstance(v, list) and v and isinstance(v[0], dict) for v in p2.values())
        base = {
            "image_path": str(meta["image_path"]),
            "domain": str(entry.get("domain") or meta.get("domain_hint")),
            "domain_group": str(meta.get("domain_group")),
            "difficulty": "L3" if has_table else "L2",
            "source": "chatgpt_real_vn",
            "challenges": ["real_world_image"],
            "micro_think": "",
        }
        p1_vi = vietnamese_part1(
            bucket, p1, {k: v for k, v in p2.items() if not contains_value(v, disputed)}, random.Random(f"{seed}:{img_id}")
        )
        for suffix, gt in (("p1", p1), ("p1vi", p1_vi)):
            if sum(v is not None for v in gt.values()) < _MIN_P1_KEYS:
                stats[f"{suffix}_row_dropped"] += 1
                continue
            rows.append({
                **base, "sample_id": f"cgptc_{img_id}_{suffix}", "task": "part1_schema_guided",
                "schema_json": json.dumps(_schema_from_value(gt), ensure_ascii=False, separators=(",", ":")),
                "ground_truth_json": json.dumps(gt, ensure_ascii=False, separators=(",", ":")),
            })
            stats[f"{suffix}_rows"] += 1
        if part2_is_usable(bucket, p2) and not contains_value(p2, disputed):
            rows.append({
                **base, "sample_id": f"cgptc_{img_id}_p2", "task": "part2_schema_induction",
                "ground_truth_json": json.dumps(p2, ensure_ascii=False, separators=(",", ":")),
            })
            stats["p2_rows"] += 1
        else:
            stats[f"p2_row_dropped_{bucket}"] += 1
    return rows, stats


def find_superseded(rows: list[dict[str, Any]], old_paths: list[str], max_bits: int = 12) -> dict[str, list[str]]:
    """Map old training sample_ids to the new image that shows the same photo (256-bit difference hash)."""
    import numpy as np
    from PIL import Image

    def dhash(path: str) -> Any:
        arr = np.asarray(Image.open(path).convert("L").resize((17, 16)), float)
        return (arr[:, 1:] > arr[:, :-1]).flatten()

    old = [json.loads(line) for p in old_paths for line in Path(p).read_text(encoding="utf-8").splitlines() if line]
    old_imgs = sorted({r["image_path"] for r in old if "mcocr" in str(r.get("domain"))})
    hashes = np.array([dhash(p) for p in old_imgs])
    match = {}
    for img in sorted({r["image_path"] for r in rows if "mcocr" in r["image_path"]}):
        for j in np.where((hashes != dhash(img)).sum(1) <= max_bits)[0]:
            match[old_imgs[j]] = img
    out: dict[str, list[str]] = {}
    for r in old:
        if r["image_path"] in match:
            out.setdefault(match[r["image_path"]], []).append(r["sample_id"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data/real_viet_for_chatgpt")
    ap.add_argument("--out", default="data/real_viet_gpt_clean/raw.jsonl")
    ap.add_argument("--reread-records", default=None, help="eval_local *.records.jsonl of an independent reread")
    ap.add_argument("--supersede-in", nargs="*", default=[], help="existing raw JSONL files to match photos against")
    ap.add_argument("--check-no-leak-against", nargs="+", required=True)
    args = ap.parse_args()
    for vp in args.check_no_leak_against:
        if not Path(vp).is_file():
            raise FileNotFoundError(vp)

    root = Path(args.data_dir)
    manifest = {m["image_id"]: m for m in map(json.loads, (root / "manifest.jsonl").open(encoding="utf-8"))}
    labels = {
        r["image_id"]: r
        for f in sorted((root / "chatgpt_labels").glob("*.json"))
        for r in json.loads(f.read_text(encoding="utf-8"))
    }
    rereads: dict[str, dict[str, Any]] = {}
    if args.reread_records:
        for rec in map(json.loads, Path(args.reread_records).open(encoding="utf-8")):
            pred, ok = parse_model_output(rec["raw_output"])
            if ok and isinstance(pred, dict):
                rereads[re.sub(r"^cgpt_|_p1$", "", rec["sample_id"])] = pred

    rows, stats = build_clean_rows(manifest, labels, rereads)
    _assert_no_val_leakage(rows, args.check_no_leak_against)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    superseded = find_superseded(rows, args.supersede_in) if args.supersede_in else {}
    summary = {
        "rows": len(rows), "images": len({r["image_path"] for r in rows}), "rereads": len(rereads),
        "stats": dict(sorted(stats.items())), "superseded_images": len(superseded), "superseded_by_image": superseded,
    }
    (out.parent / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "superseded_by_image"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
