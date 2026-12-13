"""Generate the Part-1 Precision dataset: 0% <think>, bilingual VN+EN semantic mapping, and light natural null distractors."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from .generate_p1_master import (
    _ENGLISH_DISTRACTOR_POOL,
    _ITEM_COL_SYNONYMS,
    _REAL_KEY_SYNONYMS,
    _SYNTH_KEY_SYNONYMS,
    _compute_real_invoice_arith,
    _maybe_nest_remapped,
    _remap_nested_value,
    assert_zero_val_leakage,
)
from .import_public import _infer_schema_from_gt

_REAL_VN_KEY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "sohoadon": ("so_hoa_don", "ma_hoa_don", "so_phieu", "so_chung_tu"),
    "ngaynhapkho": ("ngay_nhap_kho", "ngay_lap", "ngay_hoa_don", "ngay_phat_hanh"),
    "ngay_gio": ("ngay_gio", "thoi_gian", "ngay_giao_dich"),
    "diachikho": ("dia_chi_kho", "dia_chi", "dia_chi_cua_hang", "noi_nhan"),
    "dia_chi": ("dia_chi", "dia_chi_cua_hang", "dia_chi_lien_he"),
    "diachicungcap": ("dia_chi_ncc", "dia_chi_nguoi_ban", "dia_chi_cung_cap"),
    "nhacungcap": ("nha_cung_cap", "don_vi_ban", "ten_nha_cung_cap"),
    "kho": ("ten_kho", "don_vi_nhan", "ten_don_vi", "cua_hang"),
    "ten_cua_hang": ("ten_cua_hang", "ten_shop", "don_vi_ban"),
    "nguoigiao": ("nguoi_giao", "nguoi_lap_phieu", "nhan_vien_giao"),
    "tong": ("tong_tien", "tong_cong", "thanh_toan", "tong_thanh_toan"),
    "tong_tien": ("tong_tien", "tong_cong", "so_tien_thanh_toan"),
    "items": ("danh_sach_hang", "chi_tiet_hang_hoa", "cac_mat_hang", "items"),
    "table_rows": ("bang_du_lieu", "chi_tiet", "danh_sach", "table_rows"),
    "itemized_purchases": ("chi_tiet_mua_hang", "danh_sach_san_pham", "items"),
}

_REAL_VN_ITEM_COL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "sanpham": ("ten_hang", "ten_san_pham", "mat_hang", "hang_hoa"),
    "ten_hang": ("ten_hang", "ten_san_pham", "mo_ta"),
    "itemname": ("ten_san_pham", "ten_hang"),
    "thucnhap": ("so_luong", "sl", "thuc_nhap"),
    "so_luong": ("so_luong", "sl"),
    "dongia": ("don_gia", "gia_ban"),
    "don_gia": ("don_gia", "gia"),
    "thanhtien": ("thanh_tien", "tong_dong", "so_tien"),
    "thanh_tien": ("thanh_tien", "so_tien"),
    "ma_so": ("ma_so", "ma_hang"),
    "doi": ("doi_thi", "don_vi"),
}

_VN_DISTRACTOR_POOL: tuple[str, ...] = (
    "ma_so_thue",
    "ghi_chu",
    "so_dien_thoai",
    "nguoi_duyet",
    "so_hop_dong",
    "ma_khach_hang",
    "chiet_khau",
    "tien_thue_vat",
    "so_tai_khoan",
    "ngan_hang",
    "hinh_thuc_thanh_toan",
    "han_thanh_toan",
    "so_tham_chieu",
    "ma_chi_nhanh",
    "nguoi_kiem_tra",
    "bien_so_xe",
)


def _is_all_null_or_empty(gt_obj: Any) -> bool:
    if not isinstance(gt_obj, dict) or not gt_obj:
        return True
    for v in gt_obj.values():
        if isinstance(v, dict):
            if not _is_all_null_or_empty(v):
                return False
        elif isinstance(v, list):
            if v:
                return False
        elif v is not None:
            return False
    return True


def _inject_light_distractors_and_permute(
    gt_obj: dict[str, Any],
    rng: random.Random,
    n_traps: int,
    pool: tuple[str, ...],
) -> tuple[dict[str, Any], dict[str, Any]]:
    schema_obj = _infer_schema_from_gt(gt_obj)
    if n_traps > 0:
        existing = set(gt_obj.keys())
        cands = [k for k in pool if k not in existing]
        for tk in rng.sample(cands, k=min(n_traps, len(cands))):
            gt_obj[tk] = None
            schema_obj[tk] = "string | null"
    keys = list(gt_obj.keys())
    if "is_total_valid" in keys:
        other = [k for k in keys if k != "is_total_valid"]
        rng.shuffle(other)
        keys = other + ["is_total_valid"]
    else:
        rng.shuffle(keys)
    return {k: schema_obj[k] for k in keys}, {k: gt_obj[k] for k in keys}


def _remap_real_precision_row(
    row: dict[str, Any],
    rng: random.Random,
    idx: int,
    include_arith: bool,
) -> dict[str, Any] | None:
    gt_orig = json.loads(row["ground_truth_json"])
    if not isinstance(gt_orig, dict) or not gt_orig:
        return None

    arith_info = _compute_real_invoice_arith(gt_orig) if include_arith else None

    use_vn = rng.random() < 0.35
    key_syns = _REAL_VN_KEY_SYNONYMS if use_vn else _REAL_KEY_SYNONYMS
    col_syns = _REAL_VN_ITEM_COL_SYNONYMS if use_vn else _ITEM_COL_SYNONYMS

    gt_mapped: dict[str, Any] = {}
    used_keys: set[str] = set()
    for orig_k, orig_v in gt_orig.items():
        opts = [c for c in key_syns.get(orig_k, (orig_k,)) if c not in used_keys]
        new_k = rng.choice(opts) if opts else orig_k
        used_keys.add(new_k)
        gt_mapped[new_k] = _remap_nested_value(orig_v, col_syns, rng)

    # Partial-schema subsetting (~30% when enough fields exist and not running arith check)
    if arith_info is None and len(gt_mapped) >= 5 and rng.random() < 0.30:
        keep_n = rng.randint(3, min(6, len(gt_mapped)))
        list_keys = [k for k, v in gt_mapped.items() if isinstance(v, list)]
        chosen_k = list_keys[:1] if (list_keys and rng.random() < 0.65) else []
        rem = [k for k in gt_mapped if k not in chosen_k]
        chosen_k.extend(rng.sample(rem, k=max(1, keep_n - len(chosen_k))))
        gt_mapped = {k: gt_mapped[k] for k in chosen_k}

    # Nested wrapping (~25% on EN semantic rows)
    if (not use_vn) and len(gt_mapped) >= 4 and rng.random() < 0.25:
        gt_mapped = _maybe_nest_remapped(gt_mapped, rng)

    if arith_info is not None:
        is_valid, _ = arith_info
        gt_mapped["is_total_valid"] = is_valid

    # Light natural distractors: 55% 0, 30% 1, 15% 2
    r_trap = rng.random()
    n_traps = 0 if r_trap < 0.55 else (1 if r_trap < 0.85 else 2)
    pool = _VN_DISTRACTOR_POOL if use_vn else _ENGLISH_DISTRACTOR_POOL
    schema_obj, gt_final = _inject_light_distractors_and_permute(gt_mapped, rng, n_traps=n_traps, pool=pool)

    rec = dict(row)
    rec["sample_id"] = f"p1p_real_{idx:05d}_{row.get('sample_id', '')}"
    rec["schema_json"] = json.dumps(schema_obj, ensure_ascii=False, separators=(",", ":"))
    rec["ground_truth_json"] = json.dumps(gt_final, ensure_ascii=False, separators=(",", ":"))
    rec["micro_think"] = ""
    ch = list(rec.get("challenges") or [])
    tag = "semantic_vn_remap" if use_vn else "semantic_en_remap"
    if tag not in ch:
        ch.append(tag)
    rec["challenges"] = ch
    return rec


def _process_synth_precision_row(
    row: dict[str, Any],
    rng: random.Random,
    idx: int,
    preserve_original: bool,
) -> dict[str, Any] | None:
    gt_orig = json.loads(row["ground_truth_json"])
    if not isinstance(gt_orig, dict):
        return None
    rec = dict(row)
    rec["micro_think"] = ""
    if preserve_original or _is_all_null_or_empty(gt_orig):
        rec["sample_id"] = f"p1p_synth_orig_{idx:05d}_{row.get('sample_id', '')}"
        return rec

    gt_new: dict[str, Any] = {}
    used: set[str] = set()
    for k, v in gt_orig.items():
        if k == "is_total_valid":
            gt_new[k] = v
            used.add(k)
            continue
        opts = [c for c in _SYNTH_KEY_SYNONYMS.get(k, (k,)) if c not in used]
        nk = rng.choice(opts) if opts else k
        used.add(nk)
        gt_new[nk] = _remap_nested_value(v, _SYNTH_KEY_SYNONYMS, rng)

    n_traps = 1 if rng.random() < 0.35 else 0
    schema_obj, gt_final = _inject_light_distractors_and_permute(
        gt_new, rng, n_traps=n_traps, pool=_ENGLISH_DISTRACTOR_POOL
    )
    rec["sample_id"] = f"p1p_synth_enr_{idx:05d}_{row.get('sample_id', '')}"
    rec["schema_json"] = json.dumps(schema_obj, ensure_ascii=False, separators=(",", ":"))
    rec["ground_truth_json"] = json.dumps(gt_final, ensure_ascii=False, separators=(",", ":"))
    return rec


def generate_p1_precision(
    real_inputs: list[str | Path],
    synth_inputs: list[str | Path],
    out_file: str | Path = "data/p1_precision/p1_precision_raw.jsonl",
    check_no_leak_against: list[str | Path] | None = None,
    max_real: int = 1300,
    max_synth: int = 1000,
    seed: int = 2036,
) -> dict[str, Any]:
    """Build the Part-1 Precision dataset with 0% <think>, balanced VN+EN keys, and light natural nulls."""
    rng = random.Random(seed)

    def _load_p1(paths: list[str | Path]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in paths:
            fp = Path(p)
            if not fp.exists():
                continue
            with fp.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    if r.get("task") == "part1_schema_guided":
                        out.append(r)
        return out

    real_rows = _load_p1(real_inputs)
    synth_rows = _load_p1(synth_inputs)
    rng.shuffle(real_rows)
    rng.shuffle(synth_rows)

    real_arith_t: list[dict[str, Any]] = []
    real_arith_f: list[dict[str, Any]] = []
    real_other: list[dict[str, Any]] = []
    arith_cap = max(1, min(60, max_real // 10))
    for idx, r in enumerate(real_rows):
        gt_o = json.loads(r["ground_truth_json"])
        if _compute_real_invoice_arith(gt_o) is not None and (len(real_arith_t) < arith_cap or len(real_arith_f) < arith_cap):
            rec = _remap_real_precision_row(r, rng=rng, idx=idx, include_arith=True)
            if rec is not None:
                is_v = json.loads(rec["ground_truth_json"]).get("is_total_valid")
                if is_v is True and len(real_arith_t) < arith_cap:
                    real_arith_t.append(rec)
                    continue
                if is_v is False and len(real_arith_f) < arith_cap:
                    real_arith_f.append(rec)
                    continue
        if len(real_other) < max_real:
            rec = _remap_real_precision_row(r, rng=rng, idx=idx, include_arith=False)
            if rec is not None:
                real_other.append(rec)

    n_real_bal = min(len(real_arith_t), len(real_arith_f))
    chosen_real_arith = real_arith_t[:n_real_bal] + real_arith_f[:n_real_bal]
    if not chosen_real_arith:
        chosen_real_arith = (real_arith_t + real_arith_f)[:arith_cap]
    chosen_real = (chosen_real_arith + real_other)[:max_real]

    synth_arith_t = [
        r for r in synth_rows
        if "is_total_valid" in (r.get("schema_json") or "") and json.loads(r["ground_truth_json"]).get("is_total_valid") is True
    ]
    synth_arith_f = [
        r for r in synth_rows
        if "is_total_valid" in (r.get("schema_json") or "") and json.loads(r["ground_truth_json"]).get("is_total_valid") is False
    ]
    synth_non_arith = [r for r in synth_rows if "is_total_valid" not in (r.get("schema_json") or "")]
    synth_arith_cap = max(1, min(60, max_synth // 8))
    if synth_arith_t and synth_arith_f:
        n_sa = min(len(synth_arith_t), len(synth_arith_f), synth_arith_cap)
        chosen_synth_raw = synth_arith_t[:n_sa] + synth_arith_f[:n_sa]
    else:
        chosen_synth_raw = (synth_arith_t + synth_arith_f)[:synth_arith_cap]
    chosen_synth_raw = (chosen_synth_raw + synth_non_arith)[:max_synth]

    chosen_synth: list[dict[str, Any]] = []
    for idx, r in enumerate(chosen_synth_raw):
        rec = _process_synth_precision_row(r, rng=rng, idx=idx, preserve_original=(idx % 2 == 0))
        if rec is not None:
            chosen_synth.append(rec)

    out_records = chosen_real + chosen_synth
    if check_no_leak_against:
        assert_zero_val_leakage(out_records, check_no_leak_against)

    rng.shuffle(out_records)
    out_p = Path(out_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    null_leaves = 0
    total_leaves = 0
    for r in out_records:
        gt = json.loads(r["ground_truth_json"])
        if isinstance(gt, dict):
            total_leaves += len(gt)
            null_leaves += sum(1 for v in gt.values() if v is None)

    return {
        "out_file": out_p.as_posix(),
        "total_rows": len(out_records),
        "real_rows": len(chosen_real),
        "synth_rows": len(chosen_synth),
        "micro_think_rows": sum(1 for r in out_records if str(r.get("micro_think") or "").strip()),
        "top_null_ratio": round(null_leaves / total_leaves, 4) if total_leaves else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the Part-1 Precision dataset.")
    ap.add_argument("--real-inputs", nargs="+", required=True)
    ap.add_argument("--synth-inputs", nargs="+", required=True)
    ap.add_argument("--check-no-leak-against", nargs="+", default=None)
    ap.add_argument("--out-file", default="data/p1_precision/p1_precision_raw.jsonl")
    ap.add_argument("--max-real", type=int, default=1300)
    ap.add_argument("--max-synth", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2036)
    args = ap.parse_args()

    res = generate_p1_precision(
        real_inputs=args.real_inputs,
        synth_inputs=args.synth_inputs,
        out_file=args.out_file,
        check_no_leak_against=args.check_no_leak_against,
        max_real=args.max_real,
        max_synth=args.max_synth,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
