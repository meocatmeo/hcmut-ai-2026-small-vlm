"""Generate the Part-1 Master dataset: semantic English key remapping, null distractors, and conditional arith <think>."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from .import_public import _infer_schema_from_gt

# 80+ realistic absent English distractor keys across finance, legal, HR, medical, logistics, and retail
_ENGLISH_DISTRACTOR_POOL: tuple[str, ...] = (
    "bank_swift_code",
    "branch_code",
    "approver_name",
    "discount_code",
    "iban_number",
    "passport_number",
    "fax_number",
    "po_number",
    "warranty_period",
    "tracking_number",
    "insurance_policy_no",
    "supervisor_name",
    "currency_code",
    "meter_serial",
    "license_plate",
    "contract_term",
    "audit_reference_id",
    "internal_pin",
    "tax_authority_code",
    "cost_center_code",
    "warehouse_zone",
    "inspector_id",
    "voucher_code",
    "department_code",
    "employee_badge_id",
    "patient_blood_type",
    "emergency_contact_phone",
    "discharge_diagnosis",
    "attending_nurse",
    "classroom_number",
    "semester_code",
    "academic_advisor",
    "gpa_score",
    "customs_declaration_no",
    "port_of_loading",
    "vessel_name",
    "container_number",
    "gross_weight_kg",
    "hs_code",
    "notary_public_name",
    "witness_signature_date",
    "escrow_account_no",
    "collateral_id",
    "interest_rate_pct",
    "loan_maturity_date",
    "grace_period_days",
    "late_fee_rate",
    "billing_cycle",
    "routing_number",
    "beneficiary_bank",
    "payment_channel",
    "pos_terminal_id",
    "cashier_shift_id",
    "loyalty_member_id",
    "reward_points_earned",
    "promo_campaign_id",
    "coupon_expiry_date",
    "return_policy_days",
    "serial_imei",
    "device_model_code",
    "technician_license",
    "service_tier",
    "next_maintenance_date",
    "odometer_reading",
    "chassis_number",
    "engine_number",
    "driver_license_no",
    "route_zone_code",
    "dispatch_timestamp",
    "seal_number",
    "flight_number",
    "gate_code",
    "seat_assignment",
    "ticket_class",
    "booking_reference",
    "room_category",
    "check_out_time",
    "deposit_receipt_no",
    "landlord_id_number",
    "tenant_id_number",
    "land_parcel_code",
    "property_map_sheet",
)

# Diverse semantic English & bilingual aliases for real-doc keys
_REAL_KEY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "sohoadon": ("invoice_number", "receipt_no", "bill_id", "voucher_number", "document_no", "reference_no"),
    "ngaynhapkho": ("issue_date", "invoice_date", "entry_date", "document_date", "receipt_date"),
    "ngay_gio": ("transaction_datetime", "receipt_date", "issue_date", "timestamp", "bill_date"),
    "diachikho": ("warehouse_address", "store_address", "merchant_address", "location_address", "address"),
    "dia_chi": ("store_address", "merchant_address", "address", "business_address", "location"),
    "diachicungcap": ("supplier_address", "vendor_address", "seller_address", "sender_address"),
    "nhacungcap": ("supplier_name", "vendor_name", "seller_name", "provider_name"),
    "kho": ("store_name", "warehouse_name", "merchant_name", "company_name", "recipient_company"),
    "ten_cua_hang": ("merchant_name", "store_name", "shop_name", "vendor_name", "business_name"),
    "nguoigiao": ("deliverer_name", "sender_name", "representative_name", "courier_name", "handled_by"),
    "tong": ("total_amount", "grand_total", "amount_due", "net_total", "invoice_total"),
    "tong_tien": ("total_amount", "grand_total", "amount_due", "total_payable", "final_amount"),
    "items": ("items", "line_items", "products", "purchased_items", "order_items"),
    "table_rows": ("table_rows", "records", "entries", "line_items", "rows"),
    "itemized_purchases": ("items", "line_items", "itemized_purchases", "products"),
    "date": ("document_date", "issue_date", "date"),
    "to": ("recipient", "to_party", "attention_to"),
    "from": ("sender", "from_party", "prepared_by"),
    "supplier": ("supplier_name", "vendor_name"),
    "subject": ("subject", "document_subject", "title"),
    "description": ("description", "summary_note", "details"),
    "brand": ("brand_name", "product_brand"),
    "comments": ("remarks", "comments", "notes"),
    "name": ("full_name", "contact_name"),
    "project": ("project_code", "project_id"),
    "project_name": ("project_title", "project_name"),
    "project_no": ("project_number", "project_code"),
    "project_leader": ("project_lead", "manager_name"),
}

_ITEM_COL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "sanpham": ("item_name", "product_name", "description", "service_name"),
    "ten_hang": ("item_name", "product_name", "description", "sku_name"),
    "itemname": ("item_name", "description", "product_name"),
    "thucnhap": ("quantity", "qty", "units"),
    "so_luong": ("quantity", "qty", "count"),
    "dongia": ("unit_price", "price", "rate"),
    "don_gia": ("unit_price", "price", "rate"),
    "thanhtien": ("amount", "line_total", "subtotal", "total"),
    "thanh_tien": ("amount", "line_total", "subtotal"),
    "ma_so": ("code", "id", "entry_no"),
    "doi": ("team_name", "name", "organization"),
}

_SYNTH_KEY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "ben_a": ("ben_a", "party_a", "first_party"),
    "ben_b": ("ben_b", "party_b", "second_party"),
    "buyer": ("buyer", "customer_info", "client"),
    "seller": ("seller", "vendor_info", "merchant"),
    "ho_ten": ("full_name", "person_name", "ho_ten"),
    "ho_va_ten": ("full_name", "applicant_name", "ho_va_ten"),
    "sdt": ("phone", "contact_phone", "sdt"),
    "dien_thoai": ("phone", "customer_phone", "contact_number"),
    "so_tien_coc": ("deposit_amount", "so_tien_coc"),
    "total_amount": ("total_amount", "grand_total", "amount_due"),
    "invoice_number": ("invoice_number", "receipt_no", "bill_id"),
    "issue_date": ("issue_date", "document_date", "created_date"),
    "tax_id": ("tax_id", "tax_code", "mst"),
    "items": ("items", "line_items", "products"),
    "ten_hang": ("item_name", "product_name", "ten_hang"),
    "so_luong": ("quantity", "qty", "so_luong"),
    "don_gia": ("unit_price", "don_gia"),
    "thanh_tien": ("amount", "line_total", "thanh_tien"),
}

_NUM_CLEAN_RE = re.compile(r"[^\d.,]")


def parse_money_amount(val: Any) -> float | None:
    """Parse Vietnamese/English currency string (e.g. '210.000.000 đ', '74,000', '250000.00') to float."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    raw = _NUM_CLEAN_RE.sub("", str(val)).strip(".,")
    if not raw or not any(ch.isdigit() for ch in raw):
        return None
    # Multiple dots or comma-thousands -> strip separators
    if raw.count(".") >= 2 and "," not in raw:
        raw = raw.replace(".", "")
    elif raw.count(",") >= 2 and "." not in raw:
        raw = raw.replace(",", "")
    elif "." in raw and "," not in raw:
        head, tail = raw.rsplit(".", 1)
        raw = head + tail if len(tail) == 3 and len(head) >= 1 else f"{head}.{tail}"
    elif "," in raw and "." not in raw:
        head, tail = raw.rsplit(",", 1)
        raw = head + tail if len(tail) == 3 and len(head) >= 1 else f"{head}.{tail}"
    elif "," in raw and "." in raw:
        if raw.rfind(",") > raw.rfind("."):
            raw = raw.replace(".", "").replace(",", ".")
        else:
            raw = raw.replace(",", "")
    try:
        return float(raw)
    except ValueError:
        return None


def _remap_nested_value(val: Any, col_synonyms: dict[str, tuple[str, ...]], rng: random.Random) -> Any:
    if isinstance(val, list):
        if val and all(isinstance(r, dict) for r in val):
            # Consistent column mapping across all rows in one table
            col_map: dict[str, str] = {}
            used_cols: set[str] = set()
            for r in val:
                for ck in r.keys():
                    if ck in col_map:
                        continue
                    opts = [c for c in col_synonyms.get(ck, (ck,)) if c not in used_cols]
                    chosen = rng.choice(opts) if opts else ck
                    col_map[ck] = chosen
                    used_cols.add(chosen)
            return [{col_map.get(ck, ck): cv for ck, cv in r.items()} for r in val]
        return val
    if isinstance(val, dict):
        return {rng.choice(col_synonyms.get(dk, (dk,))): dv for dk, dv in val.items()}
    return val


def _maybe_nest_remapped(
    gt_flat: dict[str, Any],
    rng: random.Random,
) -> dict[str, Any]:
    """Group related scalar keys into realistic nested objects (~30% of samples)."""
    seller_cands = ("merchant_name", "store_name", "shop_name", "vendor_name", "supplier_name", "provider_name",
                    "seller_name", "business_name", "store_address", "merchant_address", "address",
                    "supplier_address", "vendor_address", "seller_address", "business_address", "location", "location_address")
    buyer_cands = ("warehouse_name", "warehouse_address", "recipient_company", "deliverer_name", "sender_name",
                   "representative_name", "courier_name", "handled_by", "recipient", "to_party")
    meta_cands = ("invoice_number", "receipt_no", "bill_id", "voucher_number", "document_no", "reference_no",
                  "issue_date", "invoice_date", "entry_date", "document_date", "receipt_date", "transaction_datetime",
                  "timestamp", "bill_date", "total_amount", "grand_total", "amount_due", "net_total", "invoice_total",
                  "total_payable", "final_amount")

    groups: list[tuple[str, tuple[str, ...]]] = [
        (rng.choice(("merchant_info", "seller", "store_info")), seller_cands),
        (rng.choice(("delivery_info", "warehouse", "recipient_info")), buyer_cands),
        (rng.choice(("document_meta", "summary", "invoice_summary")), meta_cands),
    ]
    out: dict[str, Any] = {}
    consumed: set[str] = set()
    for gname, gkeys in groups:
        matched = {k: gt_flat[k] for k in gt_flat if k in gkeys and k not in consumed}
        if len(matched) >= 2 and rng.random() < 0.70 and gname not in gt_flat and gname not in out:
            out[gname] = matched
            consumed.update(matched.keys())
    for k, v in gt_flat.items():
        if k not in consumed:
            out[k] = v
    return out


def _compute_real_invoice_arith(gt_raw: dict[str, Any]) -> tuple[bool, str] | None:
    """Verify sum(items[*].line_total) vs total for genuine Vietnamese invoices."""
    items = gt_raw.get("items")
    total_raw = gt_raw.get("tong") if "tong" in gt_raw else gt_raw.get("tong_tien")
    total_num = parse_money_amount(total_raw)
    if not isinstance(items, list) or not items or total_num is None or total_num <= 0:
        return None
    line_vals: list[float] = []
    for row in items:
        if not isinstance(row, dict):
            return None
        lv = None
        for col in ("thanhtien", "thanh_tien"):
            if col in row:
                lv = parse_money_amount(row[col])
                break
        if lv is None or lv < 0:
            return None
        line_vals.append(lv)
    if len(line_vals) < 1 or len(line_vals) > 8:
        return None
    s = sum(line_vals)
    if s <= 0:
        return None
    diff = abs(s - total_num)
    if diff <= max(1.0, total_num * 1e-4):
        is_valid = True
    elif diff >= 100.0:
        is_valid = False
    else:
        return None
    terms = "+".join(str(int(round(x))) if abs(x - round(x)) < 0.01 else f"{x:.2f}" for x in line_vals)
    tot_s = str(int(round(total_num))) if abs(total_num - round(total_num)) < 0.01 else f"{total_num:.2f}"
    sum_s = str(int(round(s))) if abs(s - round(s)) < 0.01 else f"{s:.2f}"
    think = f"sum={terms}={sum_s} vs total={tot_s} -> {str(is_valid).lower()}"
    return is_valid, think


def _inject_distractors_and_permute(
    gt_obj: dict[str, Any],
    rng: random.Random,
    min_traps: int = 2,
    max_traps: int = 4,
) -> tuple[dict[str, Any], dict[str, Any]]:
    schema_obj = _infer_schema_from_gt(gt_obj)
    existing = set(gt_obj.keys())
    cands = [k for k in _ENGLISH_DISTRACTOR_POOL if k not in existing]
    n_traps = rng.randint(min_traps, max_traps)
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


def _remap_real_row(row: dict[str, Any], rng: random.Random, idx: int, include_arith: bool) -> dict[str, Any] | None:
    gt_orig = json.loads(row["ground_truth_json"])
    if not isinstance(gt_orig, dict) or not gt_orig:
        return None

    arith_info = _compute_real_invoice_arith(gt_orig) if include_arith else None

    gt_mapped: dict[str, Any] = {}
    used_keys: set[str] = set()
    for orig_k, orig_v in gt_orig.items():
        opts = [c for c in _REAL_KEY_SYNONYMS.get(orig_k, (orig_k,)) if c not in used_keys]
        new_k = rng.choice(opts) if opts else orig_k
        used_keys.add(new_k)
        gt_mapped[new_k] = _remap_nested_value(orig_v, _ITEM_COL_SYNONYMS, rng)

    # Partial-schema subsetting (~35% when enough non-null fields exist and not running arith check)
    if arith_info is None and len(gt_mapped) >= 5 and rng.random() < 0.35:
        keep_n = rng.randint(3, min(6, len(gt_mapped)))
        list_keys = [k for k, v in gt_mapped.items() if isinstance(v, list)]
        chosen_k = list_keys[:1] if (list_keys and rng.random() < 0.65) else []
        rem = [k for k in gt_mapped if k not in chosen_k]
        chosen_k.extend(rng.sample(rem, k=max(1, keep_n - len(chosen_k))))
        gt_mapped = {k: gt_mapped[k] for k in chosen_k}

    # Nested wrapping (~30% when not subsetted tiny)
    if len(gt_mapped) >= 4 and rng.random() < 0.30:
        gt_mapped = _maybe_nest_remapped(gt_mapped, rng)

    micro_think = ""
    if arith_info is not None:
        is_valid, think = arith_info
        gt_mapped["is_total_valid"] = is_valid
        micro_think = think

    schema_obj, gt_final = _inject_distractors_and_permute(gt_mapped, rng, min_traps=2, max_traps=4)
    rec = dict(row)
    rec["sample_id"] = f"p1m_real_{idx:05d}_{row.get('sample_id', '')}"
    rec["schema_json"] = json.dumps(schema_obj, ensure_ascii=False, separators=(",", ":"))
    rec["ground_truth_json"] = json.dumps(gt_final, ensure_ascii=False, separators=(",", ":"))
    rec["micro_think"] = micro_think
    ch = list(rec.get("challenges") or [])
    if "semantic_en_remap" not in ch:
        ch.append("semantic_en_remap")
    if micro_think and "arithmetic_check" not in ch:
        ch.append("arithmetic_check")
    rec["challenges"] = ch
    return rec


def _enrich_synth_row(row: dict[str, Any], rng: random.Random, idx: int) -> dict[str, Any] | None:
    gt_orig = json.loads(row["ground_truth_json"])
    if not isinstance(gt_orig, dict) or not gt_orig:
        return None
    schema_orig = json.loads(row.get("schema_json") or "{}")
    has_is_tot = "is_total_valid" in schema_orig

    # Keep only non-null fields + a random partial subset, then remap aliases and inject fresh English distractors
    gt_new: dict[str, Any] = {}
    used: set[str] = set()
    for k, v in gt_orig.items():
        if k == "is_total_valid":
            gt_new[k] = v
            used.add(k)
            continue
        if v is None and rng.random() < 0.5:
            # Drop some old synthetic traps so we replace with fresh unseen English distractors
            continue
        opts = [c for c in _SYNTH_KEY_SYNONYMS.get(k, (k,)) if c not in used]
        nk = rng.choice(opts) if opts else k
        used.add(nk)
        gt_new[nk] = _remap_nested_value(v, _SYNTH_KEY_SYNONYMS, rng)

    if len(gt_new) < 2:
        gt_new = dict(gt_orig)

    schema_obj, gt_final = _inject_distractors_and_permute(gt_new, rng, min_traps=2, max_traps=3)
    # STRICT invariant: micro_think ONLY when is_total_valid is in schema_json!
    micro_think = ""
    if has_is_tot and "is_total_valid" in schema_obj:
        existing_think = str(row.get("micro_think") or "").strip()
        if existing_think:
            micro_think = existing_think.splitlines()[0][:180]
        else:
            micro_think = f"check line items vs total -> {str(bool(gt_final.get('is_total_valid'))).lower()}"

    rec = dict(row)
    rec["sample_id"] = f"p1m_synth_{idx:05d}_{row.get('sample_id', '')}"
    rec["schema_json"] = json.dumps(schema_obj, ensure_ascii=False, separators=(",", ":"))
    rec["ground_truth_json"] = json.dumps(gt_final, ensure_ascii=False, separators=(",", ":"))
    rec["micro_think"] = micro_think
    return rec


def assert_zero_val_leakage(rows: list[dict[str, Any]], val_paths: list[str | Path]) -> None:
    """Verify zero sample_id or image_path overlap against all validation sets."""
    ids = {str(r.get("sample_id", "")) for r in rows if r.get("sample_id")}
    imgs = {Path(str(r.get("image_path", ""))).as_posix() for r in rows if r.get("image_path")}
    for vp in val_paths:
        p = Path(vp)
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                vr = json.loads(line)
                vsid = str(vr.get("sample_id", ""))
                vimg = Path(str(vr.get("image_path", ""))).as_posix()
                if vsid and vsid in ids:
                    raise ValueError(f"Leakage: sample_id '{vsid}' found in {p}")
                if vimg and vimg in imgs:
                    raise ValueError(f"Leakage: image_path '{vimg}' found in {p}")


def generate_p1_master(
    real_inputs: list[str | Path],
    synth_inputs: list[str | Path],
    out_file: str | Path = "data/p1_master/p1_master_raw.jsonl",
    check_no_leak_against: list[str | Path] | None = None,
    max_real: int = 1600,
    max_synth: int = 700,
    seed: int = 2034,
) -> dict[str, Any]:
    """Build Part-1 Master dataset balancing semantic English remapped real docs and synthetic 30-domain rows."""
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

    out_records: list[dict[str, Any]] = []
    # Prioritize arithmetic-capable real invoices first up to ~320 true + false rows, then non-arith remapped real rows
    real_arith_true: list[dict[str, Any]] = []
    real_arith_false: list[dict[str, Any]] = []
    real_other: list[dict[str, Any]] = []
    for idx, r in enumerate(real_rows):
        gt_o = json.loads(r["ground_truth_json"])
        if _compute_real_invoice_arith(gt_o) is not None and (len(real_arith_true) < 160 or len(real_arith_false) < 160):
            rec = _remap_real_row(r, rng=rng, idx=idx, include_arith=True)
            if rec is not None:
                is_v = json.loads(rec["ground_truth_json"]).get("is_total_valid")
                if is_v is True and len(real_arith_true) < 160:
                    real_arith_true.append(rec)
                    continue
                if is_v is False and len(real_arith_false) < 160:
                    real_arith_false.append(rec)
                    continue
        if len(real_other) < max_real:
            rec = _remap_real_row(r, rng=rng, idx=idx, include_arith=False)
            if rec is not None:
                real_other.append(rec)

    n_arith_bal = min(len(real_arith_true), len(real_arith_false))
    chosen_real_arith = real_arith_true[: max(n_arith_bal, min(len(real_arith_true), 60))] + real_arith_false
    chosen_real = (chosen_real_arith + real_other)[:max_real]
    out_records.extend(chosen_real)

    # Synthetic Part 1: keep balanced arithmetic true/false when both exist, else include all available
    synth_arith_t = [r for r in synth_rows if "is_total_valid" in (r.get("schema_json") or "") and json.loads(r["ground_truth_json"]).get("is_total_valid") is True]
    synth_arith_f = [r for r in synth_rows if "is_total_valid" in (r.get("schema_json") or "") and json.loads(r["ground_truth_json"]).get("is_total_valid") is False]
    synth_non_arith = [r for r in synth_rows if "is_total_valid" not in (r.get("schema_json") or "")]
    if synth_arith_t and synth_arith_f:
        n_sa = min(len(synth_arith_t), len(synth_arith_f), max(1, max_synth // 4))
        chosen_synth_raw = synth_arith_t[:n_sa] + synth_arith_f[:n_sa]
    else:
        chosen_synth_raw = (synth_arith_t + synth_arith_f)[: max(1, max_synth // 2)]
    chosen_synth_raw = (chosen_synth_raw + synth_non_arith)[:max_synth]
    chosen_synth: list[dict[str, Any]] = []
    for idx, r in enumerate(chosen_synth_raw[:max_synth]):
        rec = _enrich_synth_row(r, rng=rng, idx=idx)
        if rec is not None:
            chosen_synth.append(rec)
    out_records.extend(chosen_synth)

    if check_no_leak_against:
        assert_zero_val_leakage(out_records, check_no_leak_against)

    rng.shuffle(out_records)
    out_p = Path(out_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_think = sum(1 for r in out_records if str(r.get("micro_think") or "").strip())
    return {
        "out_file": out_p.as_posix(),
        "total_rows": len(out_records),
        "real_remapped_rows": len(chosen_real),
        "synth_enriched_rows": len(chosen_synth),
        "real_arith_true": sum(1 for r in chosen_real if json.loads(r["ground_truth_json"]).get("is_total_valid") is True),
        "real_arith_false": sum(1 for r in chosen_real if json.loads(r["ground_truth_json"]).get("is_total_valid") is False),
        "conditional_think_rows": n_think,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the Part-1 Master dataset.")
    ap.add_argument("--real-inputs", nargs="+", required=True)
    ap.add_argument("--synth-inputs", nargs="+", required=True)
    ap.add_argument("--check-no-leak-against", nargs="+", default=None)
    ap.add_argument("--out-file", default="data/p1_master/p1_master_raw.jsonl")
    ap.add_argument("--max-real", type=int, default=1600)
    ap.add_argument("--max-synth", type=int, default=700)
    ap.add_argument("--seed", type=int, default=2034)
    args = ap.parse_args()

    res = generate_p1_master(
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
