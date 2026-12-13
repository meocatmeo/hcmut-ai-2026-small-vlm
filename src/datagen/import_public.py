"""Import verified real-world public OCR/KIE HuggingFace datasets strictly as Part 1 (schema-guided) samples."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import random
import re
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from src.eval.scorer import normalize_key

PUBLIC_SOURCES: dict[str, dict[str, str]] = {
    "viet_invoices": {
        "hf_id": "N9h1ax/Vietnamese_invoices",
        "split": "train",
        "domain": "public_vietnamese_invoices",
        "domain_group": "thuong_mai_hoa_don",
        "difficulty": "L3",
    },
    "viet_mcocr": {
        "hf_id": "wuiynosuy/Bill_dataset_vietnamese",
        "split": "train",
        "domain": "public_vietnamese_mcocr",
        "domain_group": "thuong_mai_hoa_don",
        "difficulty": "L3",
        "mcocr_csv_repo": "tqhuyen/MC_OCR2021",
        "mcocr_csv_file": "mcocr_train_df.csv",
    },
    "viet_tablevqa": {
        "hf_id": "YuukiAsuna/VietnameseTableVQA",
        "config": "VNwtqa",
        "split": "train",
        "domain": "public_vietnamese_tablevqa",
        "domain_group": "giao_duc_nhan_su",
        "difficulty": "L3",
    },
    "funsd_json": {
        "hf_id": "davidle7/funsd-json",
        "split": "train",
        "domain": "public_funsd_forms",
        "domain_group": "hanh_chinh_phap_ly",
        "difficulty": "L4",
    },
    "docile100": {
        "hf_id": "Humayoun/DocILE100",
        "split": "train",
        "domain": "public_docile_invoices",
        "domain_group": "thuong_mai_hoa_don",
        "difficulty": "L4",
    },
    "viet_receipts": {
        "hf_id": "Tuan1704/deblurred_viet_receipt_dataset",
        "split": "train",
        "domain": "public_vietnamese_receipts",
        "domain_group": "thuong_mai_hoa_don",
        "difficulty": "L2",
    },
    "en_invoices_a4": {
        "hf_id": "mychen76/invoices-and-receipts_ocr_v1",
        "split": "train",
        "domain": "public_en_invoices_a4",
        "domain_group": "thuong_mai_hoa_don",
        "difficulty": "L4",
    },
    "cord": {
        "hf_id": "mychen76/receipt_cord_ocr_v2",
        "split": "train",
        "domain": "public_cord_receipts",
        "domain_group": "thuong_mai_hoa_don",
        "difficulty": "L3",
    },
    "sroie": {
        "hf_id": "podbilabs/sroie-donut",
        "split": "train",
        "domain": "public_sroie_receipts",
        "domain_group": "thuong_mai_hoa_don",
        "difficulty": "L1",
    },
    "viet_tables": {
        "hf_id": "beyoru/table_extractor_vietnamese",
        "split": "train",
        "domain": "public_vietnamese_tables",
        "domain_group": "giao_duc_nhan_su",
        "difficulty": "L3",
    },
}

# Verified high-quality single-image Vietnamese-first sources used by --sources all.
# Excluded from defaults: sroie (Malaysian), cord (Indonesian), en_invoices_a4 (English USD),
# viet_receipts (renders fake LaTeX '\item' text), and viet_tables (multi-page PDF mismatch).
# All excluded converters remain in PUBLIC_SOURCES for explicit opt-in via --sources <name>.
DEFAULT_PUBLIC_SOURCES: list[str] = [
    "viet_invoices",
    "viet_mcocr",
    "viet_tablevqa",
    "funsd_json",
    "docile100",
]

_TRAP_KEYS = [
    "bank_swift_code",
    "branch_code",
    "approver_name",
    "tax_authority_code",
    "internal_pin",
    "discount_voucher_code",
    "fax_number",
    "email",
    "currency_code",
    "warehouse_zone",
    "contract_addendum",
    "inspector_id",
    "ma_tra_cuu",
    "nguoi_phe_duyet",
    "so_fax",
    "chi_nhanh_phat_hanh",
    "ma_khuyen_mai",
    "ghi_chu_noi_bo",
    "cost_center_code",
    "iban_number",
]


def _safe_parse_obj(raw: Any) -> Any:
    """Safely parse JSON, double-encoded JSON, or Python dict literal strings."""
    if isinstance(raw, (dict, list)):
        return raw
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    for _ in range(2):
        if isinstance(s, str):
            try:
                parsed = json.loads(s)
                s = parsed
                continue
            except Exception:
                try:
                    parsed = ast.literal_eval(s)
                    s = parsed
                    continue
                except Exception:
                    return None
        break
    return s if isinstance(s, (dict, list)) else None


def _clean_val(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return str(v)
    s = re.sub(r"\s+", " ", str(v)).strip()
    return None if s == "" else s


def _infer_schema_from_gt(gt_obj: Any) -> Any:
    """Infer BTC concise schema template from a GT object."""
    if isinstance(gt_obj, dict):
        return {k: _infer_schema_from_gt(v) for k, v in gt_obj.items()}
    if isinstance(gt_obj, list):
        if not gt_obj:
            return []
        if isinstance(gt_obj[0], dict):
            # Union of keys across rows
            cols: dict[str, str] = {}
            for row in gt_obj:
                if isinstance(row, dict):
                    for rk in row.keys():
                        cols[rk] = "string"
            return [cols]
        return ["string"]
    if isinstance(gt_obj, bool):
        return "boolean"
    return "string | null"


def _finalize_part1_pair(
    gt_raw: dict[str, Any],
    rng: random.Random,
    max_flat_keys: int = 8,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Permute keys, optionally subsample flat keys, and inject 1-2 trap null fields."""
    if not gt_raw:
        return None

    keys = list(gt_raw.keys())
    if len(keys) > max_flat_keys:
        # Always keep list/dict fields, subsample scalar keys
        complex_k = [k for k in keys if isinstance(gt_raw[k], (list, dict))]
        scalar_k = [k for k in keys if k not in complex_k]
        keep_scalar = rng.sample(scalar_k, k=max(2, max_flat_keys - len(complex_k)))
        keys = complex_k + keep_scalar

    gt_dict = {k: gt_raw[k] for k in keys}
    schema_dict = _infer_schema_from_gt(gt_dict)

    # Inject 1-2 trap non-existent keys -> null
    traps = [t for t in _TRAP_KEYS if t not in gt_dict]
    for tk in rng.sample(traps, k=min(rng.randint(1, 2), len(traps))):
        gt_dict[tk] = None
        schema_dict[tk] = "string | null"

    # Random key order permutation
    all_k = list(gt_dict.keys())
    rng.shuffle(all_k)
    return {k: schema_dict[k] for k in all_k}, {k: gt_dict[k] for k in all_k}


class _HtmlTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._in_cell = False
        self._cur_row: list[str] | None = None
        self._cur_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._cur_row = []
        elif t in ("th", "td") and self._cur_row is not None:
            self._in_cell = True
            self._cur_cell = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("th", "td") and self._in_cell:
            self._in_cell = False
            txt = re.sub(r"\s+", " ", "".join(self._cur_cell)).strip()
            if self._cur_row is not None:
                self._cur_row.append(txt)
        elif t == "tr" and self._cur_row is not None:
            if any(c for c in self._cur_row):
                self.rows.append(self._cur_row)
            self._cur_row = None

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cur_cell.append(data)


def convert_viet_invoices_row(row: dict[str, Any], rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]] | None:
    obj = _safe_parse_obj(row.get("ground_truth"))
    if not isinstance(obj, dict):
        return None
    gt_parse = obj.get("gt_parse", obj)
    if not isinstance(gt_parse, dict):
        return None

    clean_gt: dict[str, Any] = {}
    for k, v in gt_parse.items():
        nk = normalize_key(k)
        if not nk:
            continue
        if isinstance(v, list):
            clean_rows = []
            for item in v:
                if isinstance(item, dict):
                    cr = {normalize_key(ik): _clean_val(iv) for ik, iv in item.items() if normalize_key(ik)}
                    if any(val is not None for val in cr.values()):
                        clean_rows.append(cr)
            if clean_rows:
                clean_gt[nk] = clean_rows
        else:
            clean_gt[nk] = _clean_val(v)
    return _finalize_part1_pair(clean_gt, rng)


def convert_viet_receipts_row(row: dict[str, Any], rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]] | None:
    ext = _safe_parse_obj(row.get("extractions"))
    if not isinstance(ext, dict):
        return None

    clean_gt: dict[str, Any] = {}
    for k, v in ext.items():
        nk = normalize_key(k)
        if not nk or len(nk) < 2 or len(nk) > 40:
            continue
        # Skip noisy OCR-corrupted key names (e.g., digits mixed oddly)
        if any(ch.isdigit() for ch in nk):
            continue
        cv = _clean_val(v)
        if cv is not None and len(str(cv)) <= 180:
            clean_gt[nk] = cv
    if len(clean_gt) < 2:
        return None
    return _finalize_part1_pair(clean_gt, rng)


def convert_en_invoices_a4_row(row: dict[str, Any], rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]] | None:
    pd = _safe_parse_obj(row.get("parsed_data"))
    if not isinstance(pd, dict):
        return None
    inner = _safe_parse_obj(pd.get("json"))
    if not isinstance(inner, dict):
        return None

    clean_gt: dict[str, Any] = {}
    header = inner.get("header")
    if isinstance(header, dict):
        for k, v in header.items():
            nk = normalize_key(k)
            if nk:
                clean_gt[nk] = _clean_val(v)

    summary = inner.get("summary")
    if isinstance(summary, dict):
        for k, v in summary.items():
            nk = normalize_key(k)
            if nk:
                clean_gt[nk] = _clean_val(v)

    items = inner.get("items")
    if isinstance(items, list) and items:
        clean_items = []
        for it in items[:15]:
            if isinstance(it, dict):
                ci = {normalize_key(ik): _clean_val(iv) for ik, iv in it.items() if normalize_key(ik)}
                if any(val is not None for val in ci.values()):
                    clean_items.append(ci)
        if clean_items:
            clean_gt["items"] = clean_items

    if not clean_gt:
        return None
    return _finalize_part1_pair(clean_gt, rng)


def convert_cord_row(row: dict[str, Any], rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]] | None:
    pd = _safe_parse_obj(row.get("parsed_data"))
    if not isinstance(pd, dict):
        return None
    inner = _safe_parse_obj(pd.get("json"))
    if not isinstance(inner, dict):
        return None

    clean_gt: dict[str, Any] = {}
    for k, v in inner.items():
        nk = normalize_key(k)
        if not nk:
            continue
        if isinstance(v, list):
            rows_list = []
            for it in v[:18]:
                if isinstance(it, dict):
                    ci = {normalize_key(ik): _clean_val(iv) for ik, iv in it.items() if normalize_key(ik)}
                    if any(val is not None for val in ci.values()):
                        rows_list.append(ci)
            if rows_list:
                clean_gt[nk] = rows_list
        elif isinstance(v, dict):
            sub = {normalize_key(sk): _clean_val(sv) for sk, sv in v.items() if normalize_key(sk)}
            if sub:
                clean_gt[nk] = sub
        else:
            clean_gt[nk] = _clean_val(v)

    if not clean_gt:
        return None
    return _finalize_part1_pair(clean_gt, rng)


def _load_mcocr_csv_rows(
    repo_id: str = "tqhuyen/MC_OCR2021",
    filename: str = "mcocr_train_df.csv",
) -> list[dict[str, str]]:
    """Load official MC-OCR 2021 CSV labels via hf_hub_download with direct URL fallback."""
    csv_text: str | None = None
    try:
        from huggingface_hub import hf_hub_download

        local_path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
        csv_text = Path(local_path).read_text(encoding="utf-8")
    except Exception:
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}),
            timeout=20,
        ) as resp:
            csv_text = resp.read().decode("utf-8")
    return list(csv.DictReader(io.StringIO(csv_text)))


def _strip_label_prefix(seg: str) -> str:
    """Strip 'Label : value' prefix only when the prefix has no digits and right side has digits."""
    m = re.match(r"^[^\d:\n]{1,30}:\s*(.+)$", seg.strip())
    if m and any(ch.isdigit() for ch in m.group(1)):
        return m.group(1).strip()
    return seg.strip()


def convert_viet_mcocr_row(row: dict[str, Any], rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]] | None:
    mc_row = row.get("_mcocr_csv_row")
    if not isinstance(mc_row, dict):
        return None

    qual_raw = mc_row.get("anno_image_quality")
    if qual_raw is not None and str(qual_raw).strip() != "":
        try:
            if float(qual_raw) < 0.45:
                return None
        except (TypeError, ValueError):
            pass

    anno_texts = str(mc_row.get("anno_texts") or "")
    anno_labels = str(mc_row.get("anno_labels") or "")
    if not anno_texts or not anno_labels:
        return None

    texts = [t.strip() for t in anno_texts.split("|||")]
    labels = [lb.strip().upper() for lb in anno_labels.split("|||")]
    if len(texts) != len(labels) or not texts:
        return None

    bill_text = row.get("text")
    if isinstance(bill_text, str) and bill_text.strip():
        norm_bill = normalize_key(bill_text).replace("_", " ")
        matched_seg = False
        for seg in texts:
            norm_seg = normalize_key(seg).replace("_", " ")
            if len(norm_seg) >= 4 and norm_seg in norm_bill:
                matched_seg = True
                break
        if not matched_seg:
            return None

    buckets: dict[str, list[str]] = {"SELLER": [], "ADDRESS": [], "TIMESTAMP": [], "TOTAL_COST": []}
    for seg, lb in zip(texts, labels):
        if lb in buckets and seg:
            buckets[lb].append(seg)

    seller = _clean_val(" ".join(buckets["SELLER"])) if buckets["SELLER"] else None
    address = _clean_val(", ".join(buckets["ADDRESS"])) if buckets["ADDRESS"] else None

    ts_parts = [_strip_label_prefix(s) for s in buckets["TIMESTAMP"]]
    ts_parts = [p for p in ts_parts if p]
    timestamp = _clean_val(" ".join(ts_parts)) if ts_parts else None

    cost_cands = [_strip_label_prefix(s) for s in buckets["TOTAL_COST"]]
    cost_cands = [c for c in cost_cands if any(ch.isdigit() for ch in c)]
    total_cost = _clean_val(cost_cands[-1]) if cost_cands else None

    clean_gt = {
        "ten_cua_hang": seller,
        "dia_chi": address,
        "ngay_gio": timestamp,
        "tong_tien": total_cost,
    }
    if sum(1 for v in clean_gt.values() if v is not None) < 2:
        return None
    return _finalize_part1_pair(clean_gt, rng)


def convert_viet_tablevqa_row(row: dict[str, Any], rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]] | None:
    html_text = row.get("text_html")
    if not isinstance(html_text, str):
        return None
    stripped = html_text.strip()
    if stripped.startswith('"') and stripped.endswith('"'):
        try:
            unwrapped = json.loads(stripped)
            if isinstance(unwrapped, str):
                html_text = unwrapped
        except Exception:
            pass
    if "<table" not in html_text.lower():
        return None
    if re.search(r"\b(rowspan|colspan)\s*=", html_text, re.IGNORECASE):
        return None

    parser = _HtmlTableParser()
    parser.feed(html_text)
    if len(parser.rows) < 3:
        return None

    headers = parser.rows[0]
    data_rows = parser.rows[1:]
    if not (2 <= len(headers) <= 8) or not (2 <= len(data_rows) <= 15):
        return None

    col_keys: list[str] = []
    seen_cols: dict[str, int] = {}
    empty_headers = 0
    for idx, h in enumerate(headers):
        if re.search(r"\.\d+$", h.strip()):
            return None
        nk = normalize_key(h)
        if not nk:
            empty_headers += 1
            ck = f"col_{idx + 1}"
        else:
            ck = nk
        if ck in seen_cols:
            seen_cols[ck] += 1
            ck = f"{ck}_{seen_cols[ck]}"
        else:
            seen_cols[ck] = 1
        col_keys.append(ck)

    if empty_headers == len(headers) or sum(1 for c in seen_cols.values() if c > 1) > 1:
        return None

    table_rows: list[dict[str, Any]] = []
    for r in data_rows:
        if len(r) != len(col_keys):
            return None
        row_obj = {ck: _clean_val(cell) for ck, cell in zip(col_keys, r)}
        if any(val is not None for val in row_obj.values()):
            table_rows.append(row_obj)

    if len(table_rows) < 2:
        return None
    return _finalize_part1_pair({"table_rows": table_rows}, rng)


def convert_funsd_json_row(row: dict[str, Any], rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]] | None:
    obj = _safe_parse_obj(row.get("text_output"))
    if not isinstance(obj, dict):
        return None
    form = obj.get("form")
    if not isinstance(form, list):
        return None

    id_map: dict[Any, dict[str, Any]] = {
        item["id"]: item for item in form if isinstance(item, dict) and "id" in item
    }
    clean_gt: dict[str, Any] = {}
    seen_keys: dict[str, int] = {}

    for item in form:
        if not isinstance(item, dict) or item.get("label") != "question":
            continue
        linking = item.get("linking")
        if not isinstance(linking, list) or not linking:
            continue
        q_text = str(item.get("text") or "").strip()
        nk = normalize_key(q_text)
        if not nk or not (2 <= len(nk) <= 45):
            continue

        ans_parts: list[str] = []
        seen_ans_ids: set[Any] = set()
        q_id = item.get("id")
        for pair in linking:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            target_id = pair[1] if pair[0] == q_id else (pair[0] if pair[1] == q_id else None)
            if target_id is None or target_id in seen_ans_ids:
                continue
            target = id_map.get(target_id)
            if not isinstance(target, dict) or target.get("label") != "answer":
                continue
            seen_ans_ids.add(target_id)
            t_txt = _clean_val(target.get("text"))
            if isinstance(t_txt, str) and t_txt:
                ans_parts.append(t_txt)

        if not ans_parts:
            continue
        ans = _clean_val(" ".join(ans_parts))
        if not isinstance(ans, str) or len(ans) > 220:
            continue

        if nk in seen_keys:
            seen_keys[nk] += 1
            final_k = f"{nk}_{seen_keys[nk]}"
        else:
            seen_keys[nk] = 1
            final_k = nk
        clean_gt[final_k] = ans

    if len(clean_gt) < 2:
        return None
    return _finalize_part1_pair(clean_gt, rng, max_flat_keys=10)


def _clean_docile_val(val: Any) -> tuple[Any, bool]:
    """Recursively clean DocILE JSON values while preserving explicit None leaves.

    Returns (cleaned_value, valid) where valid is False if any list of dicts exceeds 20 rows.
    """
    if val is None:
        return None, True
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for k, v in val.items():
            nk = normalize_key(k)
            if not nk:
                continue
            cv, ok = _clean_docile_val(v)
            if not ok:
                return None, False
            out[nk] = cv
        return out, True
    if isinstance(val, list):
        if len(val) > 20:
            return None, False
        out_list: list[Any] = []
        for item in val:
            if isinstance(item, dict):
                ci, ok = _clean_docile_val(item)
                if not ok:
                    return None, False
                if isinstance(ci, dict) and any(v is not None for v in ci.values()):
                    out_list.append(ci)
            else:
                ci, ok = _clean_docile_val(item)
                if not ok:
                    return None, False
                if ci is not None:
                    out_list.append(ci)
        return out_list, True
    return _clean_val(val), True


def convert_docile_row(row: dict[str, Any], rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]] | None:
    raw = row.get("text")
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    obj = _safe_parse_obj(s)
    if not isinstance(obj, dict):
        return None

    cleaned, ok = _clean_docile_val(obj)
    if not ok or not isinstance(cleaned, dict) or len(cleaned) < 2:
        return None
    return _finalize_part1_pair(cleaned, rng)


def convert_sroie_row(row: dict[str, Any], rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]] | None:
    obj = _safe_parse_obj(row.get("ground_truth"))
    if not isinstance(obj, dict):
        return None
    gt_parse = obj.get("gt_parse", obj)
    if not isinstance(gt_parse, dict):
        return None
    clean_gt = {normalize_key(k): _clean_val(v) for k, v in gt_parse.items() if normalize_key(k)}
    if not clean_gt:
        return None
    return _finalize_part1_pair(clean_gt, rng)


def convert_viet_tables_row(row: dict[str, Any], rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]] | None:
    html_text = row.get("text")
    if not isinstance(html_text, str) or "<table" not in html_text.lower():
        return None
    parser = _HtmlTableParser()
    parser.feed(html_text)
    if len(parser.rows) < 2:
        return None

    headers = parser.rows[0]
    col_keys: list[str] = []
    seen_cols: dict[str, int] = {}
    for idx, h in enumerate(headers):
        ck = normalize_key(h) or f"col_{idx+1}"
        if ck in seen_cols:
            seen_cols[ck] += 1
            ck = f"{ck}_{seen_cols[ck]}"
        else:
            seen_cols[ck] = 1
        col_keys.append(ck)

    table_rows: list[dict[str, Any]] = []
    for r in parser.rows[1:16]:
        if len(r) != len(col_keys):
            continue
        row_obj = {ck: _clean_val(cell) for ck, cell in zip(col_keys, r)}
        table_rows.append(row_obj)

    if not table_rows:
        return None
    return _finalize_part1_pair({"table_rows": table_rows}, rng)


CONVERTERS: dict[str, Callable[[dict[str, Any], random.Random], tuple[dict[str, Any], dict[str, Any]] | None]] = {
    "viet_invoices": convert_viet_invoices_row,
    "viet_mcocr": convert_viet_mcocr_row,
    "viet_tablevqa": convert_viet_tablevqa_row,
    "funsd_json": convert_funsd_json_row,
    "docile100": convert_docile_row,
    "viet_receipts": convert_viet_receipts_row,
    "en_invoices_a4": convert_en_invoices_a4_row,
    "cord": convert_cord_row,
    "sroie": convert_sroie_row,
    "viet_tables": convert_viet_tables_row,
}


def _extract_pil_image(row: dict[str, Any]) -> Image.Image | None:
    img_field = row.get("image")
    if isinstance(img_field, list):
        # Skip multi-page rows so a single page is never paired with another page's GT
        if len(img_field) != 1:
            return None
        img_field = img_field[0]
    if isinstance(img_field, Image.Image):
        return img_field.convert("RGB")
    if isinstance(img_field, dict) and img_field.get("bytes"):
        return Image.open(io.BytesIO(img_field["bytes"])).convert("RGB")
    if isinstance(img_field, dict) and img_field.get("path") and Path(img_field["path"]).exists():
        return Image.open(img_field["path"]).convert("RGB")
    return None


def _resize_cap(img: Image.Image, max_side: int = 1600) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img
    scale = max_side / float(longest)
    return img.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.Resampling.LANCZOS)


def import_public_datasets(
    sources: list[str] | None = None,
    max_per_source: int = 500,
    out_dir: str | Path = "data/public_real",
    rotation_prob: float = 0.12,
    seed: int = 42,
) -> dict[str, Any]:
    """Download & convert public HF OCR/KIE datasets into Part 1 raw JSONL."""
    from datasets import load_dataset

    rng = random.Random(seed)
    out_path = Path(out_dir)
    img_dir = out_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    selected = list(DEFAULT_PUBLIC_SOURCES) if (not sources or "all" in sources) else sources
    records: list[dict[str, Any]] = []
    per_source_counts: dict[str, int] = {}
    errors: dict[str, str] = {}
    seen_img_hashes: set[str] = set()

    for src_name in selected:
        if src_name not in PUBLIC_SOURCES:
            errors[src_name] = f"Unknown source '{src_name}'"
            continue
        meta = PUBLIC_SOURCES[src_name]
        converter = CONVERTERS[src_name]
        kept = 0
        try:
            mc_rows: list[dict[str, str]] | None = None
            if src_name == "viet_mcocr":
                mc_rows = _load_mcocr_csv_rows(
                    repo_id=meta.get("mcocr_csv_repo", "tqhuyen/MC_OCR2021"),
                    filename=meta.get("mcocr_csv_file", "mcocr_train_df.csv"),
                )

            seen_table_ids: set[str] = set()
            scan_limit = max_per_source * (12 if src_name == "viet_tablevqa" else 4)

            cfg_name = meta.get("config")
            if cfg_name:
                ds = load_dataset(meta["hf_id"], cfg_name, split=meta["split"], streaming=True)
            else:
                ds = load_dataset(meta["hf_id"], split=meta["split"], streaming=True)

            for idx, row in enumerate(ds):
                if kept >= max_per_source:
                    break
                if idx >= scan_limit:
                    break

                if src_name == "viet_mcocr":
                    if mc_rows is None or idx >= len(mc_rows):
                        break
                    row = dict(row)
                    row["_mcocr_csv_row"] = mc_rows[idx]

                if src_name == "viet_tablevqa":
                    qa_id = str(row.get("qa_id") or "")
                    tbl_id = qa_id.rsplit("_", 1)[0] if "_" in qa_id else qa_id
                    if tbl_id and tbl_id in seen_table_ids:
                        continue

                converted = converter(row, rng)
                if converted is None:
                    continue
                img = _extract_pil_image(row)
                if img is None:
                    continue

                if src_name == "viet_tablevqa":
                    qa_id = str(row.get("qa_id") or "")
                    tbl_id = qa_id.rsplit("_", 1)[0] if "_" in qa_id else qa_id
                    if tbl_id:
                        seen_table_ids.add(tbl_id)

                img = _resize_cap(img, max_side=1600)
                img_hash = hashlib.md5(img.tobytes()).hexdigest()
                if img_hash in seen_img_hashes:
                    continue
                seen_img_hashes.add(img_hash)

                rot_deg = 0
                challenges = ["real_world_image", "null_fields"]
                micro_think = ""
                if rotation_prob > 0 and rng.random() < rotation_prob:
                    rot_deg = rng.choice([90, 180, 270])
                    img = img.rotate(-rot_deg, expand=True)
                    challenges.append(f"rot_{rot_deg}")
                    micro_think = f"rot:{rot_deg}"

                img_file = f"{src_name}_{kept:05d}.jpg"
                img.save(img_dir / img_file, format="JPEG", quality=90)
                schema_dict, gt_dict = converted

                records.append(
                    {
                        "sample_id": f"pub_{src_name}_{kept:05d}_p1",
                        "task": "part1_schema_guided",
                        "image_path": (img_dir / img_file).as_posix(),
                        "schema_json": json.dumps(schema_dict, ensure_ascii=False, separators=(",", ":")),
                        "ground_truth_json": json.dumps(gt_dict, ensure_ascii=False, separators=(",", ":")),
                        "domain": meta["domain"],
                        "domain_group": meta["domain_group"],
                        "difficulty": meta["difficulty"],
                        "source": f"public_{src_name}",
                        "challenges": challenges,
                        "micro_think": micro_think,
                    }
                )
                kept += 1
        except Exception as exc:
            errors[src_name] = str(exc)
        per_source_counts[src_name] = kept

    raw_out = out_path / "public_part1_raw.jsonl"
    with raw_out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "out_dir": out_path.as_posix(),
        "total_imported": len(records),
        "per_source": per_source_counts,
        "errors": errors,
    }
    (out_path / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Import public HuggingFace OCR/KIE datasets into Part 1 format.")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["all"],
        help=f"Subset of {list(PUBLIC_SOURCES.keys())} or 'all'.",
    )
    parser.add_argument("--max-per-source", type=int, default=500)
    parser.add_argument("--out-dir", type=str, default="data/public_real")
    parser.add_argument("--rotation-prob", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = import_public_datasets(
        sources=args.sources,
        max_per_source=args.max_per_source,
        out_dir=args.out_dir,
        rotation_prob=args.rotation_prob,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
