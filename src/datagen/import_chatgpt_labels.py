"""Import and validate ChatGPT-annotated real Vietnamese document labels into BTC raw JSONL (Part 1 + Part 2)."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.datagen.build_sft_data import _assert_no_val_leakage
from src.eval.scorer import normalize_key

_NON_LABELED_P2_KEYS = frozenset({"header_info", "footer_note"})
_NATURAL_NULL_TRAPS = (
    "so_fax",
    "email",
    "ma_tra_cuu",
    "ghi_chu",
    "so_tai_khoan",
    "nguoi_ky",
    "ngay_hieu_luc",
    "ma_so_thue",
)
_FENCE_BLOCK_RE = re.compile(r"```(?:json|jsonl)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _strip_code_fences(raw_text: str) -> list[str]:
    """Return fenced blocks if present, else the stripped raw payload."""
    blocks = [m.group(1).strip() for m in _FENCE_BLOCK_RE.finditer(raw_text) if m.group(1).strip()]
    return blocks if blocks else [raw_text.strip()]


def _parse_label_payload(raw_text: str) -> list[dict[str, Any]]:
    """Parse ChatGPT output (.json array/dict/wrapper or .jsonl lines) into flat entry dicts."""
    entries: list[dict[str, Any]] = []
    for chunk in _strip_code_fences(raw_text):
        if not chunk:
            continue
        parsed: Any = None
        try:
            parsed = json.loads(chunk)
        except Exception:
            parsed = None

        if isinstance(parsed, list):
            entries.extend(item for item in parsed if isinstance(item, dict))
            continue
        if isinstance(parsed, dict):
            if any(k in parsed for k in ("items", "results", "labels", "data")):
                for k in ("items", "results", "labels", "data"):
                    val = parsed.get(k)
                    if isinstance(val, list):
                        entries.extend(item for item in val if isinstance(item, dict))
                        break
                continue
            if "image_id" in parsed or "part2_json" in parsed or "part1_json" in parsed:
                entries.append(parsed)
                continue
            # Mapping of {image_id: record_dict}
            for img_id, val in parsed.items():
                if isinstance(val, dict):
                    rec = dict(val)
                    rec.setdefault("image_id", str(img_id))
                    entries.append(rec)
            continue

        # Line-by-line JSONL fallback
        for line in chunk.splitlines():
            s = line.strip().rstrip(",")
            if not s or s in ("[", "]"):
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue
            if isinstance(obj, dict):
                entries.append(obj)
    return entries


def _sanitize_scalar(val: Any) -> Any:
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return str(val)
    s = re.sub(r"\s+", " ", str(val)).strip()
    if s.lower() in ("null", "none", "n/a", ""):
        return None
    return s


def sanitize_part2_dict(obj: Any) -> dict[str, Any] | None:
    """Recursively normalize Part 2 keys to BTC ASCII snake_case while preserving values."""
    if not isinstance(obj, dict):
        return None
    out: dict[str, Any] = {}
    for k, v in obj.items():
        nk = normalize_key(str(k))
        if not nk:
            continue
        if isinstance(v, dict):
            sub = sanitize_part2_dict(v)
            if sub:
                out[nk] = sub
        elif isinstance(v, list):
            clean_list: list[Any] = []
            for item in v:
                if isinstance(item, dict):
                    sub = sanitize_part2_dict(item)
                    if sub:
                        clean_list.append(sub)
                else:
                    sc = _sanitize_scalar(item)
                    if sc is not None:
                        clean_list.append(sc)
            if clean_list:
                out[nk] = clean_list
        else:
            out[nk] = _sanitize_scalar(v)
    return out


def _sanitize_part1_value(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k).strip(): _sanitize_part1_value(v) for k, v in val.items() if str(k).strip()}
    if isinstance(val, list):
        clean_list: list[Any] = []
        for item in val:
            if isinstance(item, dict):
                sub = {str(k).strip(): _sanitize_part1_value(v) for k, v in item.items() if str(k).strip()}
                if sub:
                    clean_list.append(sub)
            else:
                sc = _sanitize_scalar(item)
                if sc is not None:
                    clean_list.append(sc)
        return clean_list
    return _sanitize_scalar(val)


def _schema_from_value(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _schema_from_value(v) for k, v in val.items()}
    if isinstance(val, list):
        if val and isinstance(val[0], dict):
            merged_keys: dict[str, Any] = {}
            for row in val:
                if isinstance(row, dict):
                    for rk, rv in row.items():
                        if rk not in merged_keys:
                            merged_keys[str(rk)] = _schema_from_value(rv)
            return [merged_keys] if merged_keys else ["string"]
        return ["string"]
    if isinstance(val, bool):
        return "boolean"
    return "string"


def _align_gt_with_schema(schema: dict[str, Any], gt: dict[str, Any]) -> dict[str, Any]:
    aligned: dict[str, Any] = {}
    for k, sv in schema.items():
        if k not in gt:
            aligned[k] = [] if isinstance(sv, list) else (False if sv == "boolean" else None)
        elif isinstance(sv, dict) and isinstance(gt[k], dict):
            aligned[k] = _align_gt_with_schema(sv, gt[k])
        else:
            aligned[k] = gt[k]
    return aligned


def import_chatgpt_labels(
    manifest_path: str | Path,
    labels_dir: str | Path,
    output_raw_jsonl: str | Path,
    check_no_leak_against: list[str | Path] | None = None,
    add_natural_null_prob: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate ChatGPT label files against manifest.jsonl and write dual Part-1/Part-2 raw JSONL."""
    rng = random.Random(seed)
    manifest_fp = Path(manifest_path)
    if not manifest_fp.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_fp}")

    manifest_by_id: dict[str, dict[str, Any]] = {}
    with manifest_fp.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            manifest_by_id[str(item["image_id"])] = item

    lbl_root = Path(labels_dir)
    label_files = sorted(list(lbl_root.glob("*.json")) + list(lbl_root.glob("*.jsonl")))
    if not label_files:
        raise FileNotFoundError(f"No .json or .jsonl files found in {lbl_root}")

    parsed_by_id: dict[str, dict[str, Any]] = {}
    unmatched_ids: list[str] = []
    invalid_entries = 0

    for lf in label_files:
        raw_txt = lf.read_text(encoding="utf-8")
        for entry in _parse_label_payload(raw_txt):
            raw_id = str(entry.get("image_id") or entry.get("id") or entry.get("filename") or "").strip()
            norm_id = Path(raw_id).stem if raw_id else ""
            if not norm_id or norm_id not in manifest_by_id:
                if raw_id:
                    unmatched_ids.append(raw_id)
                else:
                    invalid_entries += 1
                continue
            parsed_by_id[norm_id] = entry

    out_rows: list[dict[str, Any]] = []
    domain_counts: Counter[str] = Counter()
    rejected_p2 = 0

    for img_id, entry in parsed_by_id.items():
        m = manifest_by_id[img_id]
        raw_p2 = entry.get("part2_json")
        if raw_p2 is None and isinstance(entry.get("ground_truth_json"), dict):
            raw_p2 = entry["ground_truth_json"]
        if isinstance(raw_p2, str):
            try:
                raw_p2 = json.loads(raw_p2)
            except Exception:
                raw_p2 = None

        san_p2 = sanitize_part2_dict(raw_p2)
        if san_p2 is None:
            rejected_p2 += 1
            continue
        is_blank_doc = bool(entry.get("is_blank_or_non_doc")) or (san_p2 == {})
        if not san_p2 and not is_blank_doc:
            rejected_p2 += 1
            continue

        domain = str(entry.get("domain") or m.get("domain_hint") or "real_viet_document")
        dgroup = str(m.get("domain_group") or "tong_hop_thuc_te")
        has_table = any(isinstance(v, list) and v and isinstance(v[0], dict) for v in san_p2.values())
        diff = str(entry.get("difficulty") or ("L3" if has_table else "L2"))
        if is_blank_doc and not san_p2:
            diff = "L4"

        domain_counts[domain] += 1
        challenges = list(dict.fromkeys(list(m.get("challenges") or ["real_world_image"])))

        # 1. Part 2 Schema Induction row
        out_rows.append(
            {
                "sample_id": f"cgpt_{img_id}_p2",
                "task": "part2_schema_induction",
                "image_path": str(m["image_path"]),
                "ground_truth_json": json.dumps(san_p2, ensure_ascii=False, separators=(",", ":")),
                "domain": domain,
                "domain_group": dgroup,
                "difficulty": diff,
                "source": "chatgpt_real_vn",
                "challenges": challenges,
                "micro_think": "",
            }
        )

        # 2. Part 1 Schema-Guided row (explicit part1_json/schema or clean derivation)
        raw_p1 = entry.get("part1_json")
        if isinstance(raw_p1, str):
            try:
                raw_p1 = json.loads(raw_p1)
            except Exception:
                raw_p1 = None
        raw_schema = entry.get("part1_schema")
        if isinstance(raw_schema, str):
            try:
                raw_schema = json.loads(raw_schema)
            except Exception:
                raw_schema = None

        if isinstance(raw_p1, dict) and raw_p1:
            p1_gt = {str(k).strip(): _sanitize_part1_value(v) for k, v in raw_p1.items() if str(k).strip()}
            p1_schema = (
                raw_schema
                if isinstance(raw_schema, dict) and raw_schema
                else _schema_from_value(p1_gt)
            )
            p1_gt = _align_gt_with_schema(p1_schema, p1_gt)
        else:
            p1_gt = {k: v for k, v in san_p2.items() if k not in _NON_LABELED_P2_KEYS}
            if not p1_gt and san_p2:
                p1_gt = dict(san_p2)
            if p1_gt and len(p1_gt) >= 3 and rng.random() < add_natural_null_prob:
                trap_cands = [t for t in _NATURAL_NULL_TRAPS if t not in p1_gt]
                if trap_cands:
                    p1_gt[rng.choice(trap_cands)] = None
            p1_schema = _schema_from_value(p1_gt)

        if p1_schema:
            out_rows.append(
                {
                    "sample_id": f"cgpt_{img_id}_p1",
                    "task": "part1_schema_guided",
                    "image_path": str(m["image_path"]),
                    "schema_json": json.dumps(p1_schema, ensure_ascii=False, separators=(",", ":")),
                    "ground_truth_json": json.dumps(p1_gt, ensure_ascii=False, separators=(",", ":")),
                    "domain": domain,
                    "domain_group": dgroup,
                    "difficulty": diff,
                    "source": "chatgpt_real_vn",
                    "challenges": challenges,
                    "micro_think": "",
                }
            )

    if check_no_leak_against:
        _assert_no_val_leakage(out_rows, check_no_leak_against)

    out_p = Path(output_raw_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "output_raw_jsonl": out_p.as_posix(),
        "label_files_read": len(label_files),
        "images_matched": len(parsed_by_id),
        "images_rejected_p2": rejected_p2,
        "unmatched_ids_count": len(unmatched_ids),
        "invalid_entries_count": invalid_entries,
        "total_rows_written": len(out_rows),
        "by_task": dict(Counter(r["task"] for r in out_rows)),
        "by_domain": dict(domain_counts),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Import ChatGPT-labeled Vietnamese doc JSONs into BTC raw JSONL.")
    ap.add_argument("--manifest", default="data/real_viet_for_chatgpt/manifest.jsonl")
    ap.add_argument("--labels-dir", default="data/real_viet_for_chatgpt/chatgpt_labels")
    ap.add_argument("--output", default="data/real_viet_for_chatgpt/chatgpt_labeled_raw.jsonl")
    ap.add_argument(
        "--check-no-leak-against",
        nargs="*",
        default=[
            "data/train_v1/val_indomain_raw.jsonl",
            "data/train_v1/val_unseen_raw.jsonl",
            "data/patch_v3/val_stress_raw.jsonl",
        ],
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import_chatgpt_labels(
        manifest_path=args.manifest,
        labels_dir=args.labels_dir,
        output_raw_jsonl=args.output,
        check_no_leak_against=args.check_no_leak_against,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
