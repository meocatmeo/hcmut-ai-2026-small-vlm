"""Expand verified real Vietnamese HF datasets (remaining splits & deduped rows) for Clean-Slate/v4 SFT."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from PIL import Image

from .augment import DocumentAugmentor
from .import_public import (
    _extract_pil_image,
    _load_mcocr_csv_rows,
    _resize_cap,
    convert_viet_invoices_row,
    convert_viet_mcocr_row,
    convert_viet_tablevqa_row,
)


def _existing_image_hashes(raw_paths: list[str | Path]) -> set[str]:
    hashes: set[str] = set()
    for p in raw_paths:
        fp = Path(p)
        if not fp.exists():
            continue
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                ip = str(row.get("image_path") or "")
                if ip and Path(ip).exists():
                    try:
                        with Image.open(ip) as im:
                            hashes.add(hashlib.md5(im.convert("RGB").tobytes()).hexdigest())
                    except Exception:
                        pass
    return hashes


def import_viet_hf_extra(
    out_dir: str | Path = "data/public_real_extra",
    dedup_against: list[str | Path] | None = None,
    max_per_bucket: int = 800,
    apply_real5_prob: float = 0.25,
    rotation_prob: float = 0.15,
    seed: int = 2028,
) -> dict[str, Any]:
    """Import non-duplicate Vietnamese invoices, receipts, and TableVQA splits from HF Hub."""
    from datasets import load_dataset

    rng = random.Random(seed)
    augmentor = DocumentAugmentor(seed=seed + 101, rotation_prob=0.0)
    out_path = Path(out_dir)
    img_dir = out_path / "images"
    clean_dir = out_path / "images_clean"
    img_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes = _existing_image_hashes([Path(p) for p in (dedup_against or [])])
    records: list[dict[str, Any]] = []
    per_bucket: dict[str, int] = {}
    errors: dict[str, str] = {}

    jobs: list[tuple[str, str, str | None, str, str, str, str]] = [
        ("viet_invoices_train_extra", "N9h1ax/Vietnamese_invoices", None, "train", "public_vietnamese_invoices", "thuong_mai_hoa_don", "L3"),
        ("viet_invoices_val", "N9h1ax/Vietnamese_invoices", None, "validation", "public_vietnamese_invoices", "thuong_mai_hoa_don", "L3"),
        ("viet_invoices_test", "N9h1ax/Vietnamese_invoices", None, "test", "public_vietnamese_invoices", "thuong_mai_hoa_don", "L3"),
        ("viet_mcocr_extra", "wuiynosuy/Bill_dataset_vietnamese", None, "train", "public_vietnamese_mcocr", "thuong_mai_hoa_don", "L3"),
        ("viet_tablevqa_extra", "YuukiAsuna/VietnameseTableVQA", "VNwtqa", "train", "public_vietnamese_tablevqa", "giao_duc_nhan_su", "L3"),
        ("viet_tablevqa_test", "YuukiAsuna/VietnameseTableVQA", "VNwtqa", "test", "public_vietnamese_tablevqa", "giao_duc_nhan_su", "L3"),
    ]

    mc_rows: list[dict[str, str]] | None = None
    seen_table_ids: set[str] = set()

    for b_name, hf_id, cfg_name, split, domain, dgroup, diff in jobs:
        kept = 0
        try:
            if b_name.startswith("viet_mcocr"):
                mc_rows = _load_mcocr_csv_rows()

            ds = (
                load_dataset(hf_id, cfg_name, split=split, streaming=True)
                if cfg_name
                else load_dataset(hf_id, split=split, streaming=True)
            )
            scan_limit = max_per_bucket * (10 if "tablevqa" in b_name else 3)
            for idx, row in enumerate(ds):
                if kept >= max_per_bucket or idx >= scan_limit:
                    break
                if b_name.startswith("viet_mcocr"):
                    if mc_rows is None or idx >= len(mc_rows):
                        break
                    row = dict(row)
                    row["_mcocr_csv_row"] = mc_rows[idx]
                    converted = convert_viet_mcocr_row(row, rng)
                elif b_name.startswith("viet_tablevqa"):
                    qa_id = str(row.get("qa_id") or "")
                    tbl_id = qa_id.rsplit("_", 1)[0] if "_" in qa_id else qa_id
                    if tbl_id and tbl_id in seen_table_ids:
                        continue
                    converted = convert_viet_tablevqa_row(row, rng)
                else:
                    converted = convert_viet_invoices_row(row, rng)

                if converted is None:
                    continue
                img = _extract_pil_image(row)
                if img is None:
                    continue
                img = _resize_cap(img, max_side=1600)
                img_hash = hashlib.md5(img.tobytes()).hexdigest()
                if img_hash in seen_hashes:
                    continue
                seen_hashes.add(img_hash)

                if b_name.startswith("viet_tablevqa"):
                    qa_id = str(row.get("qa_id") or "")
                    tbl_id = qa_id.rsplit("_", 1)[0] if "_" in qa_id else qa_id
                    if tbl_id:
                        seen_table_ids.add(tbl_id)

                challenges = ["real_world_image", "null_fields"]
                clean_path_str = ""
                if rng.random() < apply_real5_prob:
                    clean_f = clean_dir / f"{b_name}_clean_{kept:05d}.jpg"
                    img.save(clean_f, format="JPEG", quality=92)
                    clean_path_str = clean_f.as_posix()
                    img, meta = augmentor.augment_hard(img, allow_hard_rotation=True, rot_180_bias=True)
                    challenges.extend(["real5_degraded"] + list(meta["applied"]))
                elif rotation_prob > 0 and rng.random() < rotation_prob:
                    rot_deg = rng.choice([180, 180, 90, 270])
                    img = img.rotate(-rot_deg, expand=True)
                    challenges.append(f"rot_{rot_deg}")

                img_file = img_dir / f"{b_name}_{kept:05d}.jpg"
                img.save(img_file, format="JPEG", quality=90)
                schema_dict, gt_dict = converted

                rec: dict[str, Any] = {
                    "sample_id": f"pubx_{b_name}_{kept:05d}_p1",
                    "task": "part1_schema_guided",
                    "image_path": img_file.as_posix(),
                    "schema_json": json.dumps(schema_dict, ensure_ascii=False, separators=(",", ":")),
                    "ground_truth_json": json.dumps(gt_dict, ensure_ascii=False, separators=(",", ":")),
                    "domain": domain,
                    "domain_group": dgroup,
                    "difficulty": diff,
                    "source": f"public_{b_name}",
                    "challenges": list(dict.fromkeys(challenges)),
                    "micro_think": "",
                }
                if clean_path_str:
                    rec["clean_image_path"] = clean_path_str
                records.append(rec)
                kept += 1
        except Exception as exc:
            errors[b_name] = str(exc)
        per_bucket[b_name] = kept

    raw_out = out_path / "public_extra_p1_raw.jsonl"
    with raw_out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "out_dir": out_path.as_posix(),
        "total_imported": len(records),
        "per_bucket": per_bucket,
        "errors": errors,
    }
    (out_path / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Import additional deduped Vietnamese HF datasets.")
    ap.add_argument("--out-dir", default="data/public_real_extra")
    ap.add_argument("--dedup-against", nargs="*", default=["data/public_real/public_part1_raw.jsonl"])
    ap.add_argument("--max-per-bucket", type=int, default=800)
    ap.add_argument("--apply-real5-prob", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=2028)
    args = ap.parse_args()

    res = import_viet_hf_extra(
        out_dir=args.out_dir,
        dedup_against=args.dedup_against,
        max_per_bucket=args.max_per_bucket,
        apply_real5_prob=args.apply_real5_prob,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
