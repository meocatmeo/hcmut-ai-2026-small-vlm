"""CLI pipeline to generate 30-domain synthetic docs, negative samples, and counterfactual mDPO pairs."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from src.config.prompts import build_messages, build_submission_config

from .augment import DocumentAugmentor, generate_negative_image
from .domains import (
    ALL_DOMAINS,
    UNSEEN_VAL_DOMAINS,
    DocumentSpec,
    build_part1_schema_and_gt,
    build_part2_gt,
    generate_domain_spec,
    make_counterfactual_erased_spec,
)
from .templates import HtmlRenderer
from .vi_faker import ViFaker


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _make_doc_pair_records(
    sample_prefix: str,
    image_rel_path: str,
    spec: DocumentSpec,
    rng: random.Random,
    rotation_deg: int,
    source_tag: str = "synthetic",
) -> list[dict[str, Any]]:
    """Create both Part 1 and Part 2 raw records for a single rendered document."""
    challenges = list(spec.challenges)
    if rotation_deg in (90, 180, 270) and f"rot_{rotation_deg}" not in challenges:
        challenges.append(f"rot_{rotation_deg}")

    # Part 1
    p1_schema, p1_gt, p1_arith_think = build_part1_schema_and_gt(spec, rng=rng, permute_keys=True)
    p1_think_parts = []
    if rotation_deg in (90, 180, 270):
        p1_think_parts.append(f"rot:{rotation_deg}")
    if p1_arith_think:
        p1_think_parts.append(p1_arith_think)

    rec_p1 = {
        "sample_id": f"{sample_prefix}_p1",
        "task": "part1_schema_guided",
        "image_path": image_rel_path,
        "schema_json": json.dumps(p1_schema, ensure_ascii=False, separators=(",", ":")),
        "ground_truth_json": json.dumps(p1_gt, ensure_ascii=False, separators=(",", ":")),
        "domain": spec.domain,
        "domain_group": spec.domain_group,
        "difficulty": spec.difficulty,
        "source": source_tag,
        "challenges": challenges,
        "micro_think": ";".join(p1_think_parts),
    }

    # Part 2
    p2_gt = build_part2_gt(spec)
    p2_think = f"rot:{rotation_deg};doc:1" if rotation_deg in (90, 180, 270) else ""
    rec_p2 = {
        "sample_id": f"{sample_prefix}_p2",
        "task": "part2_schema_induction",
        "image_path": image_rel_path,
        "schema_json": "",
        "ground_truth_json": json.dumps(p2_gt, ensure_ascii=False, separators=(",", ":")),
        "domain": spec.domain,
        "domain_group": spec.domain_group,
        "difficulty": spec.difficulty,
        "source": source_tag,
        "challenges": challenges,
        "micro_think": p2_think,
    }
    return [rec_p1, rec_p2]


def _make_negative_records(
    sample_prefix: str,
    image_rel_path: str,
    neg_kind: str,
    spec_template: DocumentSpec,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Create negative-sample records (blank/blurry/non-doc -> {} for Part 2, all-null for Part 1)."""
    p1_schema, _p1_gt_orig, _ = build_part1_schema_and_gt(spec_template, rng=rng, permute_keys=True)
    # Remove boolean is_total_valid or set every field to null for unreadable image
    p1_null_schema = {k: v for k, v in p1_schema.items() if k != "is_total_valid"}
    p1_null_gt = {k: None for k in p1_null_schema}

    rec_p1 = {
        "sample_id": f"{sample_prefix}_neg_p1",
        "task": "part1_schema_guided",
        "image_path": image_rel_path,
        "schema_json": json.dumps(p1_null_schema, ensure_ascii=False, separators=(",", ":")),
        "ground_truth_json": json.dumps(p1_null_gt, ensure_ascii=False, separators=(",", ":")),
        "domain": "negative_unreadable",
        "domain_group": "negative",
        "difficulty": "L4",
        "source": "synthetic_negative",
        "challenges": ["negative_sample", neg_kind],
        "micro_think": "blank;doc:0",
    }
    rec_p2 = {
        "sample_id": f"{sample_prefix}_neg_p2",
        "task": "part2_schema_induction",
        "image_path": image_rel_path,
        "schema_json": "",
        "ground_truth_json": "{}",
        "domain": "negative_unreadable",
        "domain_group": "negative",
        "difficulty": "L4",
        "source": "synthetic_negative",
        "challenges": ["negative_sample", neg_kind],
        "micro_think": "blank;doc:0",
    }
    return [rec_p1, rec_p2]


def generate_dataset(
    num_docs: int = 100,
    out_dir: str | Path = "data/generated",
    seed: int = 42,
    rotation_prob: float = 0.18,
    counterfactual_ratio: float = 0.2,
    negative_ratio: float = 0.08,
    include_unseen_val: bool = True,
    use_playwright: bool = True,
    use_augraphy: bool = False,
    use_micro_think: bool = True,
) -> dict[str, Any]:
    """Generate synthetic images, zero-leakage JSONL splits, and disjoint Stage-2 preference pairs."""
    out_path = Path(out_dir)
    img_dir = out_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    train_faker = ViFaker(seed=seed, split="train")
    val_in_faker = ViFaker(seed=seed + 25000, split="train")
    val_unseen_faker = ViFaker(seed=seed + 50000, split="val")
    pref_faker = ViFaker(seed=seed + 90000, split="train")

    augmentor = DocumentAugmentor(
        seed=seed + 1000,
        rotation_prob=rotation_prob,
        use_augraphy_if_available=use_augraphy,
    )
    sub_cfg = build_submission_config(use_micro_think=use_micro_think)

    seen_domains = [d for d in ALL_DOMAINS if not include_unseen_val or d not in UNSEEN_VAL_DOMAINS]
    unseen_domains = sorted(UNSEEN_VAL_DOMAINS) if include_unseen_val else []

    n_val_indomain = max(5, round(num_docs * 0.1))
    n_val_unseen = max(len(unseen_domains), round(num_docs * 0.1)) if include_unseen_val else 0
    n_pref_cf = max(2, round(num_docs * counterfactual_ratio)) if counterfactual_ratio > 0 else 0
    n_pref_neg = max(1, round(num_docs * negative_ratio)) if negative_ratio > 0 else 0

    train_rows: list[dict[str, Any]] = []
    val_in_rows: list[dict[str, Any]] = []
    val_unseen_rows: list[dict[str, Any]] = []
    pref_rows: list[dict[str, Any]] = []

    with HtmlRenderer(use_playwright=use_playwright) as renderer:
        # 1. Stage-1 SFT training docs (cover all seen domains first before injecting negatives)
        for i in range(num_docs):
            dom = seen_domains[i % len(seen_domains)]
            spec = generate_domain_spec(dom, faker=train_faker)
            clean_img, theme = renderer.render(spec, rng=rng)

            is_neg = (i >= len(seen_domains) or num_docs <= len(seen_domains)) and (rng.random() < negative_ratio)
            if is_neg:
                neg_img, neg_kind = generate_negative_image(rng, base_doc_img=clean_img)
                img_file = f"train_{i:05d}_neg.jpg"
                neg_img.save(img_dir / img_file, format="JPEG", quality=88)
                rel = (img_dir / img_file).as_posix()
                train_rows.extend(_make_negative_records(f"train_{i:05d}", rel, neg_kind, spec, rng))
                continue

            aug_img, aug_meta = augmentor.augment(clean_img, allow_hard_rotation=True)
            img_file = f"train_{i:05d}_{dom}.jpg"
            aug_img.save(img_dir / img_file, format="JPEG", quality=92)
            rel = (img_dir / img_file).as_posix()

            recs = _make_doc_pair_records(f"train_{i:05d}", rel, spec, rng, aug_meta["rotation_deg"])
            train_rows.extend(recs)

            # Separate SFT counterfactual null training examples (not reused in Stage 2 preference!)
            if rng.random() < counterfactual_ratio:
                cf_out = make_counterfactual_erased_spec(spec, rng)
                if cf_out is not None:
                    cf_spec, _, _ = cf_out
                    cf_clean, _ = renderer.render(cf_spec, rng=rng, theme=theme)
                    cf_aug, _cf_meta = augmentor.augment(cf_clean, allow_hard_rotation=False)
                    cf_file = f"train_{i:05d}_{dom}_cf.jpg"
                    cf_aug.save(img_dir / cf_file, format="JPEG", quality=92)
                    cf_rel = (img_dir / cf_file).as_posix()
                    cf_p2_gt = build_part2_gt(cf_spec)
                    train_rows.append(
                        {
                            "sample_id": f"train_cf_{i:05d}_p2",
                            "task": "part2_schema_induction",
                            "image_path": cf_rel,
                            "schema_json": "",
                            "ground_truth_json": json.dumps(cf_p2_gt, ensure_ascii=False, separators=(",", ":")),
                            "domain": cf_spec.domain,
                            "domain_group": cf_spec.domain_group,
                            "difficulty": cf_spec.difficulty,
                            "source": "synthetic_counterfactual",
                            "challenges": cf_spec.challenges,
                            "micro_think": "",
                        }
                    )

        # 2. Dedicated Disjoint Stage-2 SimPO+mDPO Preference Pool (zero overlap with train_raw.jsonl!)
        for k_cf in range(n_pref_cf):
            dom = seen_domains[k_cf % len(seen_domains)]
            base_spec = generate_domain_spec(dom, faker=pref_faker)
            cf_out = make_counterfactual_erased_spec(base_spec, rng)
            if cf_out is None:
                continue
            cf_spec, _, _ = cf_out
            _, theme = renderer.render(base_spec, rng=rng)
            cf_clean, _ = renderer.render(cf_spec, rng=rng, theme=theme)
            cf_aug, _ = augmentor.augment(cf_clean, allow_hard_rotation=False)
            cf_file = f"pref_{k_cf:05d}_{dom}_cf.jpg"
            cf_aug.save(img_dir / cf_file, format="JPEG", quality=92)
            cf_rel = (img_dir / cf_file).as_posix()

            cf_p2_gt = build_part2_gt(cf_spec)
            orig_p2_gt = build_part2_gt(base_spec)
            cf_p2_rec = {
                "sample_id": f"pref_cf_{k_cf:05d}_p2",
                "task": "part2_schema_induction",
                "image_path": cf_rel,
                "schema_json": "",
                "ground_truth_json": json.dumps(cf_p2_gt, ensure_ascii=False, separators=(",", ":")),
                "domain": cf_spec.domain,
                "domain_group": cf_spec.domain_group,
                "difficulty": cf_spec.difficulty,
                "source": "synthetic_counterfactual",
                "challenges": cf_spec.challenges,
                "micro_think": "",
            }
            pref_rows.append(
                {
                    "sample_id": f"pref_cf_{k_cf:05d}_p2",
                    "task": "part2_schema_induction",
                    "image_path": cf_rel,
                    "schema_json": "",
                    "prompt": build_messages(cf_p2_rec, config=sub_cfg, include_image_obj=False),
                    "chosen": json.dumps(cf_p2_gt, ensure_ascii=False, separators=(",", ":")),
                    "rejected": json.dumps(orig_p2_gt, ensure_ascii=False, separators=(",", ":")),
                    "pair_type": "counterfactual_erased_null",
                }
            )

        for k_neg in range(n_pref_neg):
            dom = seen_domains[k_neg % len(seen_domains)]
            base_spec = generate_domain_spec(dom, faker=pref_faker)
            clean_img, _ = renderer.render(base_spec, rng=rng)
            neg_img, neg_kind = generate_negative_image(rng, base_doc_img=clean_img)
            img_file = f"pref_neg_{k_neg:05d}.jpg"
            neg_img.save(img_dir / img_file, format="JPEG", quality=88)
            rel = (img_dir / img_file).as_posix()
            neg_recs = _make_negative_records(f"pref_neg_{k_neg:05d}", rel, neg_kind, base_spec, rng)
            orig_p2 = build_part2_gt(base_spec)
            pref_rows.append(
                {
                    "sample_id": f"pref_neg_{k_neg:05d}_p2",
                    "task": "part2_schema_induction",
                    "image_path": rel,
                    "schema_json": "",
                    "prompt": build_messages(neg_recs[1], config=sub_cfg, include_image_obj=False),
                    "chosen": "<think>blank;doc:0</think>{}" if use_micro_think else "{}",
                    "rejected": json.dumps(orig_p2, ensure_ascii=False, separators=(",", ":")),
                    "pair_type": "negative_blur_hallucination",
                }
            )

        # 3. In-domain validation docs (fresh seed, disjoint images)
        for j in range(n_val_indomain):
            dom = seen_domains[j % len(seen_domains)]
            spec = generate_domain_spec(dom, faker=val_in_faker)
            clean_img, _ = renderer.render(spec, rng=rng)
            if j == n_val_indomain - 1:
                neg_img, neg_kind = generate_negative_image(rng, base_doc_img=clean_img)
                img_file = f"val_in_{j:05d}_neg.jpg"
                neg_img.save(img_dir / img_file, format="JPEG", quality=88)
                val_in_rows.extend(_make_negative_records(f"val_in_{j:05d}", (img_dir / img_file).as_posix(), neg_kind, spec, rng))
            else:
                aug_img, aug_meta = augmentor.augment(clean_img, allow_hard_rotation=True)
                img_file = f"val_in_{j:05d}_{dom}.jpg"
                aug_img.save(img_dir / img_file, format="JPEG", quality=92)
                val_in_rows.extend(_make_doc_pair_records(f"val_in_{j:05d}", (img_dir / img_file).as_posix(), spec, rng, aug_meta["rotation_deg"]))

        # 4. Out-of-domain validation docs (disjoint domains + disjoint ViFaker entities + disjoint trap keys)
        for k in range(n_val_unseen):
            dom = unseen_domains[k % len(unseen_domains)]
            spec = generate_domain_spec(dom, faker=val_unseen_faker)
            clean_img, _ = renderer.render(spec, rng=rng)
            aug_img, aug_meta = augmentor.augment(clean_img, allow_hard_rotation=True)
            img_file = f"val_unseen_{k:05d}_{dom}.jpg"
            aug_img.save(img_dir / img_file, format="JPEG", quality=92)
            val_unseen_rows.extend(_make_doc_pair_records(f"val_unseen_{k:05d}", (img_dir / img_file).as_posix(), spec, rng, aug_meta["rotation_deg"]))

        renderer_backend = renderer.backend_used

    # Pairwise zero-leakage invariant assertion across all generated splits
    split_img_sets = [
        ("train", {r["image_path"] for r in train_rows}),
        ("val_indomain", {r["image_path"] for r in val_in_rows}),
        ("val_unseen", {r["image_path"] for r in val_unseen_rows}),
        ("preference", {r["image_path"] for r in pref_rows}),
    ]
    for i_s in range(len(split_img_sets)):
        for j_s in range(i_s + 1, len(split_img_sets)):
            n1, s1 = split_img_sets[i_s]
            n2, s2 = split_img_sets[j_s]
            overlap = s1 & s2
            if overlap:
                raise AssertionError(f"Data leakage detected between {n1} and {n2}: {list(overlap)[:3]}")

    _write_jsonl(out_path / "train_raw.jsonl", train_rows)
    _write_jsonl(out_path / "val_indomain_raw.jsonl", val_in_rows)
    _write_jsonl(out_path / "val_unseen_raw.jsonl", val_unseen_rows)
    _write_jsonl(out_path / "preference_counterfactual.jsonl", pref_rows)

    summary = {
        "out_dir": out_path.as_posix(),
        "renderer_backend": renderer_backend,
        "train_samples": len(train_rows),
        "val_indomain_samples": len(val_in_rows),
        "val_unseen_samples": len(val_unseen_rows),
        "preference_pairs": len(pref_rows),
        "domains_total": len(ALL_DOMAINS),
    }
    (out_path / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 30-domain synthetic Vietnamese OCR dataset.")
    parser.add_argument("--num-docs", type=int, default=100, help="Number of base training documents to synthesize.")
    parser.add_argument("--out-dir", type=str, default="data/generated", help="Output directory.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rotation-prob", type=float, default=0.18)
    parser.add_argument("--counterfactual-ratio", type=float, default=0.20)
    parser.add_argument("--negative-ratio", type=float, default=0.08)
    parser.add_argument("--no-unseen-val", action="store_true", help="Put all 30 domains in train instead of holding 5 unseen.")
    parser.add_argument("--no-playwright", action="store_true", help="Use Pillow fallback renderer directly.")
    parser.add_argument("--use-augraphy", action="store_true", help="Enable Augraphy if installed.")
    parser.add_argument("--no-micro-think", action="store_true")
    args = parser.parse_args()

    summary = generate_dataset(
        num_docs=args.num_docs,
        out_dir=args.out_dir,
        seed=args.seed,
        rotation_prob=args.rotation_prob,
        counterfactual_ratio=args.counterfactual_ratio,
        negative_ratio=args.negative_ratio,
        include_unseen_val=not args.no_unseen_val,
        use_playwright=not args.no_playwright,
        use_augraphy=args.use_augraphy,
        use_micro_think=not args.no_micro_think,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
