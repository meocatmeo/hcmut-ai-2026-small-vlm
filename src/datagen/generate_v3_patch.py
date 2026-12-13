"""Patch v3 generator: Real5 degradations, diverse HTML layouts, clean-dirty pairs, and unseen Stress-Test."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from src.eval.scorer import normalize_key

from .augment import DocumentAugmentor, generate_negative_image
from .domains import (
    ALL_DOMAINS,
    UNSEEN_VAL_DOMAINS,
    DocumentSpec,
    FieldItem,
    _domain_to_group,
    _maybe_empty,
    build_part1_schema_and_gt,
    build_part2_gt,
    generate_domain_spec,
    make_counterfactual_erased_spec,
)
from .generate_surgical_patch import (
    _FLAT_BOX_THEMES,
    _GENERIC_FLAT_TITLES,
    _TRICKY_LABEL_SPECS,
    _apply_exact_rotation,
    _assert_pure_ascii_keys,
    _gen_val_for_kind,
)
from .templates import HtmlRenderer
from .vi_faker import ViFaker


def _build_open_vocab_spec(fk: ViFaker, rng: random.Random, idx: int, split: str = "train") -> DocumentSpec:
    """Create a varied open-vocabulary Vietnamese DocumentSpec across themes."""
    title = _GENERIC_FLAT_TITLES[idx % len(_GENERIC_FLAT_TITLES)]
    header = f"{fk.company_name()} {fk.address(short=True)}" if rng.random() < 0.85 else None
    chosen_specs = rng.sample(_TRICKY_LABEL_SPECS, k=rng.randint(5, 9))
    seen_norm: set[str] = set()
    fields: list[FieldItem] = []
    for lbl_vn, kind in chosen_specs:
        nk = normalize_key(lbl_vn)
        if not nk or nk in seen_norm:
            continue
        seen_norm.add(nk)
        raw_v = _gen_val_for_kind(fk, kind)
        val, ph = _maybe_empty(fk, raw_v, prob=0.26)
        fields.append(FieldItem(lbl_vn, val, nk, ph))

    footer = (
        rng.choice(
            [
                "Chứng từ lưu hành nội bộ và đối chiếu bản gốc.",
                "Vui lòng kiểm tra kỹ thông tin trước khi ký xác nhận.",
            ]
        )
        if rng.random() < 0.35
        else None
    )
    theme = _FLAT_BOX_THEMES[idx % len(_FLAT_BOX_THEMES)]
    return DocumentSpec(
        domain="v3_open_vocab_doc",
        domain_group="v3_patch",
        difficulty="L2",
        preferred_themes=[theme],
        document_title=title,
        header_info=header,
        flat_fields=fields,
        footer_note=footer,
        challenges=["open_vocab_labels", "null_fields"],
        split=split,
    )


def _make_record_for_spec(
    sample_id: str,
    task: str,
    spec: DocumentSpec,
    img_path: Path,
    clean_image_path: Path | None,
    rng: random.Random,
    challenges: list[str],
    source: str = "synthetic_v3",
) -> dict[str, Any]:
    if task == "part1_schema_guided":
        p1_schema, p1_gt, _ = build_part1_schema_and_gt(spec, rng=rng, permute_keys=True)
        schema_json = json.dumps(p1_schema, ensure_ascii=False, separators=(",", ":"))
        gt_json = json.dumps(p1_gt, ensure_ascii=False, separators=(",", ":"))
    else:
        schema_json = ""
        p2_gt = build_part2_gt(spec)
        _assert_pure_ascii_keys(p2_gt)
        gt_json = json.dumps(p2_gt, ensure_ascii=False, separators=(",", ":"))

    rec: dict[str, Any] = {
        "sample_id": sample_id,
        "task": task,
        "image_path": img_path.as_posix(),
        "schema_json": schema_json,
        "ground_truth_json": gt_json,
        "domain": spec.domain,
        "domain_group": _domain_to_group(spec.domain) if spec.domain != "v3_open_vocab_doc" else "v3_patch",
        "difficulty": spec.difficulty,
        "source": source,
        "challenges": challenges,
        "micro_think": "",
    }
    if clean_image_path is not None:
        rec["clean_image_path"] = clean_image_path.as_posix()
    return rec


def generate_v3_patch(
    out_dir: str | Path = "data/patch_v3",
    seed: int = 2027,
    n_real5_degraded: int = 600,
    n_hard_rot: int = 360,
    n_arith_p1: int = 240,
    n_null_neg: int = 240,
    n_stress_val: int = 160,
    use_playwright: bool = True,
) -> dict[str, Any]:
    """Generate zero-leakage Patch v3 dataset (train + unseen Stress-Test validation)."""
    out_path = Path(out_dir)
    img_dir = out_path / "images"
    clean_dir = out_path / "images_clean"
    stress_dir = out_path / "images_stress"
    for d in (img_dir, clean_dir, stress_dir):
        d.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    fk_train = ViFaker(seed=seed + 55555, split="train")
    fk_val = ViFaker(seed=seed + 999999, split="val")
    augmentor = DocumentAugmentor(seed=seed + 4444, rotation_prob=0.0)
    stress_aug = DocumentAugmentor(seed=seed + 8888, rotation_prob=0.0)

    seen_domains = [d for d in ALL_DOMAINS if d not in UNSEEN_VAL_DOMAINS]
    unseen_domains = sorted(UNSEEN_VAL_DOMAINS)
    arith_domains = [
        d for d in seen_domains
        if d in {"sieu_thi_in_nhiet", "hoa_don_gtgt", "bang_ke_chi_phi_kcb", "phieu_xuat_nhap_kho"}
    ]
    arith_unseen = [d for d in unseen_domains if d == "bao_gia_san_pham"] or unseen_domains

    train_rows: list[dict[str, Any]] = []
    stress_rows: list[dict[str, Any]] = []
    rot_pool_bias_180 = [180, 180, 90, 270]

    with HtmlRenderer(use_playwright=use_playwright) as renderer:
        # === TRAIN 1: Real5-degraded diverse-layout samples (with paired clean views) ===
        n_r5_p2 = (n_real5_degraded * 3) // 5  # 360/600 Part 2, 240/600 Part 1
        for i in range(n_real5_degraded):
            task = "part2_schema_induction" if i < n_r5_p2 else "part1_schema_guided"
            if rng.random() < 0.35:
                spec = _build_open_vocab_spec(fk_train, rng, i, split="train")
            else:
                dom = seen_domains[i % len(seen_domains)]
                spec = generate_domain_spec(dom, faker=fk_train)

            clean_img, _ = renderer.render(spec, rng=rng, diverse_layout=True)
            dirty_img, meta = augmentor.augment_hard(clean_img, allow_hard_rotation=False)

            clean_file = clean_dir / f"v3_r5_clean_{i:05d}.jpg"
            dirty_file = img_dir / f"v3_r5_{i:05d}.jpg"
            clean_img.save(clean_file, format="JPEG", quality=92)
            dirty_img.save(dirty_file, format="JPEG", quality=92)

            ch = list(dict.fromkeys(list(spec.challenges) + ["real5_degraded"] + list(meta["applied"])))
            train_rows.append(
                _make_record_for_spec(
                    sample_id=f"v3_r5_{i:05d}_{'p2' if task == 'part2_schema_induction' else 'p1'}",
                    task=task,
                    spec=spec,
                    img_path=dirty_file,
                    clean_image_path=clean_file,
                    rng=rng,
                    challenges=ch,
                )
            )

        # === TRAIN 2: Hard Rotation samples (50% rot_180, 25% rot_90, 25% rot_270) with clean pairs ===
        n_rot_p2 = (n_hard_rot * 220) // 360 if n_hard_rot >= 10 else (n_hard_rot + 1) // 2
        for i in range(n_hard_rot):
            task = "part2_schema_induction" if i < n_rot_p2 else "part1_schema_guided"
            if rng.random() < 0.25:
                spec = _build_open_vocab_spec(fk_train, rng, i + 1000, split="train")
            else:
                dom = seen_domains[i % len(seen_domains)]
                spec = generate_domain_spec(dom, faker=fk_train)

            clean_img, _ = renderer.render(spec, rng=rng, diverse_layout=True)
            aug_img, meta = augmentor.augment(clean_img, allow_hard_rotation=False)
            rot_deg = rot_pool_bias_180[i % len(rot_pool_bias_180)]
            aug_img = _apply_exact_rotation(aug_img, rot_deg)

            clean_file = clean_dir / f"v3_rot_clean_{i:05d}.jpg"
            dirty_file = img_dir / f"v3_rot_{i:05d}.jpg"
            clean_img.save(clean_file, format="JPEG", quality=92)
            aug_img.save(dirty_file, format="JPEG", quality=92)

            ch = list(dict.fromkeys(list(spec.challenges) + [f"rot_{rot_deg}"] + list(meta["applied"])))
            train_rows.append(
                _make_record_for_spec(
                    sample_id=f"v3_rot_{i:05d}_{'p2' if task == 'part2_schema_induction' else 'p1'}",
                    task=task,
                    spec=spec,
                    img_path=dirty_file,
                    clean_image_path=clean_file,
                    rng=rng,
                    challenges=ch,
                )
            )

        # === TRAIN 3: Direct 50/50 is_total_valid Part 1 arithmetic docs (0% <think>) ===
        target_true = n_arith_p1 // 2
        target_false = n_arith_p1 - target_true
        c_true = c_false = idx_a = 0
        while (c_true + c_false) < n_arith_p1:
            dom = arith_domains[idx_a % len(arith_domains)]
            spec = generate_domain_spec(dom, faker=fk_train)
            idx_a += 1
            if spec.table is None or spec.table.is_total_valid is None:
                continue
            is_v = bool(spec.table.is_total_valid)
            if (is_v and c_true >= target_true) or ((not is_v) and c_false >= target_false):
                continue
            if is_v:
                c_true += 1
            else:
                c_false += 1
            k_idx = c_true + c_false - 1
            clean_img, _ = renderer.render(spec, rng=rng, diverse_layout=True)
            if rng.random() < 0.45:
                aug_img, _ = augmentor.augment_hard(clean_img, allow_hard_rotation=False)
            else:
                aug_img, _ = augmentor.augment(clean_img, allow_hard_rotation=False)
            dirty_file = img_dir / f"v3_arith_{k_idx:05d}.jpg"
            aug_img.save(dirty_file, format="JPEG", quality=92)

            p1_schema, p1_gt, _ = build_part1_schema_and_gt(spec, rng=rng, permute_keys=True)
            p1_schema["is_total_valid"] = "boolean"
            p1_gt["is_total_valid"] = is_v
            train_rows.append(
                {
                    "sample_id": f"v3_arith_{k_idx:05d}_p1",
                    "task": "part1_schema_guided",
                    "image_path": dirty_file.as_posix(),
                    "schema_json": json.dumps(p1_schema, ensure_ascii=False, separators=(",", ":")),
                    "ground_truth_json": json.dumps(p1_gt, ensure_ascii=False, separators=(",", ":")),
                    "domain": spec.domain,
                    "domain_group": _domain_to_group(spec.domain),
                    "difficulty": spec.difficulty,
                    "source": "synthetic_v3",
                    "challenges": list(dict.fromkeys(list(spec.challenges) + ["arithmetic_check"])),
                    "micro_think": "",
                }
            )

        # === TRAIN 4: Null counterfactual (Part 1 & Part 2) + Negative {} (all 6 types) ===
        n_cf = n_null_neg // 2
        n_neg = n_null_neg - n_cf
        for i in range(n_cf):
            dom = seen_domains[i % len(seen_domains)]
            base_spec = generate_domain_spec(dom, faker=fk_train)
            cf_out = make_counterfactual_erased_spec(base_spec, rng)
            if cf_out is None:
                cf_spec = base_spec
            else:
                cf_spec, _, _ = cf_out
            clean_img, _ = renderer.render(cf_spec, rng=rng, diverse_layout=True)
            aug_img, _ = augmentor.augment(clean_img, allow_hard_rotation=False)
            task = "part2_schema_induction" if i % 2 == 0 else "part1_schema_guided"
            dirty_file = img_dir / f"v3_cf_{i:05d}.jpg"
            aug_img.save(dirty_file, format="JPEG", quality=92)
            train_rows.append(
                _make_record_for_spec(
                    sample_id=f"v3_cf_{i:05d}_{'p2' if task == 'part2_schema_induction' else 'p1'}",
                    task=task,
                    spec=cf_spec,
                    img_path=dirty_file,
                    clean_image_path=None,
                    rng=rng,
                    challenges=list(dict.fromkeys(list(cf_spec.challenges) + ["null_fields"])),
                )
            )

        for i in range(n_neg):
            dom = seen_domains[i % len(seen_domains)]
            base_spec = generate_domain_spec(dom, faker=fk_train)
            clean_img, _ = renderer.render(base_spec, rng=rng)
            neg_img, neg_kind = generate_negative_image(rng, base_doc_img=clean_img)
            neg_file = img_dir / f"v3_neg_{i:05d}.jpg"
            neg_img.save(neg_file, format="JPEG", quality=88)
            train_rows.append(
                {
                    "sample_id": f"v3_neg_{i:05d}_p2",
                    "task": "part2_schema_induction",
                    "image_path": neg_file.as_posix(),
                    "schema_json": "",
                    "ground_truth_json": "{}",
                    "domain": "negative_unreadable",
                    "domain_group": "negative",
                    "difficulty": "L4",
                    "source": "synthetic_negative",
                    "challenges": ["negative_sample", neg_kind],
                    "micro_think": "",
                }
            )

        # === STRESS-TEST VALIDATION SET (strictly UNSEEN_VAL_DOMAINS + negatives, zero leakage) ===
        n_st_r5 = (n_stress_val * 60) // 160 if n_stress_val >= 8 else max(1, n_stress_val // 4)
        n_st_rot = (n_stress_val * 40) // 160 if n_stress_val >= 8 else max(1, n_stress_val // 4)
        n_st_arith = (n_stress_val * 30) // 160 if n_stress_val >= 8 else max(1, n_stress_val // 4)
        n_st_neg = max(0, n_stress_val - n_st_r5 - n_st_rot - n_st_arith)

        # Stress 1: Real5 hard-degraded unseen
        for i in range(n_st_r5):
            dom = unseen_domains[i % len(unseen_domains)]
            spec = generate_domain_spec(dom, faker=fk_val)
            task = "part2_schema_induction" if i % 2 == 0 else "part1_schema_guided"
            clean_img, _ = renderer.render(spec, rng=rng, diverse_layout=True)
            dirty_img, meta = stress_aug.augment_hard(clean_img, allow_hard_rotation=False)
            sf = stress_dir / f"stress_r5_{i:05d}.jpg"
            dirty_img.save(sf, format="JPEG", quality=92)
            stress_rows.append(
                _make_record_for_spec(
                    sample_id=f"stress_r5_{i:05d}_{'p2' if task == 'part2_schema_induction' else 'p1'}",
                    task=task,
                    spec=spec,
                    img_path=sf,
                    clean_image_path=None,
                    rng=rng,
                    challenges=["real5_glare_blur_lowres"] + list(meta["applied"]),
                    source="stress_val",
                )
            )

        # Stress 2: rot_180 unseen
        for i in range(n_st_rot):
            dom = unseen_domains[i % len(unseen_domains)]
            spec = generate_domain_spec(dom, faker=fk_val)
            task = "part2_schema_induction" if i % 2 == 0 else "part1_schema_guided"
            clean_img, _ = renderer.render(spec, rng=rng, diverse_layout=True)
            aug_img, _ = stress_aug.augment(clean_img, allow_hard_rotation=False)
            aug_img = _apply_exact_rotation(aug_img, 180)
            sf = stress_dir / f"stress_rot180_{i:05d}.jpg"
            aug_img.save(sf, format="JPEG", quality=92)
            stress_rows.append(
                _make_record_for_spec(
                    sample_id=f"stress_rot180_{i:05d}_{'p2' if task == 'part2_schema_induction' else 'p1'}",
                    task=task,
                    spec=spec,
                    img_path=sf,
                    clean_image_path=None,
                    rng=rng,
                    challenges=["rot_180"],
                    source="stress_val",
                )
            )

        # Stress 3: is_total_valid 50/50 unseen
        st_true_target = n_st_arith // 2
        st_false_target = n_st_arith - st_true_target
        st_t = st_f = st_idx = 0
        while (st_t + st_f) < n_st_arith:
            dom = arith_unseen[st_idx % len(arith_unseen)]
            spec = generate_domain_spec(dom, faker=fk_val)
            st_idx += 1
            if spec.table is None or spec.table.is_total_valid is None:
                continue
            is_v = bool(spec.table.is_total_valid)
            if (is_v and st_t >= st_true_target) or ((not is_v) and st_f >= st_false_target):
                continue
            if is_v:
                st_t += 1
            else:
                st_f += 1
            k_idx = st_t + st_f - 1
            clean_img, _ = renderer.render(spec, rng=rng, diverse_layout=True)
            aug_img, _ = stress_aug.augment(clean_img, allow_hard_rotation=False)
            sf = stress_dir / f"stress_arith_{k_idx:05d}.jpg"
            aug_img.save(sf, format="JPEG", quality=92)
            p1_schema, p1_gt, _ = build_part1_schema_and_gt(spec, rng=rng, permute_keys=True)
            p1_schema["is_total_valid"] = "boolean"
            p1_gt["is_total_valid"] = is_v
            stress_rows.append(
                {
                    "sample_id": f"stress_arith_{k_idx:05d}_p1",
                    "task": "part1_schema_guided",
                    "image_path": sf.as_posix(),
                    "schema_json": json.dumps(p1_schema, ensure_ascii=False, separators=(",", ":")),
                    "ground_truth_json": json.dumps(p1_gt, ensure_ascii=False, separators=(",", ":")),
                    "domain": spec.domain,
                    "domain_group": _domain_to_group(spec.domain),
                    "difficulty": spec.difficulty,
                    "source": "stress_val",
                    "challenges": ["arithmetic_check"],
                    "micro_think": "",
                }
            )

        # Stress 4: Negative {} samples (no seen-domain text leaks because blurred/unreadable)
        for i in range(n_st_neg):
            dom = unseen_domains[i % len(unseen_domains)]
            base_spec = generate_domain_spec(dom, faker=fk_val)
            clean_img, _ = renderer.render(base_spec, rng=rng)
            neg_img, neg_kind = generate_negative_image(rng, base_doc_img=clean_img)
            sf = stress_dir / f"stress_neg_{i:05d}.jpg"
            neg_img.save(sf, format="JPEG", quality=88)
            stress_rows.append(
                {
                    "sample_id": f"stress_neg_{i:05d}_p2",
                    "task": "part2_schema_induction",
                    "image_path": sf.as_posix(),
                    "schema_json": "",
                    "ground_truth_json": "{}",
                    "domain": "negative_unreadable",
                    "domain_group": "negative",
                    "difficulty": "L4",
                    "source": "stress_val_negative",
                    "challenges": ["negative_sample", neg_kind],
                    "micro_think": "",
                }
            )

        renderer_backend = renderer.backend_used

    # Guard: assert zero overlap between train_rows and UNSEEN_VAL_DOMAINS / stress_rows
    bad_doms = {r["domain"] for r in train_rows} & UNSEEN_VAL_DOMAINS
    if bad_doms:
        raise AssertionError(f"v3 train leaked UNSEEN_VAL_DOMAINS: {bad_doms}")
    train_ids = {r["sample_id"] for r in train_rows}
    stress_ids = {r["sample_id"] for r in stress_rows}
    if train_ids & stress_ids:
        raise AssertionError(f"v3 sample_id collision: {train_ids & stress_ids}")

    train_out = out_path / "v3_train_raw.jsonl"
    with train_out.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stress_out = out_path / "val_stress_raw.jsonl"
    with stress_out.open("w", encoding="utf-8") as f:
        for r in stress_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "out_dir": out_path.as_posix(),
        "renderer_backend": renderer_backend,
        "train_samples": len(train_rows),
        "train_paired_clean": sum(1 for r in train_rows if r.get("clean_image_path")),
        "stress_val_samples": len(stress_rows),
    }
    (out_path / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate zero-leakage Patch v3 dataset + unseen stress validation.")
    ap.add_argument("--out-dir", type=str, default="data/patch_v3")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--n-real5-degraded", type=int, default=600)
    ap.add_argument("--n-hard-rot", type=int, default=360)
    ap.add_argument("--n-arith-p1", type=int, default=240)
    ap.add_argument("--n-null-neg", type=int, default=240)
    ap.add_argument("--n-stress-val", type=int, default=160)
    ap.add_argument("--no-playwright", action="store_true")
    args = ap.parse_args()

    summary = generate_v3_patch(
        out_dir=args.out_dir,
        seed=args.seed,
        n_real5_degraded=args.n_real5_degraded,
        n_hard_rot=args.n_hard_rot,
        n_arith_p1=args.n_arith_p1,
        n_null_neg=args.n_null_neg,
        n_stress_val=args.n_stress_val,
        use_playwright=not args.no_playwright,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
