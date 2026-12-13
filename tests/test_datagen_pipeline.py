"""Tests for all 30 domains, image rendering, augmentations, counterfactual pairs, and negative samples."""

import json
import random
import tempfile
import unittest
from pathlib import Path

from src.datagen.augment import DocumentAugmentor, generate_negative_image
from src.datagen.domains import (
    ALL_DOMAINS,
    build_part1_schema_and_gt,
    build_part2_gt,
    generate_domain_spec,
    make_counterfactual_erased_spec,
)
from src.datagen.generate_dataset import generate_dataset
from src.datagen.templates import HtmlRenderer, render_document_html
from src.datagen.vi_faker import ViFaker
from src.eval.scorer import compute_btc_reward, flatten_leaves, normalize_key, score_part1_sample, score_part2_sample


def _assert_all_keys_normalized(test_case: unittest.TestCase, obj: object) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            test_case.assertEqual(k, normalize_key(k), f"Key '{k}' violates normalize_key")
            _assert_all_keys_normalized(test_case, v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_all_keys_normalized(test_case, item)


class TestDatagenPipeline(unittest.TestCase):
    def test_all_30_domains_render_and_obey_rulebook(self) -> None:
        self.assertEqual(len(ALL_DOMAINS), 30)
        self.assertEqual(len(set(ALL_DOMAINS)), 30)

        rng = random.Random(123)
        faker = ViFaker(seed=123)
        augmentor = DocumentAugmentor(seed=123, rotation_prob=0.25)

        seen_true = False
        seen_false = False
        with HtmlRenderer(use_playwright=True) as renderer:
            for dom in ALL_DOMAINS:
                spec = generate_domain_spec(dom, faker=faker)
                clean_img, _ = renderer.render(spec, rng=rng)
                self.assertGreater(clean_img.width, 100)
                self.assertGreater(clean_img.height, 50)

                aug_img, meta = augmentor.augment(clean_img)
                self.assertGreater(aug_img.width, 80)
                self.assertIn(meta["rotation_deg"], (0, 90, 180, 270))

                p2_gt = build_part2_gt(spec)
                _assert_all_keys_normalized(self, p2_gt)
                leaves = flatten_leaves(p2_gt)
                n_tot = len(leaves)
                n_non_null = sum(1 for v in leaves.values() if v is not None)
                expected_p2 = (2.0 * n_non_null / (n_non_null + n_tot)) if (n_non_null + n_tot) else 1.0
                self.assertAlmostEqual(score_part2_sample(p2_gt, p2_gt)["score"], expected_p2, places=6)

                p1_schema, p1_gt, p1_think = build_part1_schema_and_gt(spec, rng=rng, permute_keys=True)
                self.assertEqual(set(p1_schema.keys()), set(p1_gt.keys()))
                self.assertAlmostEqual(score_part1_sample(p1_gt, p1_gt)["score"], 1.0, places=6)
                if "is_total_valid" in p1_gt:
                    self.assertIsInstance(p1_gt["is_total_valid"], bool)
                    self.assertIn(";ok=", p1_think)
                    if p1_gt["is_total_valid"]:
                        seen_true = True
                    else:
                        seen_false = True

        # Across multiple arithmetic domains we should observe both valid & invalid totals
        if not (seen_true and seen_false):
            # Generate extra arithmetic samples to verify both branches exist
            for i in range(20):
                sp = generate_domain_spec("sieu_thi_in_nhiet", seed=1000 + i)
                if sp.table and sp.table.is_total_valid is True:
                    seen_true = True
                if sp.table and sp.table.is_total_valid is False:
                    seen_false = True
            self.assertTrue(seen_true and seen_false)

    def test_counterfactual_and_negative_samples(self) -> None:
        rng = random.Random(77)
        spec = generate_domain_spec("bien_nhan_dat_coc", seed=77)
        cf = make_counterfactual_erased_spec(spec, rng)
        self.assertIsNotNone(cf)
        cf_spec, _, _ = cf  # type: ignore[misc]
        cf_gt = build_part2_gt(cf_spec)
        orig_gt = build_part2_gt(spec)
        self.assertGreater(
            compute_btc_reward(json.dumps(cf_gt), cf_gt, "part2_schema_induction"),
            compute_btc_reward(json.dumps(orig_gt), cf_gt, "part2_schema_induction"),
        )
        self.assertGreater(score_part2_sample(cf_gt, cf_gt)["score"], 0.8)

        neg_img, neg_kind = generate_negative_image(rng)
        self.assertGreater(neg_img.width, 100)
        self.assertIn(neg_kind, ("blank_white", "extreme_blur_doc", "random_noise_pattern", "non_doc_color_blocks"))

    def test_perspective_desk_and_blue_signature(self) -> None:
        from PIL import Image

        aug = DocumentAugmentor(seed=55)
        base = Image.new("RGB", (640, 320), (252, 250, 244))
        stamped = aug._add_stamp(base)
        signed = aug._add_blue_signature(stamped)
        warped = aug._add_perspective_desk(signed)
        self.assertEqual(signed.mode, "RGB")
        self.assertEqual(signed.size, (640, 320))
        self.assertEqual(warped.mode, "RGB")
        self.assertGreater(warped.width, 640)
        self.assertGreater(warped.height, 320)

    def test_end_to_end_generate_dataset_tempdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = generate_dataset(
                num_docs=10,
                out_dir=tmp,
                seed=99,
                counterfactual_ratio=0.5,
                negative_ratio=0.2,
                use_playwright=False,
            )
            self.assertGreater(summary["train_samples"], 10)
            out_p = Path(tmp)
            self.assertTrue((out_p / "train_raw.jsonl").exists())
            self.assertTrue((out_p / "val_indomain_raw.jsonl").exists())
            self.assertTrue((out_p / "val_unseen_raw.jsonl").exists())
            self.assertTrue((out_p / "preference_counterfactual.jsonl").exists())

            # Verify valid JSON lines
            lines = (out_p / "train_raw.jsonl").read_text(encoding="utf-8").strip().splitlines()
            first = json.loads(lines[0])
            self.assertTrue((Path(first["image_path"])).exists())

            # Zero-leakage: all split image_paths must be strictly pairwise disjoint
            def _img_set(fname: str) -> set[str]:
                return {
                    json.loads(ln)["image_path"]
                    for ln in (out_p / fname).read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                }

            tr_imgs = _img_set("train_raw.jsonl")
            vi_imgs = _img_set("val_indomain_raw.jsonl")
            vu_imgs = _img_set("val_unseen_raw.jsonl")
            pr_imgs = _img_set("preference_counterfactual.jsonl")
            self.assertEqual(tr_imgs & vi_imgs, set())
            self.assertEqual(tr_imgs & vu_imgs, set())
            self.assertEqual(tr_imgs & pr_imgs, set())
            self.assertEqual(pr_imgs & vu_imgs, set())

    def test_vifaker_train_val_disjoint_and_no_golden_leakage(self) -> None:
        from src.datagen.vi_faker import (
            _B2B_ITEMS,
            _COMPANY_CORES,
            _RETAIL_ITEMS,
            _RETAIL_STORES,
            _split_pool,
        )

        # Exact Golden Sample entities must never appear in synthetic training pools
        self.assertNotIn("BẤT ĐỘNG SẢN SÀI GÒN", _COMPANY_CORES)
        retail_names = {x[0] for x in _RETAIL_ITEMS}
        self.assertNotIn("Cà phê sữa đá", retail_names)
        self.assertNotIn("Bánh mì thịt", retail_names)

        # Train and Val entity pools are disjoint
        for pool in (_COMPANY_CORES, _RETAIL_STORES, _RETAIL_ITEMS, _B2B_ITEMS):
            self.assertEqual(set(_split_pool(pool, "train")) & set(_split_pool(pool, "val")), set())

    def test_quoc_hieu_theme_matches_part2_gt_without_unrecorded_header(self) -> None:
        spec = generate_domain_spec("hop_dong_thue_nha", faker=ViFaker(seed=11, split="train"))
        html, chosen = render_document_html(spec, rng=random.Random(11), theme="vn_quoc_hieu_admin")
        self.assertEqual(chosen, "vn_quoc_hieu_admin")
        self.assertNotIn("CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM", html)

    def test_surgical_patch_generator_disjoint_ascii_and_balanced_arith(self) -> None:
        from src.datagen.domains import UNSEEN_VAL_DOMAINS
        from src.datagen.generate_surgical_patch import generate_surgical_patch

        with tempfile.TemporaryDirectory() as tmp:
            summary = generate_surgical_patch(
                out_dir=tmp,
                seed=321,
                n_rand_flat=6,
                n_rot_nested=4,
                n_arith_p1=4,
                n_null_neg=4,
                use_playwright=False,
            )
            self.assertEqual(summary["total_samples"], 18)
            rows = [
                json.loads(ln)
                for ln in (Path(tmp) / "surgical_raw.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(rows), 18)
            arith_vals = []
            for r in rows:
                self.assertNotIn(r["domain"], UNSEEN_VAL_DOMAINS)
                if r["task"] == "part2_schema_induction":
                    _assert_all_keys_normalized(self, json.loads(r["ground_truth_json"]))
                if r["sample_id"].startswith("patch_arith_"):
                    gt = json.loads(r["ground_truth_json"])
                    self.assertIn("is_total_valid", gt)
                    self.assertTrue(bool(r["micro_think"]))
                    arith_vals.append(bool(gt["is_total_valid"]))
            self.assertEqual(arith_vals.count(True), 2)
            self.assertEqual(arith_vals.count(False), 2)

    def test_unified_prompt_diversified_messages_and_clean_images(self) -> None:
        from src.config.prompts import (
            UNIFIED_WEB_SYSTEM_PROMPT,
            build_diversified_web_messages,
            build_submission_config,
        )
        from src.datagen.build_sft_data import convert_raw_to_sft

        cfg = build_submission_config(unified_prompt=True, use_micro_think=False)
        self.assertEqual(cfg["prompts"]["part1_schema_guided"]["system_prompt"], UNIFIED_WEB_SYSTEM_PROMPT)
        self.assertEqual(cfg["prompts"]["part2_schema_induction"]["system_prompt"], UNIFIED_WEB_SYSTEM_PROMPT)

        rng = random.Random(7)
        saw_bare_img = False
        saw_key_list = False
        for _ in range(30):
            m2 = build_diversified_web_messages(
                {"task": "part2_schema_induction", "image_path": "img.jpg"}, rng=rng
            )
            self.assertTrue(m2[0]["content"].startswith(UNIFIED_WEB_SYSTEM_PROMPT))
            if len(m2[1]["content"]) == 1 and m2[1]["content"][0]["type"] == "image":
                saw_bare_img = True
            m1 = build_diversified_web_messages(
                {
                    "task": "part1_schema_guided",
                    "image_path": "img.jpg",
                    "schema_json": '{"ma_hd":"string","tong":"string | null"}',
                },
                rng=rng,
            )
            if "Danh sách khóa:" in m1[1]["content"][1]["text"]:
                saw_key_list = True
        self.assertTrue(saw_bare_img)
        self.assertTrue(saw_key_list)

        with tempfile.TemporaryDirectory() as tmp:
            raw_p = Path(tmp) / "raw.jsonl"
            sft_p = Path(tmp) / "sft.jsonl"
            row = {
                "sample_id": "u1",
                "task": "part2_schema_induction",
                "image_path": "dirty.jpg",
                "clean_image_path": "clean.jpg",
                "schema_json": "",
                "ground_truth_json": '{"so_hd":"123"}',
                "domain": "hoa_don_gtgt",
                "difficulty": "L1",
            }
            raw_p.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            convert_raw_to_sft(
                raw_p,
                sft_p,
                use_micro_think=False,
                unified_web_prompt=True,
                diversify_user_prompts=True,
                seed=5,
            )
            out_row = json.loads(sft_p.read_text(encoding="utf-8").strip())
            self.assertEqual(out_row["clean_images"], ["clean.jpg"])
            self.assertTrue(out_row["messages"][0]["content"].startswith(UNIFIED_WEB_SYSTEM_PROMPT))

    def test_real5_augment_hard_and_diverse_layouts(self) -> None:
        from PIL import Image

        from src.datagen.augment import DocumentAugmentor, generate_negative_image

        spec = generate_domain_spec("hoa_don_gtgt", faker=ViFaker(seed=99, split="train"))
        for idx in range(6):
            html, _ = render_document_html(spec, rng=random.Random(idx), diverse_layout=True)
            self.assertIn("doc-card", html)

        aug = DocumentAugmentor(seed=101, rotation_prob=0.5)
        img = Image.new("RGB", (600, 400), (245, 245, 245))
        for fn in (
            aug._add_glare_flash,
            aug._add_shadow_cast,
            aug._add_motion_or_defocus_blur,
            aug._add_severe_lowres,
            aug._add_page_warp_or_moire,
        ):
            out = fn(img)
            self.assertEqual(out.mode, "RGB")
            self.assertGreater(out.width, 100)
            self.assertGreater(out.height, 100)

        hard_img, meta = aug.augment_hard(img, allow_hard_rotation=True, rot_180_bias=True)
        self.assertEqual(hard_img.mode, "RGB")
        self.assertGreaterEqual(len(meta["applied"]), 2)

        rng_neg = random.Random(12)
        seen_kinds = {generate_negative_image(rng_neg, base_doc_img=img)[1] for _ in range(80)}
        self.assertIn("extreme_glare_whiteout", seen_kinds)
        self.assertIn("photo_desk_no_doc", seen_kinds)

    def test_generate_v3_patch_smoke_and_zero_leakage(self) -> None:
        from src.datagen.domains import UNSEEN_VAL_DOMAINS
        from src.datagen.generate_v3_patch import generate_v3_patch

        with tempfile.TemporaryDirectory() as tmp:
            summary = generate_v3_patch(
                out_dir=tmp,
                seed=555,
                n_real5_degraded=4,
                n_hard_rot=4,
                n_arith_p1=4,
                n_null_neg=4,
                n_stress_val=8,
                use_playwright=False,
            )
            self.assertEqual(summary["train_samples"], 16)
            self.assertEqual(summary["train_paired_clean"], 8)
            self.assertEqual(summary["stress_val_samples"], 8)

            tr_rows = [json.loads(l) for l in (Path(tmp) / "v3_train_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            st_rows = [json.loads(l) for l in (Path(tmp) / "val_stress_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(tr_rows), 16)
            self.assertEqual(len(st_rows), 8)
            for r in tr_rows:
                self.assertNotIn(r["domain"], UNSEEN_VAL_DOMAINS)
                self.assertEqual(r["micro_think"], "")
                if r["task"] == "part2_schema_induction":
                    _assert_all_keys_normalized(self, json.loads(r["ground_truth_json"]))
            for r in st_rows:
                if r["domain"] != "negative_unreadable":
                    self.assertIn(r["domain"], UNSEEN_VAL_DOMAINS)


if __name__ == "__main__":
    unittest.main()
