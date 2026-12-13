"""Unit tests for clean adapter packager and safe NLL-anchored DPO loss."""

import json
import random
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from scripts.stage_and_push import stage_clean_adapter
from src.datagen.mine_onpolicy_dpo import _score_rollout_text, _select_stratified_rows, assert_no_leakage
from src.eval_local import bucket_indices_by_task
from src.train.train_dpo_nll import dpo_nll_loss


class TestStagingAndDpoLoss(unittest.TestCase):
    def test_stage_clean_adapter_strips_bleeding_edge_peft_keys_and_validates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "raw_adapter"
            ref = root / "tok_ref"
            stage = root / "staged"
            src.mkdir()
            ref.mkdir()

            save_file(
                {"base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(4, 8)},
                str(src / "adapter_model.safetensors"),
            )
            (src / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "base_model_name_or_path": "Qwen/Qwen3-VL-2B-Instruct",
                        "r": 32,
                        "lora_alpha": 64,
                        "target_modules": ["q_proj"],
                        "peft_version": "0.22.0",
                        "alora_invocation_tokens": None,
                        "eva_config": None,
                        "use_dora": False,
                    }
                ),
                encoding="utf-8",
            )
            for fname in ("tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt", "chat_template.json"):
                (ref / fname).write_text("{}", encoding="utf-8")

            res = stage_clean_adapter(
                adapter_dir=src,
                stage_dir=stage,
                hf_repo="your-hf-user/qwen3-vl-2b-ocr",
                tokenizer_ref_dir=ref,
                push=False,
            )
            self.assertFalse(res["pushed"])
            cleaned_cfg = json.loads((stage / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertNotIn("alora_invocation_tokens", cleaned_cfg)
            self.assertNotIn("eva_config", cleaned_cfg)
            self.assertEqual(cleaned_cfg["r"], 32)
            self.assertTrue((stage / "submission_config.json").exists())

    def test_dpo_nll_loss_anchors_chosen_and_backprops(self) -> None:
        pi_c = torch.tensor(-0.4, requires_grad=True)
        pi_r = torch.tensor(-1.2, requires_grad=True)
        corrupt_c = torch.tensor(-0.9, requires_grad=True)

        loss = dpo_nll_loss(
            policy_chosen_lp=pi_c,
            policy_rejected_lp=pi_r,
            ref_chosen_lp=-0.5,
            ref_rejected_lp=-1.0,
            corrupt_chosen_lp=corrupt_c,
            beta=1.0,
            nll_weight=1.0,
            mdpo_weight=0.25,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.item()), 0.5)
        loss.backward()
        # Policy should push chosen logp UP (negative grad on pi_c) and rejected logp DOWN (positive grad on pi_r)
        self.assertLess(float(pi_c.grad.item()), 0.0)
        self.assertGreater(float(pi_r.grad.item()), 0.0)

    def test_bucket_indices_by_task_groups_homogeneously_and_covers_all_indices(self) -> None:
        samples = [
            {"id": 0, "task": "part1_schema_guided"},
            {"id": 1, "task": "part2_schema_induction"},
            {"id": 2, "task": "part1_schema_guided"},
            {"id": 3, "task": "part2_schema_induction"},
            {"id": 4, "task": "part1_schema_guided"},
        ]
        batches = bucket_indices_by_task(samples, batch_size=2)
        self.assertEqual(batches, [[0, 2], [4], [1, 3]])

        sized = [{"task": "t", "ground_truth_json": "x" * n} for n in (1, 9, 2, 8)]
        self.assertEqual(bucket_indices_by_task(sized, batch_size=2), [[1, 3], [2, 0]])

        restored = [None] * len(samples)
        for idxs in batches:
            for orig_idx in idxs:
                restored[orig_idx] = samples[orig_idx]["id"]
        self.assertEqual(restored, [0, 1, 2, 3, 4])

    def test_select_stratified_rows_ratio_and_fallback(self) -> None:
        rows = [{"sample_id": f"p1_{i}", "task": "part1_schema_guided"} for i in range(12)] + [
            {"sample_id": f"p2_{i}", "task": "part2_schema_induction"} for i in range(12)
        ]
        sel_a = _select_stratified_rows(rows, max_samples=10, p1_ratio=0.70, rng=random.Random(7))
        sel_b = _select_stratified_rows(rows, max_samples=10, p1_ratio=0.70, rng=random.Random(7))
        self.assertEqual([r["sample_id"] for r in sel_a], [r["sample_id"] for r in sel_b])
        self.assertEqual(len(sel_a), 10)
        self.assertEqual(sum(1 for r in sel_a if r["task"] == "part1_schema_guided"), 7)
        self.assertEqual(sum(1 for r in sel_a if r["task"] == "part2_schema_induction"), 3)

        # Fallback top-up when Part 1 pool is smaller than requested quota
        small_p1 = [{"sample_id": f"p1_{i}", "task": "part1_schema_guided"} for i in range(3)] + [
            {"sample_id": f"p2_{i}", "task": "part2_schema_induction"} for i in range(10)
        ]
        sel_topup = _select_stratified_rows(small_p1, max_samples=10, p1_ratio=0.70, rng=random.Random(11))
        self.assertEqual(len(sel_topup), 10)
        self.assertEqual(sum(1 for r in sel_topup if r["task"] == "part1_schema_guided"), 3)
        self.assertEqual(sum(1 for r in sel_topup if r["task"] == "part2_schema_induction"), 7)

    def test_score_rollout_text_invalid_and_exact(self) -> None:
        row = {"task": "part1_schema_guided"}
        gt = {"ho_ten": "Nguyen Van A", "so_tien": "100.000"}
        sc_bad, rew_bad, txt_bad = _score_rollout_text("not valid json {", row, gt)
        self.assertEqual(sc_bad, 0.0)
        self.assertLessEqual(rew_bad, 0.0)
        self.assertEqual(txt_bad, "not valid json {")

        exact_txt = json.dumps(gt, ensure_ascii=False, separators=(",", ":"))
        sc_ok, rew_ok, txt_ok = _score_rollout_text(exact_txt, row, gt)
        self.assertEqual(sc_ok, 1.0)
        self.assertGreater(rew_ok, 0.9)
        self.assertEqual(txt_ok, exact_txt)

    def test_mine_leakage_guard_blocks_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            val_fp = Path(tmp) / "val_unseen.jsonl"
            val_fp.write_text(
                json.dumps({"sample_id": "val_001", "image_path": "data/val/doc_1.png"}) + "\n",
                encoding="utf-8",
            )
            train_rows = [{"sample_id": "val_001", "image_path": "data/train/doc_99.png"}]
            with self.assertRaises(ValueError):
                assert_no_leakage(train_rows, [val_fp])
            clean_rows = [{"sample_id": "train_001", "image_path": "data/train/doc_99.png"}]
            assert_no_leakage(clean_rows, [val_fp])


if __name__ == "__main__":
    unittest.main()
