"""Tests for DFT loss, Critical-Token weights, LoRA+ param groups, and LoRA merging (Linear/TIES/KnOTS)."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from src.merge_lora import merge_lora_adapters, refine_lora_adapter
from src.train.lora_plus import create_lora_plus_param_groups
from src.train.losses import (
    compute_critical_token_weights,
    dft_weighted_ce_loss,
    dft_weighted_ce_loss_from_active,
    paired_kl_distill_loss,
)


class _DummyCharTokenizer:
    """Minimal deterministic character-level tokenizer for testing critical token weighting."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(i) for i in ids if i >= 0)


class _DummyLoRAModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.randn(4, 8))
        self.lora_B = torch.nn.Parameter(torch.randn(8, 4))
        self.frozen = torch.nn.Parameter(torch.randn(8, 8), requires_grad=False)


class TestLossesAndLoRAMerge(unittest.TestCase):
    def test_dft_loss_scales_by_prob_and_backprops(self) -> None:
        logits = torch.tensor([[[2.0, 0.5, -1.0], [0.1, 3.0, 0.2], [1.0, 1.0, 1.0]]], requires_grad=True)
        labels = torch.tensor([[-100, 0, 1]])  # position 0->1 predicts tok 0, position 1->2 predicts tok 1
        tw = torch.ones_like(labels, dtype=torch.float32)

        loss_dft = dft_weighted_ce_loss(logits, labels, token_weights=tw, use_dft=True)
        loss_ce = dft_weighted_ce_loss(logits, labels, token_weights=tw, use_dft=False)

        self.assertTrue(torch.isfinite(loss_dft))
        self.assertGreater(float(loss_dft.item()), 0.0)
        # Check gradients flow cleanly
        loss_dft.backward()
        self.assertIsNotNone(logits.grad)
        self.assertGreater(float(logits.grad.abs().sum().item()), 0.0)
        self.assertNotAlmostEqual(float(loss_dft.item()), float(loss_ce.item()), places=5)

    def test_dft_loss_denominator_preserves_prob_scaling(self) -> None:
        # Uniform logits -> uniform prob p = 1/V on active tokens; DFT loss must equal p * CE_loss (not CE_loss!)
        v = 4
        logits = torch.zeros((1, 3, v), dtype=torch.float32)
        labels = torch.tensor([[-100, 1, 2]])
        tw = torch.ones_like(labels, dtype=torch.float32)

        loss_dft = dft_weighted_ce_loss(logits, labels, token_weights=tw, use_dft=True)
        loss_ce = dft_weighted_ce_loss(logits, labels, token_weights=tw, use_dft=False)
        self.assertAlmostEqual(float(loss_dft.item()), 0.25 * float(loss_ce.item()), places=5)

    def test_dft_loss_active_slice_matches_dense_reference(self) -> None:
        torch.manual_seed(7)
        logits_fast = torch.randn((2, 6, 11), dtype=torch.float32, requires_grad=True)
        logits_ref = logits_fast.detach().clone().requires_grad_(True)
        labels = torch.tensor([[-100, -100, 2, 5, 1, 9], [-100, 0, -100, 3, 7, 4]])
        tw = torch.tensor(
            [[0.0, 0.0, 3.0, 0.5, 2.5, 1.0], [0.0, 1.0, 0.0, 3.0, 0.5, 2.5]],
            dtype=torch.float32,
        )

        # Reference dense calculation over all tokens
        shift_l = logits_ref[..., :-1, :].contiguous()
        shift_y = labels[..., 1:].contiguous()
        active = shift_y != -100
        safe_y = shift_y.masked_fill(~active, 0)
        ce = torch.nn.functional.cross_entropy(shift_l.view(-1, 11), safe_y.view(-1), reduction="none").view_as(shift_y)
        with torch.no_grad():
            lp = torch.nn.functional.log_softmax(shift_l.float(), dim=-1)
            probs = torch.exp(lp.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1))
        bw = tw[..., 1:] * active.float()
        loss_ref = (ce * probs * bw).sum() / bw.sum().clamp_min(1e-6)
        loss_ref.backward()

        loss_fast = dft_weighted_ce_loss(logits_fast, labels, token_weights=tw, use_dft=True)
        loss_fast.backward()

        self.assertLess(abs(float(loss_fast.item() - loss_ref.item())), 1e-5)
        self.assertLess(float((logits_fast.grad - logits_ref.grad).abs().max().item()), 1e-5)

    def test_active_lm_head_matches_full_lm_head(self) -> None:
        torch.manual_seed(11)
        lm_head = torch.nn.Linear(8, 13, bias=False)
        hidden_full = torch.randn((2, 6, 8), dtype=torch.float32, requires_grad=True)
        hidden_act = hidden_full.detach().clone().requires_grad_(True)
        labels = torch.tensor([[-100, -100, 2, 5, 1, 10], [-100, 0, -100, 3, 7, 4]])
        tw = torch.tensor(
            [[0.0, 0.0, 3.0, 0.5, 2.5, 1.0], [0.0, 1.0, 0.0, 3.0, 0.5, 2.5]],
            dtype=torch.float32,
        )

        # Full lm_head baseline
        full_logits = lm_head(hidden_full)
        loss_full = dft_weighted_ce_loss(full_logits, labels, token_weights=tw, use_dft=True)
        loss_full.backward()
        grad_w_full = lm_head.weight.grad.detach().clone()

        lm_head.zero_grad()
        shift_h = hidden_act[..., :-1, :]
        shift_y = labels[..., 1:]
        active_mask = shift_y != -100
        active_logits = lm_head(shift_h[active_mask])
        active_w = tw[..., 1:][active_mask]
        loss_act = dft_weighted_ce_loss_from_active(
            active_logits, shift_y[active_mask], active_weights=active_w, use_dft=True
        )
        loss_act.backward()

        self.assertLess(abs(float(loss_act.item() - loss_full.item())), 1e-5)
        self.assertLess(float((hidden_act.grad - hidden_full.grad).abs().max().item()), 1e-5)
        self.assertLess(float((lm_head.weight.grad - grad_w_full).abs().max().item()), 1e-5)

    def test_critical_token_weights_prioritize_keys_and_digits(self) -> None:
        tok = _DummyCharTokenizer()
        sample_json = '{"so_hd":"12","ghi_chu":null}'
        ids = tok.encode(sample_json)
        input_ids = torch.tensor([ids], dtype=torch.long)
        labels = input_ids.clone()
        # Mask first character '{' as prompt just to test -100 handling
        labels[0, 0] = -100

        weights = compute_critical_token_weights(
            input_ids=input_ids,
            labels=labels,
            tokenizer=tok,
            task_types=["part2_schema_induction"],
        )
        self.assertEqual(float(weights[0, 0].item()), 0.0)
        # Colon ':' should have syntax weight 0.5
        colon_idx = sample_json.index(":")
        self.assertAlmostEqual(float(weights[0, colon_idx].item()), 0.5, places=4)
        # Part 2 key char 's' in "so_hd" should have >= 2.5
        s_idx = sample_json.index("s")
        self.assertGreaterEqual(float(weights[0, s_idx].item()), 2.5)
        # Digit '1' and keyword 'n' in null should have 3.0
        d_idx = sample_json.index("1")
        n_idx = sample_json.index("n")
        self.assertAlmostEqual(float(weights[0, d_idx].item()), 3.0, places=4)
        self.assertAlmostEqual(float(weights[0, n_idx].item()), 3.0, places=4)

    def test_lora_plus_param_groups(self) -> None:
        m = _DummyLoRAModel()
        groups = create_lora_plus_param_groups(m, lr=1e-4, lr_ratio=16.0)
        by_name = {g["name"]: g for g in groups}
        self.assertAlmostEqual(by_name["lora_A"]["lr"], 1e-4)
        self.assertAlmostEqual(by_name["lora_B"]["lr"], 16e-4)

    def test_merge_lora_adapters_linear_ties_knots(self) -> None:
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in range(2):
                d = root / f"exp_{idx}"
                d.mkdir()
                sd = {
                    "base_model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(8, 32),
                    "base_model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(32, 8),
                }
                save_file(sd, str(d / "adapter_model.safetensors"))
                (d / "adapter_config.json").write_text(
                    json.dumps({"r": 8, "lora_alpha": 16, "use_dora": False}), encoding="utf-8"
                )

            for method in ("linear", "ties", "knots"):
                out_d = root / f"merged_{method}"
                res = merge_lora_adapters([root / "exp_0", root / "exp_1"], out_d, method=method)
                self.assertEqual(res["num_tensors"], 2)
                merged_sd = load_file(str(out_d / "adapter_model.safetensors"))
                a = merged_sd["base_model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"]
                b = merged_sd["base_model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight"]
                self.assertEqual(tuple(a.shape), (8, 32))
                self.assertEqual(tuple(b.shape), (32, 8))
                self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())

    def test_knots_thin_qr_matches_dense_svd(self) -> None:
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key_a = "base_model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"
            key_b = "base_model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight"
            bs, as_ = [], []
            for idx in range(2):
                d = root / f"k_{idx}"
                d.mkdir()
                a = torch.randn(4, 24)
                b = torch.randn(28, 4)
                bs.append(b)
                as_.append(a)
                save_file({key_a: a, key_b: b}, str(d / "adapter_model.safetensors"))
                (d / "adapter_config.json").write_text(json.dumps({"r": 4}), encoding="utf-8")

            out_d = root / "merged_knots"
            merge_lora_adapters([root / "k_0", root / "k_1"], out_d, method="knots", weights=[0.4, 0.6], ties_density=0.7)
            msd = load_file(str(out_d / "adapter_model.safetensors"))
            delta_qr = msd[key_b].float() @ msd[key_a].float()

            # Reference dense stacked SVD KnOTS
            from src.merge_lora import _svd_flip_cols, _ties_merge_tensors

            deltas = [b @ a for b, a in zip(bs, as_)]
            u_raw, _, _ = torch.linalg.svd(torch.cat(deltas, dim=1), full_matrices=False)
            _, _, vh_raw = torch.linalg.svd(torch.cat(deltas, dim=0), full_matrices=False)
            u_r = _svd_flip_cols(u_raw[:, :4])
            vh_r = _svd_flip_cols(vh_raw[:4, :].T).T
            cores = [u_r.T @ d @ vh_r.T for d in deltas]
            m_core = _ties_merge_tensors(cores, [0.4, 0.6], density=0.7)
            uc, sc, vhc = torch.linalg.svd(m_core, full_matrices=False)
            delta_dense = u_r @ (uc @ torch.diag(sc[:4]) @ vhc) @ vh_r
            self.assertLess(float((delta_qr - delta_dense).abs().max().item()), 1e-4)

    def test_refine_lora_identity_and_global_scale(self) -> None:
        torch.manual_seed(13)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            ka = "base_model.model.model.language_model.layers.10.mlp.up_proj.lora_A.weight"
            kb = ka.replace("lora_A", "lora_B")
            a = torch.randn(8, 24)
            b = torch.randn(28, 8)
            save_file({ka: a, kb: b}, str(src / "adapter_model.safetensors"))
            (src / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16}), encoding="utf-8")

            out_id = root / "id"
            refine_lora_adapter(src, out_id, global_scale=1.0)
            sd_id = load_file(str(out_id / "adapter_model.safetensors"))
            self.assertLess(float(((sd_id[kb] @ sd_id[ka]) - (b @ a)).abs().max().item()), 1e-5)

            out_sc = root / "sc"
            refine_lora_adapter(src, out_sc, global_scale=0.8125)
            sd_sc = load_file(str(out_sc / "adapter_model.safetensors"))
            self.assertLess(float(((sd_sc[kb] @ sd_sc[ka]) - 0.8125 * (b @ a)).abs().max().item()), 1e-5)
            cfg_sc = json.loads((out_sc / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_sc["lora_alpha"], 16)

    def test_refine_lora_early_layer_ramp(self) -> None:
        torch.manual_seed(19)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            sd = {}
            for lidx in (0, 4, 8):
                ka = f"base_model.model.model.language_model.layers.{lidx}.self_attn.q_proj.lora_A.weight"
                kb = ka.replace("lora_A", "lora_B")
                sd[ka] = torch.randn(4, 16)
                sd[kb] = torch.randn(16, 4)
            save_file(sd, str(src / "adapter_model.safetensors"))
            (src / "adapter_config.json").write_text(json.dumps({"r": 4}), encoding="utf-8")

            out = root / "ramp"
            res = refine_lora_adapter(src, out, global_scale=1.0, early_layer_cutoff=8, early_layer_min_scale=0.55)
            self.assertEqual(res["attenuated_modules"], 2)
            out_sd = load_file(str(out / "adapter_model.safetensors"))
            for lidx, expected in ((0, 0.55), (4, 0.775), (8, 1.0)):
                ka = f"base_model.model.model.language_model.layers.{lidx}.self_attn.q_proj.lora_A.weight"
                kb = ka.replace("lora_A", "lora_B")
                diff = ((out_sd[kb] @ out_sd[ka]) - expected * (sd[kb] @ sd[ka])).abs().max().item()
                self.assertLess(float(diff), 1e-5)

    def test_refine_lora_svd_tail_shrinking(self) -> None:
        torch.manual_seed(23)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            ka = "base_model.model.model.language_model.layers.12.self_attn.v_proj.lora_A.weight"
            kb = ka.replace("lora_A", "lora_B")
            a = torch.randn(8, 24)
            b = torch.randn(28, 8)
            save_file({ka: a, kb: b}, str(src / "adapter_model.safetensors"))
            (src / "adapter_config.json").write_text(json.dumps({"r": 8}), encoding="utf-8")

            out = root / "svd"
            res = refine_lora_adapter(src, out, global_scale=1.0, svd_keep_rank=4, svd_tail_scale=0.2)
            self.assertGreater(res["avg_tail_energy_ratio"], 0.0)
            out_sd = load_file(str(out / "adapter_model.safetensors"))
            self.assertEqual(tuple(out_sd[ka].shape), (8, 24))
            self.assertEqual(tuple(out_sd[kb].shape), (28, 8))

            s_orig = torch.linalg.svdvals(b.float() @ a.float())[:8]
            s_new = torch.linalg.svdvals(out_sd[kb].float() @ out_sd[ka].float())[:8]
            self.assertLess(float((s_new[:4] - s_orig[:4]).abs().max().item()), 1e-4)
            self.assertLess(float((s_new[4:8] - 0.2 * s_orig[4:8]).abs().max().item()), 1e-4)

    def test_short_val_weight_and_paired_kl_distill_loss(self) -> None:
        tok = _DummyCharTokenizer()
        sample_json = '{"title":"ABCDE","ghi_chu":"Day la mot chuoi rat dai vuot 10 ky tu"}'
        ids = tok.encode(sample_json)
        input_ids = torch.tensor([ids], dtype=torch.long)
        labels = input_ids.clone()
        labels[0, 0] = -100

        weights = compute_critical_token_weights(
            input_ids=input_ids,
            labels=labels,
            tokenizer=tok,
            task_types=["part1_schema_guided"],
            short_val_w=4.0,
        )
        # 'A' inside "ABCDE" (5 chars < 10) must be boosted to 4.0, while 'D' in long value stays 1.0
        self.assertAlmostEqual(float(weights[0, sample_json.index("A")].item()), 4.0, places=4)
        self.assertAlmostEqual(float(weights[0, sample_json.index("v")].item()), 1.0, places=4)

        teacher = torch.tensor([[2.0, 0.5, -1.0], [0.2, 3.0, 0.1]], requires_grad=True)
        student_same = teacher.detach().clone().requires_grad_(True)
        kl_zero = paired_kl_distill_loss(student_same, teacher, temperature=1.5)
        self.assertLess(float(kl_zero.item()), 1e-6)

        student_diff = torch.tensor([[0.1, 0.2, 1.5], [1.2, 0.1, 0.2]], requires_grad=True)
        kl_pos = paired_kl_distill_loss(student_diff, teacher, temperature=1.5)
        self.assertGreater(float(kl_pos.item()), 0.05)
        kl_pos.backward()
        self.assertIsNotNone(student_diff.grad)
        self.assertIsNone(teacher.grad)


if __name__ == "__main__":
    unittest.main()
