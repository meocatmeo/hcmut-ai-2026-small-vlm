"""Tests for label-noise guards and full-weight merging (frozen visual, WiSE-FT, DARE-TIES)."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from src.datagen.label_noise import has_null_on_printed_field, rollouts_contradict_label
from src.merge_full import build_merged, dare_ties, wise_alpha

Q0 = "model.language_model.layers.0.self_attn.q_proj.weight"
D20 = "model.language_model.layers.20.mlp.down_proj.weight"
VIS = "model.visual.blocks.0.attn.qkv.weight"


class TestLabelNoise(unittest.TestCase):
    def test_null_on_printed_field(self) -> None:
        def row(dom: str, gt: dict) -> dict:
            return {"domain": dom, "ground_truth_json": json.dumps(gt)}

        self.assertTrue(has_null_on_printed_field(row("public_vietnamese_mcocr", {"tong_tien": None})))
        self.assertFalse(has_null_on_printed_field(row("public_vietnamese_mcocr", {"tong_tien": "1", "so_fax": None})))
        self.assertFalse(has_null_on_printed_field(row("public_vietnamese_invoices", {"nhacungcap": None})))
        self.assertFalse(has_null_on_printed_field(row("hoa_don_gtgt", {"tong_tien": None})))

    def test_rollout_consensus(self) -> None:
        gt = {"a": "22-07-2020", "b": None}
        self.assertTrue(rollouts_contradict_label(['{"a":"27-11-2021","b":null}'] * 3, gt))
        self.assertTrue(rollouts_contradict_label(['{"a":"22-07-2020","b":"x"}'] * 3, gt))
        # Disagreeing rollouts are a genuine uncertainty signal, and false nulls must stay minable.
        self.assertFalse(rollouts_contradict_label(['{"a":"11","b":null}', '{"a":"99","b":null}'], gt))
        self.assertFalse(rollouts_contradict_label(['{"a":null,"b":null}'] * 3, gt))
        self.assertFalse(rollouts_contradict_label(['{"a":"22-07-2020","b":null}'] * 3, gt))


class TestMergeFull(unittest.TestCase):
    def _fixture(self, root: Path, extra: str | None = None) -> tuple[Path, list[Path], dict]:
        torch.manual_seed(0)
        base = root / "base"
        base.mkdir()
        sd = {k: torch.randn(8, 8).to(torch.bfloat16) for k in (Q0, D20, VIS)}
        save_file(sd, str(base / "model.safetensors"), metadata={"format": "pt"})
        (base / "config.json").write_text('{"x": 1}', encoding="utf-8")
        ads = []
        for i in range(2):
            d = root / f"ad{i}"
            d.mkdir()
            names = [Q0, D20] + ([extra] if extra else [])
            lora = {}
            for n in names:
                stem = "base_model.model." + n.removesuffix(".weight")
                lora[f"{stem}.lora_A.weight"] = torch.randn(2, 8)
                lora[f"{stem}.lora_B.weight"] = torch.randn(8, 2)
            save_file(lora, str(d / "adapter_model.safetensors"))
            (d / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}), encoding="utf-8")
            ads.append(d)
        return base, ads, sd

    def test_wise_scales_per_zone_and_freezes_visual(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base, ads, sd = self._fixture(Path(tmp))
            info = build_merged(base, ads[:1], Path(tmp) / "out", attn=(0.5, 0.9), mlp=(0.95, 1.0))
            out = load_file(str(Path(tmp) / "out" / "model.safetensors"))
            lora = load_file(str(ads[0] / "adapter_model.safetensors"))
            for name, alpha in ((Q0, 0.5), (D20, 1.0)):
                stem = "base_model.model." + name.removesuffix(".weight")
                delta = 2.0 * lora[f"{stem}.lora_B.weight"] @ lora[f"{stem}.lora_A.weight"]
                want = (sd[name].float() + alpha * delta).to(torch.bfloat16)
                self.assertTrue(torch.equal(out[name], want))
            self.assertTrue(torch.equal(out[VIS], sd[VIS]))
            self.assertEqual((info["changed"], info["visual_identical"]), (2, 1))
            self.assertTrue((Path(tmp) / "out" / "config.json").exists())

    def test_rejects_vision_lora(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base, ads, _ = self._fixture(Path(tmp), extra=VIS)
            with self.assertRaises(ValueError):
                build_merged(base, ads, Path(tmp) / "out")

    def test_dare_ties(self) -> None:
        g = torch.Generator().manual_seed(0)
        a, b = torch.tensor([1.0, 2.0, -3.0]), torch.tensor([3.0, -1.0, -1.0])
        got = dare_ties([a, b], [0.5, 0.5], 1.0, g)
        self.assertTrue(torch.allclose(got, torch.tensor([2.0, 2.0, -2.0])))
        ones = torch.ones(200_000)
        self.assertAlmostEqual(float(dare_ties([ones, ones], [0.5, 0.5], 0.8, g).mean()), 1.0, delta=0.01)

    def test_alpha_zones(self) -> None:
        self.assertEqual(wise_alpha(Q0, (0.9, 0.95), (0.96, 1.0), 18), 0.9)
        self.assertEqual(wise_alpha(D20, (0.9, 0.95), (0.96, 1.0), 18), 1.0)


if __name__ == "__main__":
    unittest.main()
