"""Unit tests for the Part-1 Precision generator, Prompt B+, and 8-format user messages."""

import json
import random
import tempfile
import unittest
from pathlib import Path

from src.config.prompts import UNIFIED_WEB_SYSTEM_PROMPT_P1_SHARP, build_diversified_web_messages
from src.datagen.generate_p1_precision import generate_p1_precision


class TestPart1Precision(unittest.TestCase):
    def test_prompt_p1_sharp_length_and_no_think(self) -> None:
        self.assertLessEqual(len(UNIFIED_WEB_SYSTEM_PROMPT_P1_SHARP), 1180)
        self.assertIn("KHÔNG xuất <think>", UNIFIED_WEB_SYSTEM_PROMPT_P1_SHARP)
        self.assertIn("[PHẦN 2 — Khi tin nhắn chỉ có ảnh, không kèm schema]:", UNIFIED_WEB_SYSTEM_PROMPT_P1_SHARP)

    def test_generate_p1_precision_zero_think_natural_nulls_and_no_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_p = root / "real.jsonl"
            synth_p = root / "synth.jsonl"
            val_p = root / "val.jsonl"
            out_p = root / "out.jsonl"

            real_rows = []
            for i in range(12):
                real_rows.append(
                    {
                        "sample_id": f"real_inv_{i}",
                        "task": "part1_schema_guided",
                        "image_path": f"img_real_{i}.jpg",
                        "schema_json": json.dumps({"sohoadon": "string", "tong": "string"}),
                        "ground_truth_json": json.dumps(
                            {
                                "sohoadon": f"HD-{i:02d}",
                                "nhacungcap": "Cty ABC",
                                "diachikho": "10 Le Loi",
                                "ngaynhapkho": "10/10/2026",
                                "tong": "300.000 đ",
                                "items": [
                                    {"sanpham": "But bi", "thucnhap": "10", "dongia": "10.000", "thanhtien": "100.000"},
                                    {"sanpham": "Giay A4", "thucnhap": "2", "dongia": "100.000", "thanhtien": "200.000"},
                                ],
                            },
                            ensure_ascii=False,
                        ),
                        "domain": "public_vietnamese_invoices",
                        "difficulty": "L3",
                        "source": "public_viet_invoices",
                    }
                )
            synth_rows = [
                {
                    "sample_id": f"synth_{i}",
                    "task": "part1_schema_guided",
                    "image_path": f"img_synth_{i}.jpg",
                    "schema_json": json.dumps({"ho_ten": "string | null", "sdt": "string | null", "total_amount": "string"}),
                    "ground_truth_json": json.dumps({"ho_ten": f"Nguyen Van {i}", "sdt": "0909123456", "total_amount": "100,000"}),
                    "micro_think": "must be cleared",
                    "domain": "don_xin_nghi_phep",
                    "difficulty": "L1",
                }
                for i in range(8)
            ]
            real_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in real_rows) + "\n", encoding="utf-8")
            synth_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in synth_rows) + "\n", encoding="utf-8")
            val_p.write_text(json.dumps({"sample_id": "val_0", "image_path": "img_val_0.jpg"}) + "\n", encoding="utf-8")

            res = generate_p1_precision(
                real_inputs=[real_p],
                synth_inputs=[synth_p],
                out_file=out_p,
                check_no_leak_against=[val_p],
                max_real=12,
                max_synth=8,
                seed=2036,
            )
            self.assertEqual(res["total_rows"], 20)
            self.assertEqual(res["micro_think_rows"], 0)
            self.assertLess(res["top_null_ratio"], 0.30)

            generated = [json.loads(l) for l in out_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            has_vn = any("so_hoa_don" in r["schema_json"] or "ma_hoa_don" in r["schema_json"] or "so_phieu" in r["schema_json"] or "so_chung_tu" in r["schema_json"] for r in generated)
            self.assertTrue(has_vn)
            for r in generated:
                self.assertEqual(r["micro_think"], "")

            leak_p = root / "leak.jsonl"
            leak_p.write_text(json.dumps({"sample_id": "other", "image_path": "img_real_0.jpg"}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                generate_p1_precision(
                    real_inputs=[real_p],
                    synth_inputs=[synth_p],
                    out_file=out_p,
                    check_no_leak_against=[leak_p],
                    max_real=12,
                    max_synth=8,
                    seed=2036,
                )

    def test_diversified_messages_covers_8_btc_formats(self) -> None:
        rng = random.Random(2036)
        seen = {"compact": False, "spaced": False, "pretty": False, "schema": False, "null_skel": False, "danh_sach": False, "json_arr": False, "bare_list": False}
        for _ in range(250):
            msgs = build_diversified_web_messages(
                {
                    "task": "part1_schema_guided",
                    "image_path": "x.jpg",
                    "schema_json": '{"invoice_number":"string | null","total_amount":"string | null"}',
                },
                rng=rng,
                use_micro_think=False,
            )
            txt = msgs[1]["content"][1]["text"]
            if '{"invoice_number":"string | null"' in txt:
                seen["compact"] = True
            elif '{"invoice_number": "string | null"' in txt:
                seen["spaced"] = True
            elif '\n  "invoice_number"' in txt:
                seen["pretty"] = True
            elif '"properties"' in txt:
                seen["schema"] = True
            elif '"invoice_number":null' in txt or '"invoice_number": null' in txt:
                seen["null_skel"] = True
            elif "Danh sách khóa:" in txt:
                seen["danh_sach"] = True
            elif '["invoice_number", "total_amount"]' in txt:
                seen["json_arr"] = True
            elif "invoice_number, total_amount" in txt or "- invoice_number\n- total_amount" in txt:
                seen["bare_list"] = True
        self.assertTrue(all(seen.values()), f"Missing formats: {seen}")
