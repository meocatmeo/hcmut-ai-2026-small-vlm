"""Unit tests for the Part-1 Master generator and conditional Unified Web Prompt V2."""

import json
import random
import tempfile
import unittest
from pathlib import Path

from src.config.prompts import UNIFIED_WEB_SYSTEM_PROMPT_V2, build_diversified_web_messages
from src.datagen.generate_p1_master import generate_p1_master, parse_money_amount


class TestPart1Master(unittest.TestCase):
    def test_parse_money_and_semantic_remapper_with_conditional_think(self) -> None:
        self.assertEqual(parse_money_amount("210.000.000 đ"), 210000000.0)
        self.assertEqual(parse_money_amount("74,000"), 74000.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_p = root / "real.jsonl"
            synth_p = root / "synth.jsonl"
            val_p = root / "val.jsonl"
            out_p = root / "out.jsonl"

            real_rows = [
                {
                    "sample_id": "real_inv_0",
                    "task": "part1_schema_guided",
                    "image_path": "img_real_0.jpg",
                    "schema_json": json.dumps({"sohoadon": "string | null", "tong": "string | null", "items": [{"sanpham": "string", "thanhtien": "string"}]}),
                    "ground_truth_json": json.dumps({
                        "sohoadon": "HD-01",
                        "nhacungcap": "Cty ABC",
                        "diachikho": "10 Le Loi",
                        "ngaynhapkho": "10/10/2026",
                        "tong": "300.000 đ",
                        "items": [
                            {"sanpham": "Bút bi", "thucnhap": "10", "dongia": "10.000", "thanhtien": "100.000"},
                            {"sanpham": "Giấy A4", "thucnhap": "2", "dongia": "100.000", "thanhtien": "200.000"},
                        ],
                    }, ensure_ascii=False),
                    "domain": "public_vietnamese_invoices",
                    "difficulty": "L3",
                    "source": "public_viet_invoices",
                },
                {
                    "sample_id": "real_mcocr_1",
                    "task": "part1_schema_guided",
                    "image_path": "img_real_1.jpg",
                    "schema_json": json.dumps({"ten_cua_hang": "string | null", "tong_tien": "string | null"}),
                    "ground_truth_json": json.dumps({
                        "ten_cua_hang": "Minimart An",
                        "dia_chi": "Ha Noi",
                        "ngay_gio": "01/01/2026",
                        "tong_tien": "50,000",
                    }, ensure_ascii=False),
                    "domain": "public_vietnamese_mcocr",
                    "difficulty": "L3",
                    "source": "public_viet_mcocr",
                },
            ]
            synth_rows = [
                {
                    "sample_id": "synth_arith_0",
                    "task": "part1_schema_guided",
                    "image_path": "img_synth_0.jpg",
                    "schema_json": json.dumps({"total_amount": "string | null", "is_total_valid": "boolean"}),
                    "ground_truth_json": json.dumps({"total_amount": "100,000", "is_total_valid": False}),
                    "micro_think": "60000+30000=90000 != 100000 -> false",
                    "domain": "sieu_thi_in_nhiet",
                    "difficulty": "L3",
                },
                {
                    "sample_id": "synth_plain_1",
                    "task": "part1_schema_guided",
                    "image_path": "img_synth_1.jpg",
                    "schema_json": json.dumps({"ho_ten": "string | null", "sdt": "string | null"}),
                    "ground_truth_json": json.dumps({"ho_ten": "Le Van B", "sdt": "0909123456"}),
                    "micro_think": "should be stripped",
                    "domain": "don_xin_nghi_phep",
                    "difficulty": "L1",
                },
            ]
            real_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in real_rows) + "\n", encoding="utf-8")
            synth_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in synth_rows) + "\n", encoding="utf-8")
            val_p.write_text(json.dumps({"sample_id": "other_val", "image_path": "img_val.jpg"}) + "\n", encoding="utf-8")

            res = generate_p1_master(
                real_inputs=[real_p],
                synth_inputs=[synth_p],
                out_file=out_p,
                check_no_leak_against=[val_p],
                max_real=10,
                max_synth=10,
                seed=123,
            )
            self.assertEqual(res["total_rows"], 4)
            generated = [json.loads(l) for l in out_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            for rec in generated:
                sc = json.loads(rec["schema_json"])
                gt = json.loads(rec["ground_truth_json"])
                self.assertEqual(set(sc.keys()), set(gt.keys()))
                # Every row must have >=2 null distractors
                null_cnt = sum(1 for v in gt.values() if v is None)
                self.assertGreaterEqual(null_cnt, 2)
                if "is_total_valid" in sc:
                    self.assertTrue(bool(rec.get("micro_think")))
                else:
                    self.assertEqual(rec.get("micro_think"), "")

            # Zero-leakage check rejects overlapping image_path
            leak_p = root / "leak.jsonl"
            leak_p.write_text(json.dumps({"sample_id": "new_id", "image_path": "img_real_0.jpg"}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                generate_p1_master(
                    real_inputs=[real_p],
                    synth_inputs=[synth_p],
                    out_file=out_p,
                    check_no_leak_against=[leak_p],
                    max_real=10,
                    max_synth=10,
                    seed=123,
                )

    def test_diversified_messages_v2_covers_5_schema_formats(self) -> None:
        rng = random.Random(99)
        seen_key_list = False
        seen_json_schema = False
        seen_pretty = False
        seen_spaced = False
        for _ in range(80):
            msgs = build_diversified_web_messages(
                {
                    "task": "part1_schema_guided",
                    "image_path": "x.jpg",
                    "schema_json": '{"invoice_number":"string | null","total_amount":"string | null"}',
                },
                rng=rng,
                use_micro_think=True,
            )
            self.assertTrue(msgs[0]["content"].startswith(UNIFIED_WEB_SYSTEM_PROMPT_V2))
            txt = msgs[1]["content"][1]["text"]
            if "Danh sách khóa:" in txt:
                seen_key_list = True
            elif '"properties"' in txt:
                seen_json_schema = True
            elif "\n  \"invoice_number\"" in txt:
                seen_pretty = True
            elif '": "' in txt:
                seen_spaced = True
        self.assertTrue(seen_key_list and seen_json_schema and seen_pretty and seen_spaced)
