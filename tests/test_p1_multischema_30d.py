"""Unit tests for the Part-1 Multi-Schema 30-Domain generator."""

import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from src.datagen.generate_p1_multischema_30d import generate_p1_multischema_30d


class TestPart1MultiSchema30D(unittest.TestCase):
    def test_filters_tablevqa_dedups_real_and_builds_contrastive_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_p = root / "real.jsonl"
            synth_p = root / "synth.jsonl"
            val_p = root / "val.jsonl"
            out_p = root / "out.jsonl"

            real_rows = [
                # Bad: Wikipedia TableVQA -> must be filtered out
                {
                    "sample_id": "wiki_bad_0",
                    "task": "part1_schema_guided",
                    "image_path": "img_wiki_0.jpg",
                    "schema_json": json.dumps({"table_rows": [{"thong_ke": "string"}]}),
                    "ground_truth_json": json.dumps({"table_rows": [{"thong_ke": "Ban thang"}]}),
                    "source": "public_viet_tablevqa_extra",
                    "difficulty": "L3",
                },
                # Bad: invoice missing nhacungcap -> must be filtered out
                {
                    "sample_id": "inv_null_ncc",
                    "task": "part1_schema_guided",
                    "image_path": "img_inv_null.jpg",
                    "schema_json": json.dumps({"sohoadon": "string", "tong": "string"}),
                    "ground_truth_json": json.dumps({
                        "sohoadon": "VB 999",
                        "tong": "100.000",
                        "ngaynhapkho": "01/01/2026",
                        "nhacungcap": None,
                        "items": [{"sanpham": "A", "thanhtien": "100.000"}],
                    }),
                    "source": "public_viet_invoices",
                    "difficulty": "L3",
                },
                # Clean invoice + duplicate of it -> only 1 kept
                {
                    "sample_id": "inv_clean_1",
                    "task": "part1_schema_guided",
                    "image_path": "img_inv_clean_1.jpg",
                    "schema_json": json.dumps({"sohoadon": "string", "tong": "string"}),
                    "ground_truth_json": json.dumps({
                        "sohoadon": "HD-01",
                        "ngaynhapkho": "10/10/2026",
                        "nhacungcap": "Cty ABC",
                        "diachikho": "10 Le Loi",
                        "tong": "300.000",
                        "items": [{"sanpham": "But", "thucnhap": "1", "dongia": "300.000", "thanhtien": "300.000"}],
                    }),
                    "source": "public_viet_invoices",
                    "difficulty": "L3",
                },
                {
                    "sample_id": "inv_clean_1_dup",
                    "task": "part1_schema_guided",
                    "image_path": "img_inv_clean_1_dup.jpg",
                    "schema_json": json.dumps({"sohoadon": "string", "tong": "string"}),
                    "ground_truth_json": json.dumps({
                        "sohoadon": "HD-01",
                        "ngaynhapkho": "10/10/2026",
                        "nhacungcap": "Cty ABC",
                        "diachikho": "10 Le Loi",
                        "tong": "300.000",
                        "items": [{"sanpham": "But", "thucnhap": "1", "dongia": "300.000", "thanhtien": "300.000"}],
                    }),
                    "source": "public_viet_invoices_train_extra",
                    "difficulty": "L3",
                },
                # Clean MC-OCR -> kept
                {
                    "sample_id": "mcocr_clean_1",
                    "task": "part1_schema_guided",
                    "image_path": "img_mcocr_1.jpg",
                    "schema_json": json.dumps({"ten_cua_hang": "string", "tong_tien": "string"}),
                    "ground_truth_json": json.dumps({
                        "ten_cua_hang": "WinMart",
                        "dia_chi": "Ha Noi",
                        "ngay_gio": "01/02/2026",
                        "tong_tien": "55,000",
                    }),
                    "source": "public_viet_mcocr",
                    "difficulty": "L3",
                },
            ]

            synth_rows = [
                {
                    "sample_id": f"synth_l1_{i}",
                    "task": "part1_schema_guided",
                    "image_path": f"img_l1_{i}.jpg",
                    "schema_json": json.dumps({"employee_name": "string", "department": "string", "reason": "string", "start_date": "string", "end_date": "string", "note": "string"}),
                    "ground_truth_json": json.dumps({
                        "employee_name": f"Nguyen Van {i}",
                        "department": "Ky thuat",
                        "reason": "Nghi phep",
                        "start_date": "01/03/2026",
                        "end_date": "02/03/2026",
                        "note": "Da ban giao",
                    }),
                    "micro_think": "must strip",
                    "domain": "don_xin_nghi_phep",
                    "difficulty": "L1",
                }
                for i in range(4)
            ] + [
                {
                    "sample_id": "synth_l2_nested",
                    "task": "part1_schema_guided",
                    "image_path": "img_l2_0.jpg",
                    "schema_json": json.dumps({
                        "contract_number": "string",
                        "ben_a": {"full_name": "string", "phone": "string"},
                        "ben_b": {"full_name": "string", "phone": "string"},
                        "items": [{"item_name": "string", "quantity": "string", "amount": "string"}],
                    }),
                    "ground_truth_json": json.dumps({
                        "contract_number": "HD-2026",
                        "ben_a": {"full_name": "Tran A", "phone": "0901"},
                        "ben_b": {"full_name": "Le B", "phone": "0902"},
                        "items": [{"item_name": "Ban", "quantity": "2", "amount": "500,000"}],
                    }),
                    "domain": "hop_dong_thue_nha",
                    "difficulty": "L2",
                }
            ]

            real_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in real_rows) + "\n", encoding="utf-8")
            synth_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in synth_rows) + "\n", encoding="utf-8")
            val_p.write_text(json.dumps({"sample_id": "val_0", "image_path": "img_val_0.jpg"}) + "\n", encoding="utf-8")

            res = generate_p1_multischema_30d(
                real_inputs=[real_p],
                synth_inputs=[synth_p],
                out_file=out_p,
                check_no_leak_against=[val_p],
                max_real_inv=10,
                max_real_mcocr=10,
                max_synth_base=10,
                max_contrastive_pairs=5,
                seed=2038,
            )
            self.assertEqual(res["clean_real_rows"], 2)  # 1 clean deduped inv + 1 mcocr
            self.assertEqual(res["synth_view1_rows"], 5)
            self.assertEqual(res["contrastive_pair_rows"], 5)
            self.assertEqual(res["micro_think_rows"], 0)
            self.assertLess(res["top_null_ratio"], 0.28)

            out_rows = [json.loads(l) for l in out_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            imgs_out = {r["image_path"] for r in out_rows}
            self.assertNotIn("img_wiki_0.jpg", imgs_out)
            self.assertNotIn("img_inv_null.jpg", imgs_out)

            by_img = defaultdict(list)
            for r in out_rows:
                self.assertEqual(r["micro_think"], "")
                sc = json.loads(r["schema_json"])
                gt = json.loads(r["ground_truth_json"])
                self.assertEqual(set(sc.keys()), set(gt.keys()))
                by_img[r["image_path"]].append(set(sc.keys()))

            # Contrastive pairs on the same image must have 2 distinct schema key sets
            self.assertEqual(len(by_img["img_l2_0.jpg"]), 2)
            self.assertNotEqual(by_img["img_l2_0.jpg"][0], by_img["img_l2_0.jpg"][1])

            leak_p = root / "leak.jsonl"
            leak_p.write_text(json.dumps({"sample_id": "x", "image_path": "img_l1_0.jpg"}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                generate_p1_multischema_30d(
                    real_inputs=[real_p],
                    synth_inputs=[synth_p],
                    out_file=out_p,
                    check_no_leak_against=[leak_p],
                    seed=2038,
                )
