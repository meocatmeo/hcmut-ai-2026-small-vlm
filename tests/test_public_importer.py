"""Tests for all 6 public dataset converters and multi-source SFT mixing."""

import json
import random
import tempfile
import unittest
from pathlib import Path

from src.datagen.build_sft_data import convert_raw_to_sft
from src.datagen.import_public import (
    DEFAULT_PUBLIC_SOURCES,
    convert_cord_row,
    convert_docile_row,
    convert_en_invoices_a4_row,
    convert_funsd_json_row,
    convert_sroie_row,
    convert_viet_invoices_row,
    convert_viet_mcocr_row,
    convert_viet_receipts_row,
    convert_viet_tables_row,
    convert_viet_tablevqa_row,
)
from src.eval.scorer import score_part1_sample


class TestPublicImporter(unittest.TestCase):
    def test_all_6_converters_produce_valid_part1_schemas(self) -> None:
        rng = random.Random(42)

        # 1. N9h1ax/Vietnamese_invoices (empty strings -> null + table)
        r_vn_inv = {
            "ground_truth": json.dumps(
                {
                    "gt_parse": {
                        "sohoadon": "VB 1203",
                        "nhacungcap": "",
                        "tong": "346.000.000",
                        "items": [{"sanpham": "Máy in", "thucnhap": "10", "thanhtien": "210.000.000"}],
                    }
                },
                ensure_ascii=False,
            )
        }
        res = convert_viet_invoices_row(r_vn_inv, rng)
        self.assertIsNotNone(res)
        schema, gt = res  # type: ignore[misc]
        self.assertIsNone(gt["nhacungcap"])
        self.assertAlmostEqual(score_part1_sample(gt, gt)["score"], 1.0, places=6)

        # 2. Tuan1704/deblurred_viet_receipt_dataset
        r_vn_rec = {
            "extractions": {
                "Tên cửa hàng": "Vincommerce",
                "Ngày bán": "14/08/2020",
                "Tổng tiền": "43.800",
                "9x_bad": "noise",
            }
        }
        res2 = convert_viet_receipts_row(r_vn_rec, rng)
        self.assertIsNotNone(res2)
        schema2, gt2 = res2  # type: ignore[misc]
        self.assertNotIn("9x_bad", gt2)
        self.assertAlmostEqual(score_part1_sample(gt2, gt2)["score"], 1.0, places=6)

        # 3. mychen76/invoices-and-receipts_ocr_v1 (Python single-quoted dict string!)
        r_en_a4 = {
            "parsed_data": {
                "json": "{'header': {'invoice_no': '40378170', 'seller_tax_id': '958-74-3511'}, 'items': [{'item_desc': 'Wine', 'qty': '2'}], 'summary': {'total': '$100.00'}}"
            }
        }
        res3 = convert_en_invoices_a4_row(r_en_a4, rng)
        self.assertIsNotNone(res3)
        schema3, gt3 = res3  # type: ignore[misc]
        self.assertEqual(gt3["invoice_no"], "40378170")
        self.assertAlmostEqual(score_part1_sample(gt3, gt3)["score"], 1.0, places=6)

        # 4. mychen76/receipt_cord_ocr_v2 (double-encoded JSON string!)
        inner_cord = json.dumps({"line_items": [{"item_name": "Nasi Campur", "item_value": "75,000"}], "total": "75,000"})
        r_cord = {"parsed_data": {"json": json.dumps(inner_cord)}}
        res4 = convert_cord_row(r_cord, rng)
        self.assertIsNotNone(res4)
        _, gt4 = res4  # type: ignore[misc]
        self.assertEqual(gt4["total"], "75,000")
        self.assertAlmostEqual(score_part1_sample(gt4, gt4)["score"], 1.0, places=6)

        # 5. podbilabs/sroie-donut
        r_sroie = {"ground_truth": '{"gt_parse": {"company": "BOOK TA .K", "date": "25/12/2018", "total": "9.00"}}'}
        res5 = convert_sroie_row(r_sroie, rng)
        self.assertIsNotNone(res5)
        _, gt5 = res5  # type: ignore[misc]
        self.assertEqual(gt5["company"], "BOOK TA .K")
        self.assertAlmostEqual(score_part1_sample(gt5, gt5)["score"], 1.0, places=6)

        # 6. beyoru/table_extractor_vietnamese (HTML table)
        r_tbl = {
            "text": "<table><thead><tr><th>Đặc điểm</th><th>DoS</th><th>DDoS</th></tr></thead>"
            "<tbody><tr><td>Tên</td><td>Tấn công DoS</td><td>Tấn công phân tán</td></tr></tbody></table>"
        }
        res6 = convert_viet_tables_row(r_tbl, rng)
        self.assertIsNotNone(res6)
        schema6, gt6 = res6  # type: ignore[misc]
        self.assertEqual(gt6["table_rows"][0]["dac_diem"], "Tên")
        self.assertAlmostEqual(score_part1_sample(gt6, gt6)["score"], 1.0, places=6)

    def test_new_verified_sources_and_defaults(self) -> None:
        rng = random.Random(7)
        self.assertEqual(len(DEFAULT_PUBLIC_SOURCES), 5)
        for name in ("viet_invoices", "viet_mcocr", "viet_tablevqa", "funsd_json", "docile100"):
            self.assertIn(name, DEFAULT_PUBLIC_SOURCES)
        for excluded in ("sroie", "cord", "en_invoices_a4"):
            self.assertNotIn(excluded, DEFAULT_PUBLIC_SOURCES)

        # 7. viet_mcocr: strips label-only TOTAL_COST, cleans TIMESTAMP, preserves missing null
        r_mc_ok = {
            "text": "MINIMART ANAN|||Chợ Sủi Phú Thị Gia Lâm|||Ngày : 11/08/2020 08:06|||Tổng tiền:|||74,000",
            "_mcocr_csv_row": {
                "anno_texts": "MINIMART ANAN|||Chợ Sủi Phú Thị Gia Lâm|||Ngày : 11/08/2020 08:06|||Tổng tiền:|||74,000",
                "anno_labels": "SELLER|||ADDRESS|||TIMESTAMP|||TOTAL_COST|||TOTAL_COST",
                "anno_image_quality": "0.72",
            },
        }
        mc_res = convert_viet_mcocr_row(r_mc_ok, rng)
        self.assertIsNotNone(mc_res)
        _, mc_gt = mc_res  # type: ignore[misc]
        self.assertEqual(mc_gt["ten_cua_hang"], "MINIMART ANAN")
        self.assertEqual(mc_gt["ngay_gio"], "11/08/2020 08:06")
        self.assertEqual(mc_gt["tong_tien"], "74,000")
        self.assertAlmostEqual(score_part1_sample(mc_gt, mc_gt)["score"], 1.0, places=6)

        # Low quality or mismatched row rejected
        r_mc_low = {
            "text": "MINIMART ANAN|||74,000",
            "_mcocr_csv_row": {
                "anno_texts": "MINIMART ANAN|||74,000",
                "anno_labels": "SELLER|||TOTAL_COST",
                "anno_image_quality": "0.30",
            },
        }
        self.assertIsNone(convert_viet_mcocr_row(r_mc_low, rng))
        r_mc_mismatch = {
            "text": "CO.OP MART|||100,000",
            "_mcocr_csv_row": {
                "anno_texts": "MINIMART ANAN|||74,000",
                "anno_labels": "SELLER|||TOTAL_COST",
                "anno_image_quality": "0.80",
            },
        }
        self.assertIsNone(convert_viet_mcocr_row(r_mc_mismatch, rng))

        # 8. viet_tablevqa: JSON-escaped HTML unwrapping + colspan rejection + >15 rows rejection
        escaped_html = json.dumps(
            '<table><tr><th>Mã số</th><th>Đội</th></tr><tr><td>10</td><td>HAGL</td></tr><tr><td>11</td><td>PVF</td></tr></table>'
        )
        vt_res = convert_viet_tablevqa_row({"text_html": escaped_html}, rng)
        self.assertIsNotNone(vt_res)
        _, vt_gt = vt_res  # type: ignore[misc]
        self.assertEqual(vt_gt["table_rows"][0]["ma_so"], "10")
        self.assertAlmostEqual(score_part1_sample(vt_gt, vt_gt)["score"], 1.0, places=6)

        self.assertIsNone(
            convert_viet_tablevqa_row(
                {"text_html": '<table><tr><th colspan="2">A</th></tr><tr><td>1</td><td>2</td></tr></table>'},
                rng,
            )
        )
        big_rows = "".join(f"<tr><td>{i}</td><td>Team {i}</td></tr>" for i in range(17))
        self.assertIsNone(
            convert_viet_tablevqa_row(
                {"text_html": f"<table><tr><th>ID</th><th>Team</th></tr>{big_rows}</table>"},
                rng,
            )
        )

        # 9. funsd_json: Q -> A linking
        r_funsd = {
            "text_output": json.dumps(
                {
                    "form": [
                        {"id": 1, "label": "question", "text": "Date:", "linking": [[1, 2]]},
                        {"id": 2, "label": "answer", "text": "9/3/92", "linking": [[1, 2]]},
                        {"id": 3, "label": "question", "text": "Division", "linking": [[3, 4], [3, 5]]},
                        {"id": 4, "label": "answer", "text": "R&D", "linking": [[3, 4]]},
                        {"id": 5, "label": "answer", "text": "Lab", "linking": [[3, 5]]},
                    ]
                }
            )
        }
        funsd_res = convert_funsd_json_row(r_funsd, rng)
        self.assertIsNotNone(funsd_res)
        _, funsd_gt = funsd_res  # type: ignore[misc]
        self.assertEqual(funsd_gt["date"], "9/3/92")
        self.assertEqual(funsd_gt["division"], "R&D Lab")
        self.assertAlmostEqual(score_part1_sample(funsd_gt, funsd_gt)["score"], 1.0, places=6)

        # 10. docile100: nested JSON + explicit null preservation
        r_docile = {
            "text": '```json\n{"Vendor Information": {"vendorName": "Dimes", "invoiceNumber": "1027"}, '
            '"Itemized Purchases": [{"itemName": "Widget", "itemCode": null, "totalItemPrice": "$5.00"}]}\n```'
        }
        doc_res = convert_docile_row(r_docile, rng)
        self.assertIsNotNone(doc_res)
        _, doc_gt = doc_res  # type: ignore[misc]
        self.assertEqual(doc_gt["vendor_information"]["vendorname"], "Dimes")
        self.assertIsNone(doc_gt["itemized_purchases"][0]["itemcode"])
        self.assertAlmostEqual(score_part1_sample(doc_gt, doc_gt)["score"], 1.0, places=6)

    def test_build_sft_data_mixes_multiple_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f1 = root / "synth.jsonl"
            f2 = root / "pub.jsonl"
            f1.write_text(
                json.dumps(
                    {
                        "sample_id": "s1_p2",
                        "task": "part2_schema_induction",
                        "image_path": "a.jpg",
                        "schema_json": "",
                        "ground_truth_json": '{"so_hd":"01"}',
                        "source": "synthetic",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            f2.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "sample_id": f"p{i}",
                            "task": "part1_schema_guided",
                            "image_path": f"p{i}.jpg",
                            "schema_json": '{"total":"string | null"}',
                            "ground_truth_json": '{"total":"100"}',
                            "source": "public_sroie",
                        }
                    )
                    for i in range(4)
                )
                + "\n",
                encoding="utf-8",
            )
            out = root / "mixed_sft.jsonl"
            summary = convert_raw_to_sft([f1, f2], out, max_public_samples=2)
            self.assertEqual(summary["synthetic_rows"], 1)
            self.assertEqual(summary["public_rows"], 2)
            self.assertEqual(summary["output_rows"], 3)
            self.assertEqual(summary["part1_rows"], 2)
            self.assertEqual(summary["part2_rows"], 1)
            self.assertIn("part1_ratio", summary)

            # Leakage check: reusing an overlapping sample_id or image_path must raise ValueError
            leak_val = root / "val_leak.jsonl"
            leak_val.write_text(
                json.dumps({"sample_id": "s1_p2", "image_path": "a.jpg", "task": "part2_schema_induction"}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                convert_raw_to_sft([f1, f2], out, check_no_leak_against=[leak_val])


if __name__ == "__main__":
    unittest.main()
