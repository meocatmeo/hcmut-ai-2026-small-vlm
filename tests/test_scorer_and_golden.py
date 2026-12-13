"""Tests for official BTC scorer, parse_model_output, Hungarian matching, and 6 Golden Samples."""

import json
import unittest

from src.eval.error_analyzer import analyze_errors, format_error_report
from src.eval.scorer import (
    compute_btc_reward,
    evaluate_predictions,
    normalize_key,
    parse_model_output,
    score_part1_sample,
    score_part2_sample,
    values_match,
)

GOLDEN_SAMPLES = [
    {
        "sample_id": "golden_01_p1",
        "task": "part1_schema_guided",
        "ground_truth_json": '{"deposit_amount": "2,000,000 đ", "customer_name": "Nguyễn Văn An", "receipt_number": "GS-01-1001", "bank_swift_code": null, "branch_code": null}',
    },
    {
        "sample_id": "golden_01_p2",
        "task": "part2_schema_induction",
        "ground_truth_json": '{"document_title": "BIÊN NHẬN ĐẶT CỌC", "so_phieu": "GS-01-1001", "ngay_lap": "15/11/2026", "khach_hang": "Nguyễn Văn An", "ghi_chu": null, "so_tien_coc": "2,000,000 đ"}',
    },
    {
        "sample_id": "golden_02_p1",
        "task": "part1_schema_guided",
        "ground_truth_json": '{"contract_number": "GS-02-2026", "tax_id": "0312345678", "ben_a": {"full_name": "Trần Thị Bình", "phone": "0901234567"}, "ben_b": {"full_name": "Lê Hoàng Nam", "phone": "0918765432"}, "bank_swift_code": null, "approver_name": null}',
    },
    {
        "sample_id": "golden_02_p2",
        "task": "part2_schema_induction",
        "ground_truth_json": '{"header_info": "CÔNG TY TNHH BẤT ĐỘNG SẢN SÀI GÒN 120 Nguyễn Huệ, Q.1, TP.HCM", "document_title": "HỢP ĐỒNG THUÊ MẶT BẰNG", "mst": "0312345678", "so_hop_dong": "GS-02-2026", "ben_a": {"ho_va_ten": "Trần Thị Bình", "sdt": "0901234567"}, "ben_b": {"ho_va_ten": "Lê Hoàng Nam", "sdt": "0918765432"}}',
    },
    {
        "sample_id": "golden_03_p1",
        "task": "part1_schema_guided",
        "ground_truth_json": '{"total_amount": "95,000 đ", "customer_phone": "0987654321", "invoice_number": "GS-03-8899", "items": [{"item_name": "Cà phê sữa đá", "quantity": "2", "amount": "70,000 đ"}, {"item_name": "Bánh mì thịt", "quantity": "1", "amount": "25,000 đ"}], "branch_code": null, "bank_swift_code": null}',
    },
    {
        "sample_id": "golden_03_p2",
        "task": "part2_schema_induction",
        "ground_truth_json": '{"document_title": "HÓA ĐƠN BÁN LẺ", "so_hd": "GS-03-8899", "sdt_lien_he": "0987654321", "chi_tiet_hang_hoa": [{"ten_hang": "Cà phê sữa đá", "sl": "2", "thanh_tien": "70,000 đ"}, {"ten_hang": "Bánh mì thịt", "sl": "1", "thanh_tien": "25,000 đ"}], "tong_cong": "95,000 đ", "footer_note": "Quý khách vui lòng giữ hóa đơn để đối soát."}',
    },
]


class TestScorerAndGolden(unittest.TestCase):
    def test_normalize_key_btc_assertions(self) -> None:
        self.assertEqual(normalize_key("SĐT liên hệ:"), "sdt_lien_he")
        self.assertEqual(normalize_key("Đơn vị phát hành (VN)"), "don_vi_phat_hanh_vn")
        self.assertEqual(normalize_key("Số HĐ"), "so_hd")
        self.assertEqual(normalize_key("Đơn giá (VNĐ)"), "don_gia_vnd")
        self.assertEqual(normalize_key("  -- Họ và tên --  "), "ho_va_ten")

    def test_parse_model_output_variants(self) -> None:
        obj, ok = parse_model_output('{"a": 1}')
        self.assertTrue(ok)
        self.assertEqual(obj, {"a": 1})

        obj, ok = parse_model_output('<think>30000+12000=42000;doc=42000;ok=1</think>{"is_total_valid":true}')
        self.assertTrue(ok)
        self.assertEqual(obj, {"is_total_valid": True})

        obj, ok = parse_model_output('```json\n{"mst": "0312345678"}\n```')
        self.assertTrue(ok)
        self.assertEqual(obj["mst"], "0312345678")

        obj, ok = parse_model_output('{"broken": ')
        self.assertFalse(ok)
        self.assertEqual(obj, {})

    def test_values_match_anls_and_types(self) -> None:
        # Short string (<10 chars): 1 edit -> 1 - 1/8 = 0.875 < 0.9 -> False
        self.assertFalse(values_match("95,000 đ", "96,000 đ"))
        self.assertTrue(values_match("95,000 đ", "95,000 đ"))

        # Long string (>=10 chars): 1 edit in 16 chars -> 1 - 1/16 = 0.9375 >= 0.9 -> True
        self.assertTrue(values_match("CÔNG TY TNHH ABC", "CÔNG TY TNHH ABD"))

        # Null & boolean discipline
        self.assertTrue(values_match(None, None))
        self.assertFalse(values_match("Không có", None))
        self.assertTrue(values_match(True, True))
        self.assertFalse(values_match(False, True))

    def test_hungarian_table_matching(self) -> None:
        gt = {
            "chi_tiet_hang_hoa": [
                {"ten_hang": "Cà phê sữa đá", "sl": "2", "thanh_tien": "70,000 đ"},
                {"ten_hang": "Bánh mì thịt", "sl": "1", "thanh_tien": "25,000 đ"},
            ]
        }
        # Shuffled row order should still get 1.0 via Hungarian matching
        pred_shuffled = {
            "chi_tiet_hang_hoa": [
                {"ten_hang": "Bánh mì thịt", "sl": "1", "thanh_tien": "25,000 đ"},
                {"ten_hang": "Cà phê sữa đá", "sl": "2", "thanh_tien": "70,000 đ"},
            ]
        }
        self.assertAlmostEqual(score_part2_sample(pred_shuffled, gt)["score"], 1.0, places=6)

    def test_all_6_golden_samples_and_penalties(self) -> None:
        records = []
        for s in GOLDEN_SAMPLES:
            gt = json.loads(s["ground_truth_json"])
            pred, ok = parse_model_output(f"<think>ok</think>{s['ground_truth_json']}")
            self.assertTrue(ok)
            m = score_part1_sample(pred, gt) if s["task"] == "part1_schema_guided" else score_part2_sample(pred, gt)
            # In BTC's verbatim Part 2 scorer, samples with null leaves (golden_01_p2: 5 non-null / 6 total)
            # score 2*5/(5+6)=10/11 even on exact GT match, while non-null samples score 1.0.
            if s["sample_id"] == "golden_01_p2":
                self.assertAlmostEqual(m["score"], 10.0 / 11.0, places=6)
            else:
                self.assertAlmostEqual(m["score"], 1.0, places=6)
            records.append(
                {
                    "sample_id": s["sample_id"],
                    "task": s["task"],
                    "domain": "golden",
                    "difficulty": "L1",
                    "challenges": [],
                    "raw_output": s["ground_truth_json"],
                    "pred_dict": pred,
                    "gt_dict": gt,
                    "valid_json": True,
                    "metrics": m,
                }
            )

        summary = evaluate_predictions(records)
        expected_p2 = (10.0 / 11.0 + 1.0 + 1.0) / 3.0
        self.assertAlmostEqual(summary["final_score"], 0.4 * 1.0 + 0.6 * expected_p2, places=6)

        # Hallucinating on null drops score and reward in both Part 1 and Part 2
        gt0 = json.loads(GOLDEN_SAMPLES[0]["ground_truth_json"])
        halluc0 = dict(gt0, bank_swift_code="BFTVVNVX")
        self.assertLess(score_part1_sample(halluc0, gt0)["score"], 1.0)
        self.assertGreater(
            compute_btc_reward(json.dumps(gt0), gt0, "part1_schema_guided"),
            compute_btc_reward(json.dumps(halluc0), gt0, "part1_schema_guided"),
        )
        gt1 = json.loads(GOLDEN_SAMPLES[1]["ground_truth_json"])
        halluc1 = dict(gt1, ghi_chu="Không có")
        self.assertGreater(
            compute_btc_reward(json.dumps(gt1), gt1, "part2_schema_induction"),
            compute_btc_reward(json.dumps(halluc1), gt1, "part2_schema_induction"),
        )

        # Negative empty {} checks
        self.assertEqual(score_part2_sample({}, {})["score"], 1.0)
        self.assertEqual(score_part2_sample({"a": "b"}, {})["score"], 0.0)

        report = analyze_errors(records)
        text = format_error_report(report)
        self.assertIn("Final Score", text)


if __name__ == "__main__":
    unittest.main()
