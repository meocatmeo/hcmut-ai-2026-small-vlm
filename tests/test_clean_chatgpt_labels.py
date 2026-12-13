"""Tests for the ChatGPT-label filter used to prepare real documents for training."""

import json
import random
import unittest
from collections import Counter

from src.datagen.clean_chatgpt_labels import (
    build_clean_rows,
    clean_part1,
    contains_value,
    disputed_values,
    has_bad_cell,
    part2_is_usable,
    payment_is_inconsistent,
    vietnamese_part1,
)


def meta(bucket: str) -> dict:
    return {"source_bucket": bucket, "image_path": f"x/{bucket}.jpg", "domain_hint": "d", "domain_group": "g"}


class TestCleanChatgptLabels(unittest.TestCase):
    def test_trap_nulls_dropped_but_printed_blank_kept(self) -> None:
        p1 = {"tax_id": None, "phone_number": None, "patient_name": None, "cashier": None, "email": "a@b.vn"}
        self.assertEqual(clean_part1(p1, {}, Counter()), {"cashier": None, "email": "a@b.vn"})

    def test_placeholders_and_copied_labels(self) -> None:
        self.assertTrue(has_bad_cell({"the_bao_hiem_y_te": "GB 4 35 [không đọc được] 208"}))
        self.assertTrue(has_bad_cell({"ma_so_nguoi_benh": "Mã số người bệnh"}))
        self.assertTrue(has_bad_cell({"items": [{"ten": "Không đọc rõ"}]}))
        self.assertTrue(has_bad_cell({"huyet_ap": "/"}))
        self.assertTrue(has_bad_cell({"bac_si": "(Ký, ghi rõ họ tên)"}))
        self.assertFalse(has_bad_cell({"pk": "PK Số 1 [Ngoại]", "tong": "0", "chan_doan": None}))

    def test_total_uses_amount_due(self) -> None:
        p2 = {"thanh_tien": "67 000", "giam_gia": "18 000", "thanh_toan": "49 000", "tien_khach_dua": "49 000"}
        self.assertEqual(clean_part1({"total_amount": "67 000"}, p2, Counter()), {"total_amount": "49 000"})
        self.assertFalse(payment_is_inconsistent(p2))
        shifted = {"thanh_toan": "64 000", "tien_khach_dua": "15 000"}
        self.assertTrue(payment_is_inconsistent(shifted))
        self.assertEqual(clean_part1({"total_amount": "64 000"}, shifted, Counter()), {})

    def test_only_single_digit_disputes_are_flagged(self) -> None:
        p1 = {"no": "12345", "date": "01/02/2024", "total": "121 000", "name": "Muối", "items": [{"amt": "5.000"}]}
        reread = {"no": "12344", "date": None, "total": "154 000", "name": "Muoi", "items": [{"amt": "6,000"}]}
        self.assertEqual(disputed_values(p1, reread), {"12345", "5.000"})
        self.assertTrue(contains_value({"a": [{"b": "x 5.000"}]}, {"5.000"}))
        self.assertFalse(contains_value(p1, set()))

    def test_part2_rules(self) -> None:
        self.assertFalse(part2_is_usable("vn_gov_docs", {"so": "1", "ngay": "2", "a": "3"}))
        self.assertTrue(part2_is_usable("mcocr_real_receipts", {"so": "1", "ngay": "2", "tong": "3"}))
        self.assertFalse(part2_is_usable("vaipe_prescriptions", {"gioi_tinh": "Nam", "thuoc": [], "ngay": "1"}))

    def test_vietnamese_request_skips_split_dates(self) -> None:
        p2 = {"ngay": "15", "thang": "10", "ky_hieu": "1C24", "so": "0027", "tong_cong": "5.000", "thu_ngan": "Lan"}
        got = vietnamese_part1("mcocr_highres_vat", {}, p2, random.Random(0))
        self.assertEqual(got, {"ky_hieu": "1C24", "tong_cong": "5.000", "thu_ngan": "Lan"})

    def test_rows_exclude_id_cards_and_keep_schema_aligned(self) -> None:
        label = {
            "domain": "hoa_don",
            "part1_json": {"a": "1", "b": "2", "c": "3", "tax_id": None},
            "part2_json": {"header_info": "X", "so": "1", "ngay": "2/2", "tong": "3", "ghi_chu": None, "thu_ngan": "Lan"},
        }
        rows, stats = build_clean_rows(
            {"r": meta("mcocr_real_receipts"), "c": meta("cccd_raw")}, {"r": label, "c": label}
        )
        self.assertEqual(stats["image_dropped_cccd_raw"], 1)
        self.assertEqual({r["sample_id"] for r in rows}, {"cgptc_r_p1", "cgptc_r_p1vi", "cgptc_r_p2"})
        for r in rows:
            if r["task"] == "part1_schema_guided":
                gt = json.loads(r["ground_truth_json"])
                self.assertEqual(list(json.loads(r["schema_json"])), list(gt))
                self.assertNotIn("header_info", gt)


if __name__ == "__main__":
    unittest.main()
