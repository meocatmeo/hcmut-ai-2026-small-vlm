"""Unit tests for real Vietnamese document collector and ChatGPT label importer."""

from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path

import fitz
from PIL import Image, ImageDraw

from src.datagen.collect_real_viet_docs import _decode_row_image, _is_valid_document_image
from src.datagen.import_chatgpt_labels import import_chatgpt_labels, sanitize_part2_dict


def _make_textured_doc_image(w: int = 420, h: int = 560) -> Image.Image:
    img = Image.new("RGB", (w, h), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    for y in range(40, h - 40, 35):
        draw.rectangle((40, y, w - 40, y + 14), fill=(25, 25, 25))
    return img


class TestRealVietChatGPTPipeline(unittest.TestCase):
    def test_decode_and_validate_pil_base64_and_pdf(self) -> None:
        doc_img = _make_textured_doc_image()
        self.assertTrue(_is_valid_document_image(doc_img))
        self.assertIsNotNone(_decode_row_image(doc_img))

        # Blank page rejection
        blank = Image.new("RGB", (500, 600), (255, 255, 255))
        self.assertFalse(_is_valid_document_image(blank))

        # Small icon rejection
        tiny = _make_textured_doc_image(120, 120)
        self.assertFalse(_is_valid_document_image(tiny))

        # Base64 data URI decoding
        buf = io.BytesIO()
        doc_img.save(buf, format="JPEG")
        uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        decoded_uri = _decode_row_image(uri)
        self.assertIsNotNone(decoded_uri)
        self.assertEqual(decoded_uri.size, (420, 560))  # type: ignore[union-attr]

        # Real in-memory PDF page-1 rendering via PyMuPDF
        pdf_doc = fitz.open()
        page = pdf_doc.new_page(width=400, height=550)
        page.insert_text((50, 80), "CONG HOA XA HOI CHU NGHIA VIET NAM - QUYET DINH", fontsize=14)
        pdf_bytes = pdf_doc.tobytes()
        pdf_doc.close()

        decoded_pdf = _decode_row_image({"bytes": pdf_bytes})
        self.assertIsNotNone(decoded_pdf)
        self.assertTrue(_is_valid_document_image(decoded_pdf))  # type: ignore[arg-type]

    def test_import_chatgpt_labels_sanitizes_duals_and_guards_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "doc_viet_00001.jpg"
            _make_textured_doc_image().save(img_path)

            manifest_p = root / "manifest.jsonl"
            manifest_p.write_text(
                json.dumps(
                    {
                        "image_id": "doc_viet_00001",
                        "image_path": img_path.as_posix(),
                        "domain_hint": "don_thuoc_y_te",
                        "domain_group": "y_te_bao_hiem",
                        "challenges": ["real_world_image"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            labels_dir = root / "chatgpt_labels"
            labels_dir.mkdir()
            fenced_payload = """```json
[
  {
    "image_id": "doc_viet_00001.jpg",
    "domain": "don_thuoc_y_te",
    "is_blank_or_non_doc": false,
    "part2_json": {
      "document_title": "ĐƠN THUỐC",
      "Họ và tên": "Nguyễn Văn A",
      "Địa chỉ:": "12 Lý Thường Kiệt, Q.10",
      "danh_sach_thuoc": [
        {"Tên thuốc": "Paracetamol 500mg", "Số lượng": "10 viên"}
      ]
    }
  }
]
```"""
            (labels_dir / "batch_001.json").write_text(fenced_payload, encoding="utf-8")

            # Verify BTC key normalization helper
            san = sanitize_part2_dict({"Địa chỉ:": "12 Lý Thường Kiệt", "Đơn vị": "Bệnh viện"})
            self.assertEqual(san, {"dia_chi": "12 Lý Thường Kiệt", "don_vi": "Bệnh viện"})

            # Clean import produces 1 Part-2 row + 1 Part-1 row
            out_raw = root / "chatgpt_labeled_raw.jsonl"
            val_clean = root / "val_clean.jsonl"
            val_clean.write_text(
                json.dumps({"sample_id": "other_01", "image_path": "data/val/other.jpg"}) + "\n",
                encoding="utf-8",
            )
            summary = import_chatgpt_labels(
                manifest_path=manifest_p,
                labels_dir=labels_dir,
                output_raw_jsonl=out_raw,
                check_no_leak_against=[val_clean],
                seed=7,
            )
            self.assertEqual(summary["total_rows_written"], 2)
            rows = [json.loads(line) for line in out_raw.read_text(encoding="utf-8").splitlines() if line.strip()]
            by_task = {r["task"]: r for r in rows}
            self.assertIn("part2_schema_induction", by_task)
            self.assertIn("part1_schema_guided", by_task)
            p2_gt = json.loads(by_task["part2_schema_induction"]["ground_truth_json"])
            self.assertIn("ho_va_ten", p2_gt)
            self.assertIn("dia_chi", p2_gt)
            self.assertEqual(p2_gt["danh_sach_thuoc"][0]["ten_thuoc"], "Paracetamol 500mg")

            # Leakage guard must raise ValueError if val shares the image_path
            val_leak = root / "val_leak.jsonl"
            val_leak.write_text(
                json.dumps({"sample_id": "val_01", "image_path": img_path.as_posix()}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                import_chatgpt_labels(
                    manifest_path=manifest_p,
                    labels_dir=labels_dir,
                    output_raw_jsonl=out_raw,
                    check_no_leak_against=[val_leak],
                )


if __name__ == "__main__":
    unittest.main()
