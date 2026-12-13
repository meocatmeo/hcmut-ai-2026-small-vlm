"""Download, deduplicate, quality-filter, and batch real Vietnamese document images for ChatGPT labeling."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .import_public import _resize_cap
from .import_viet_hf_extra import _existing_image_hashes

DEFAULT_SOURCES: list[dict[str, Any]] = [
    {
        "bucket": "vn_gov_docs",
        "hf_id": "Tucker6742/Vietnamese-government-document",
        "config": "default",
        "split": "train",
        "field": "pdf",
        "page_size": 20,
        "target": 200,
        "domain_hint": "van_ban_hanh_chinh_nha_nuoc",
        "domain_group": "hanh_chinh_phap_ly",
    },
    {
        "bucket": "vaipe_prescriptions",
        "hf_id": "Elfsong/VAIPE_P",
        "config": "default",
        "split": "train",
        "field": "image",
        "target": 200,
        "domain_hint": "don_thuoc_y_te",
        "domain_group": "y_te_bao_hiem",
    },
    {
        "bucket": "cccd_raw",
        "hf_id": "vinhnguyenxyz/CCCD-raw-images",
        "config": "default",
        "split": "train",
        "field": "image",
        "target": 150,
        "domain_hint": "cccd_giay_to_tuy_than",
        "domain_group": "hanh_chinh_phap_ly",
    },
    {
        "bucket": "mcocr_real_receipts",
        "hf_id": "DThai/mcocr-test",
        "config": "default",
        "split": "train",
        "field": "image",
        "target": 150,
        "domain_hint": "phieu_thanh_toan_hoa_don_ban_le",
        "domain_group": "thuong_mai_hoa_don",
    },
    {
        "bucket": "mcocr_highres_vat",
        "hf_id": "DThai/mcocr",
        "config": "default",
        "split": "train",
        "field": "image",
        "target": 19,
        "domain_hint": "hoa_don_gtgt",
        "domain_group": "thuong_mai_hoa_don",
    },
]

CHATGPT_LABELING_PROMPT_MD = """# Hướng dẫn Dán nhãn Tài liệu Tiếng Việt bằng ChatGPT (Chuẩn Hybrid Rulebook BTC)

## Cách thao tác nhanh (mỗi lượt 1 folder trong `batches/batch_XXX/`)
1. Mở ChatGPT (nên dùng **GPT-4o** / **GPT-4.1** / **GPT-5 Thinking**, bật chế độ trả về code JSON).
2. Kéo-thả **10 đến 20 ảnh** trong một thư mục `batches/batch_XXX/` (ví dụ `batches/batch_001/`, giữ nguyên tên file như `doc_viet_laion_00001.jpg`).
3. Dán nguyên **Prompt chuẩn BTC** bên dưới kèm danh sách tên file vừa tải lên.
4. Copy nguyên mảng JSON ChatGPT trả về và lưu vào **`chatgpt_labels/batch_XXX.json`** (ví dụ `chatgpt_labels/batch_001.json`).
5. Sau khi dán nhãn xong các batch mong muốn, chạy lệnh kiểm tra & chuyển đổi sang `raw.jsonl` chuẩn SFT:
   ```bash
   python -m src.datagen.import_chatgpt_labels --manifest data/real_viet_for_chatgpt/manifest.jsonl --labels-dir data/real_viet_for_chatgpt/chatgpt_labels --output data/real_viet_for_chatgpt/chatgpt_labeled_raw.jsonl
   ```

---

## Prompt chuẩn BTC (Copy-paste nguyên văn vào ChatGPT cùng loạt ảnh)

```text
Bạn là chuyên gia gán nhãn dữ liệu OCR trích xuất cấu trúc tài liệu tiếng Việt theo chuẩn JSON Hybrid Rulebook.
Với MỖI ảnh tôi tải lên, hãy nhìn thật kỹ nội dung chữ/số/bảng trên ảnh (không bịa chữ không nhìn thấy) và trả về DUY NHẤT 1 mảng JSON gồm các object tương ứng từng ảnh theo đúng schema sau:

[
  {
    "image_id": "<tên file bỏ đuôi .jpg, ví dụ doc_viet_laion_00001>",
    "domain": "<loại giấy tờ ngắn bằng snake_case không dấu, vd: don_thuoc_y_te, cong_van_hanh_chinh, cccd, hoa_don_gtgt, bang_bao_gia, ho_so_giao_duc>",
    "is_blank_or_non_doc": false,
    "part2_json": {
      "...": "..."
    },
    "part1_schema": {
      "...": "string"
    },
    "part1_json": {
      "...": "..."
    }
  }
]

QUY TẮC BẮT BUỘC CHO `part2_json` (Hybrid Rulebook — cực kỳ quan trọng):
1. Toàn bộ key phải là snake_case ASCII viết thường không dấu (`a-z`, `0-9`, `_`; `đ`/`Đ` -> `d`), TUYỆT ĐỐI KHÔNG giữ dấu tiếng Việt trong tên key, cấm dịch tên nhãn sang tiếng Anh hay tự suy diễn. Đổi trực tiếp nguyên văn nhãn in trên ảnh thành key (vd: "Họ và tên:" -> "ho_va_ten", "SĐT:" -> "sdt", "Mã số thuế:" -> "ma_so_thue", "Đơn vị:" -> "don_vi").
2. Vùng KHÔNG có nhãn in kèm chỉ được dùng tối đa 3 key ở cấp ngoài cùng (chỉ sinh khi thực sự có):
   - `"header_info"`: tên cơ quan, đơn vị ban hành, địa chỉ, hotline phía trên cùng không có nhãn.
   - `"document_title"`: tiêu đề chính thức viết hoa/in đậm của giấy tờ (vd: "ĐƠN THUỐC", "QUYẾT ĐỊNH", "CĂN CƯỚC CÔNG DÂN").
   - `"footer_note"`: ghi chú/lời dặn/ký tên cuối trang không có nhãn rõ.
3. Có nhãn luôn thắng Không nhãn: hễ cụm nào có nhãn (vd "MST: ...", "Địa chỉ: ...", "Số: ...") phải tách thành key riêng, KHÔNG gộp vào `header_info`.
4. Bỏ qua số trang, watermark, slogan quảng cáo. Nếu ảnh bị trắng xóa/mờ không đọc nổi hoặc không phải tài liệu giấy tờ -> đặt `"is_blank_or_non_doc": true`, `"part2_json": {}`.
5. Cấu trúc:
   - Mọi trường có nhãn mặc định đặt phẳng trực tiếp ở cấp ngoài cùng (KHÔNG bọc toàn tài liệu vào 1 key tên văn bản).
   - Chỉ tạo nested object khi có từ 2 khối lặp nhãn đối xứng (vd `ben_a` / `ben_b`, `nguoi_gui` / `nguoi_nhan`).
   - Mọi bảng biểu (danh sách thuốc, hàng hóa, chi tiết...) phải xuất dạng List[Dict] (`[{"stt": "...", "ten_thuoc": "...", ...}]`), mỗi cột là một key viết thường không dấu đúng theo tiêu đề cột.
   - Ô có nhãn nhưng để trống -> `null`. Giữ nguyên văn 100% giá trị (dấu tiếng Việt, định dạng ngày, dấu chấm/phẩy tiền tệ, đơn vị).

QUY TẮC CHO `part1_schema` & `part1_json` (Schema-Guided):
- Chọn 5–12 trường quan trọng nhất (gồm cả nested/bảng nếu có) với tên key tự nhiên (có thể pha tên key chuẩn tiếng Việt hoặc tiếng Anh sát đề thi như `document_id`, `issue_date`, `patient_name`, `total_amount`, `items`...), thêm tối đa 0–1 trường bẫy không có trên ảnh với giá trị `null`.
- Mọi key trong `part1_schema` và `part1_json` phải khớp nhau 100%, giá trị trích xuất giữ nguyên văn như trên ảnh.
- Chỉ xuất duy nhất khối JSON hợp lệ (không giải thích dài dòng bên ngoài).
```
"""


def _render_pdf_bytes_page1(pdf_bytes: bytes, dpi: int = 150) -> Image.Image | None:
    """Render first page of a PDF byte stream into an RGB PIL image via PyMuPDF."""
    import fitz

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        if len(doc) == 0:
            return None
        page = doc[0]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    finally:
        doc.close()


def _download_bytes(url: str, timeout: int = 20, max_bytes: int = 12_000_000) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        cl = resp.headers.get("Content-Length")
        if cl and cl.isdigit() and int(cl) > max_bytes:
            return None
        data = resp.read(max_bytes + 1)
        if len(data) > max_bytes:
            return None
        return data


def _decode_row_image(val: Any, dpi: int = 150, max_pdf_bytes: int = 8_000_000) -> Image.Image | None:
    """Decode PIL Image, base64 data URI, URL, raw image/PDF dict, or local path into RGB PIL."""
    if val is None:
        return None
    if isinstance(val, Image.Image):
        return val.convert("RGB")
    if isinstance(val, list):
        if len(val) != 1:
            return None
        val = val[0]
        if isinstance(val, Image.Image):
            return val.convert("RGB")

    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        if s.startswith("data:image/") and ";base64," in s:
            b64_part = s.split(";base64,", 1)[1]
            raw = base64.b64decode(b64_part)
            return Image.open(io.BytesIO(raw)).convert("RGB")
        if s.startswith(("http://", "https://")):
            raw = _download_bytes(s, max_bytes=max_pdf_bytes)
            if not raw:
                return None
            if raw[:4] == b"%PDF":
                return _render_pdf_bytes_page1(raw, dpi=dpi)
            return Image.open(io.BytesIO(raw)).convert("RGB")
        p = Path(s)
        if p.exists():
            if p.suffix.lower() == ".pdf":
                return _render_pdf_bytes_page1(p.read_bytes(), dpi=dpi)
            return Image.open(p).convert("RGB")
        return None

    if isinstance(val, dict):
        raw_bytes = val.get("bytes")
        if isinstance(raw_bytes, (bytes, bytearray)) and len(raw_bytes) > 0:
            b = bytes(raw_bytes)
            if b[:4] == b"%PDF":
                return _render_pdf_bytes_page1(b, dpi=dpi)
            return Image.open(io.BytesIO(b)).convert("RGB")

        src = val.get("src")
        if isinstance(src, str) and src.startswith(("http://", "https://")):
            size_b = val.get("size_bytes")
            is_pdf_hint = ".pdf" in src.lower().split("?", 1)[0]
            if is_pdf_hint and isinstance(size_b, int) and size_b > max_pdf_bytes:
                thumb = val.get("thumbnail")
                if isinstance(thumb, dict) and thumb.get("src"):
                    return _decode_row_image(thumb["src"], dpi=dpi, max_pdf_bytes=max_pdf_bytes)
                return None
            raw = _download_bytes(src, max_bytes=max_pdf_bytes)
            if raw:
                if raw[:4] == b"%PDF":
                    return _render_pdf_bytes_page1(raw, dpi=dpi)
                return Image.open(io.BytesIO(raw)).convert("RGB")
            thumb = val.get("thumbnail")
            if isinstance(thumb, dict) and thumb.get("src"):
                return _decode_row_image(thumb["src"], dpi=dpi, max_pdf_bytes=max_pdf_bytes)
            return None

        p_str = val.get("path")
        if isinstance(p_str, str) and Path(p_str).exists():
            return _decode_row_image(p_str, dpi=dpi, max_pdf_bytes=max_pdf_bytes)

    return None


def _is_valid_document_image(img: Image.Image, min_side: int = 280, max_aspect: float = 4.5, min_std: float = 8.0) -> bool:
    """Reject tiny icons, extreme strips, and blank/solid pages."""
    w, h = img.size
    short_s, long_s = min(w, h), max(w, h)
    if short_s < min_side or short_s <= 0:
        return False
    if (long_s / float(short_s)) > max_aspect:
        return False
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    return float(np.std(gray)) >= min_std


def _fetch_ds_server_rows(hf_id: str, config: str, split: str, offset: int, length: int = 100) -> dict[str, Any]:
    q = urllib.parse.quote(hf_id, safe="")
    c = urllib.parse.quote(config, safe="")
    s = urllib.parse.quote(split, safe="")
    url = f"https://datasets-server.huggingface.co/rows?dataset={q}&config={c}&split={s}&offset={offset}&length={length}"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))
    return {"rows": []}


def _assign_round_robin_batches(
    bucket_items: dict[str, list[dict[str, Any]]],
    batches_dir: Path,
    batch_size: int = 20,
) -> None:
    """Mix domains round-robin into batches/batch_XXX folders of batch_size images."""
    ordered: list[dict[str, Any]] = []
    keys = [k for k, v in bucket_items.items() if v]
    idx = 0
    while True:
        added = False
        for k in keys:
            if idx < len(bucket_items[k]):
                ordered.append(bucket_items[k][idx])
                added = True
        if not added:
            break
        idx += 1

    for i, item in enumerate(ordered):
        b_idx = (i // max(1, batch_size)) + 1
        b_dir = batches_dir / f"batch_{b_idx:03d}"
        b_dir.mkdir(parents=True, exist_ok=True)
        src_img = Path(item["image_path"])
        dst_img = b_dir / src_img.name
        dst_img.write_bytes(src_img.read_bytes())
        item["batch_dir"] = b_dir.as_posix()


def collect_real_viet_docs(
    out_dir: str | Path = "data/real_viet_for_chatgpt",
    sources: list[dict[str, Any]] | None = None,
    dedup_against: list[str | Path] | None = None,
    batch_size: int = 20,
    max_side: int = 1600,
    target_scale: float = 1.0,
) -> dict[str, Any]:
    """Download unique real Vietnamese doc images from HF datasets-server and package for ChatGPT."""
    out_root = Path(out_dir)
    img_dir = out_root / "images"
    batches_dir = out_root / "batches"
    labels_dir = out_root / "chatgpt_labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    batches_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    if dedup_against is None:
        dedup_against = [
            "data/public_real/public_part1_raw.jsonl",
            "data/public_real_extra/public_extra_p1_raw.jsonl",
            "data/train_v1/val_indomain_raw.jsonl",
            "data/train_v1/val_unseen_raw.jsonl",
            "data/patch_v3/val_stress_raw.jsonl",
        ]

    seen_hashes = _existing_image_hashes([Path(p) for p in dedup_against])
    print(f"[collect_real_viet_docs] Loaded {len(seen_hashes)} existing image hashes for dedup/no-leak.", flush=True)

    active_sources = sources if sources is not None else DEFAULT_SOURCES
    bucket_items: dict[str, list[dict[str, Any]]] = {}
    stats_per_bucket: dict[str, dict[str, Any]] = {}
    all_records: list[dict[str, Any]] = []

    for src_cfg in active_sources:
        bucket = str(src_cfg["bucket"])
        hf_id = str(src_cfg["hf_id"])
        cfg = str(src_cfg.get("config", "default"))
        split = str(src_cfg.get("split", "train"))
        field = str(src_cfg.get("field", "image"))
        page_size = int(src_cfg.get("page_size", 100))
        target = max(1, int(round(int(src_cfg["target"]) * float(target_scale))))
        scan_cap = max(target * 4, 150)

        saved = 0
        scanned = 0
        skipped_invalid = 0
        skipped_dup = 0
        errors = 0
        offset = 0
        bucket_items[bucket] = []

        print(f"[collect] Starting {bucket} ({hf_id} {cfg}/{split}) target={target}...", flush=True)
        while saved < target and scanned < scan_cap:
            try:
                page = _fetch_ds_server_rows(hf_id, cfg, split, offset=offset, length=min(page_size, scan_cap - scanned))
            except Exception as exc:
                errors += 1
                print(f"[collect] {bucket} API error at offset={offset}: {exc}", flush=True)
                break
            rows = page.get("rows") or []
            if not rows:
                break

            for wrap in rows:
                if saved >= target or scanned >= scan_cap:
                    break
                scanned += 1
                row = wrap.get("row") or {}
                try:
                    img = _decode_row_image(row.get(field))
                    if img is None or not _is_valid_document_image(img):
                        skipped_invalid += 1
                        continue
                    img = _resize_cap(img, max_side=max_side)
                    md5 = hashlib.md5(img.tobytes()).hexdigest()
                    if md5 in seen_hashes:
                        skipped_dup += 1
                        continue
                    seen_hashes.add(md5)

                    img_id = f"{bucket}_{saved:05d}"
                    img_path = img_dir / f"{img_id}.jpg"
                    img.save(img_path, format="JPEG", quality=92)
                    rec = {
                        "image_id": img_id,
                        "image_path": img_path.as_posix(),
                        "batch_dir": "",
                        "source_bucket": bucket,
                        "hf_dataset": hf_id,
                        "domain_hint": str(src_cfg.get("domain_hint", bucket)),
                        "domain_group": str(src_cfg.get("domain_group", "tong_hop_thuc_te")),
                        "width": img.width,
                        "height": img.height,
                        "md5": md5,
                    }
                    bucket_items[bucket].append(rec)
                    all_records.append(rec)
                    saved += 1
                except Exception:
                    errors += 1

            offset += len(rows)
            if len(rows) < page_size and offset >= int(page.get("num_rows_total") or offset):
                break

        stats_per_bucket[bucket] = {
            "hf_id": hf_id,
            "target": target,
            "saved": saved,
            "scanned": scanned,
            "skipped_invalid": skipped_invalid,
            "skipped_dup": skipped_dup,
            "errors": errors,
        }
        print(f"[collect] Finished {bucket}: saved={saved}/{target} (scanned={scanned}, dup={skipped_dup}, invalid={skipped_invalid}, err={errors})", flush=True)

    _assign_round_robin_batches(bucket_items, batches_dir=batches_dir, batch_size=batch_size)

    manifest_path = out_root / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    prompt_path = out_root / "CHATGPT_LABELING_PROMPT.md"
    prompt_path.write_text(CHATGPT_LABELING_PROMPT_MD, encoding="utf-8")

    num_batches = len(list(batches_dir.glob("batch_*")))
    summary = {
        "out_dir": out_root.as_posix(),
        "total_images_saved": len(all_records),
        "num_batches": num_batches,
        "batch_size": batch_size,
        "manifest_path": manifest_path.as_posix(),
        "prompt_path": prompt_path.as_posix(),
        "labels_dir": labels_dir.as_posix(),
        "per_bucket": stats_per_bucket,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect diverse real Vietnamese document images for ChatGPT labeling.")
    ap.add_argument("--out-dir", default="data/real_viet_for_chatgpt")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--target-scale", type=float, default=1.0)
    args = ap.parse_args()

    collect_real_viet_docs(
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        max_side=args.max_side,
        target_scale=args.target_scale,
    )


if __name__ == "__main__":
    main()
