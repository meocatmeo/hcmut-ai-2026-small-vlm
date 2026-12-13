"""Fast, fault-tolerant concurrent image labeling via an OpenAI-compatible Vision API (e.g. 9router).

Reads images from `data/real_viet_for_chatgpt/manifest.jsonl`, skips any `image_id`
already present in `chatgpt_labels/*.json` or `chatgpt_labels/_cache/*.json`, sends
1 image per API call across N concurrent workers for maximum OCR precision and speed,
validates every response against the BTC Hybrid Rulebook, writes per-image cache files
immediately (100% resumable on Ctrl+C/crash), assembles `batch_XXX.json` files, and
optionally runs `import_chatgpt_labels` at the end.

Never hardcodes API keys: pass `--api-key` or set `OPENAI_API_KEY`.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from src.datagen.import_chatgpt_labels import (
    _parse_label_payload,
    import_chatgpt_labels,
    sanitize_part2_dict,
)

SYSTEM_PROMPT = """Bạn là chuyên gia gán nhãn dữ liệu OCR trích xuất cấu trúc tài liệu tiếng Việt theo chuẩn JSON Hybrid Rulebook.
Chỉ trả về DUY NHẤT 1 JSON object hợp lệ (không markdown fence, không giải thích ngoài JSON).

Schema bắt buộc cho mỗi ảnh:
{
  "image_id": "<đúng image_id được cung cấp>",
  "domain": "<loại giấy tờ snake_case không dấu, vd: don_thuoc_y_te, van_ban_hanh_chinh, cccd, hoa_don_gtgt, hoa_don_ban_le>",
  "is_blank_or_non_doc": false,
  "part2_json": { "...": "..." },
  "part1_json": { "...": "..." }
}

QUY TẮC BẮT BUỘC CHO `part2_json` (Hybrid Rulebook):
1. Toàn bộ key phải là snake_case ASCII viết thường không dấu (`a-z`, `0-9`, `_`; `đ`/`Đ` -> `d`), TUYỆT ĐỐI KHÔNG giữ dấu tiếng Việt trong tên key, cấm dịch nhãn sang tiếng Anh hay tự suy diễn. Đổi trực tiếp nguyên văn nhãn in trên ảnh thành key (vd: "Họ và tên:" -> "ho_va_ten", "SĐT:" -> "sdt", "Mã số thuế:" -> "ma_so_thue", "Đơn vị:" -> "don_vi").
2. Vùng KHÔNG có nhãn in kèm chỉ được dùng tối đa 3 key ở cấp ngoài cùng (chỉ sinh khi thực sự có):
   - "header_info": tên cơ quan/đơn vị ban hành, địa chỉ, hotline phía trên cùng không có nhãn.
   - "document_title": tiêu đề chính thức viết hoa/in đậm của giấy tờ (vd: "ĐƠN THUỐC", "QUYẾT ĐỊNH", "CĂN CƯỚC CÔNG DÂN").
   - "footer_note": ghi chú/lời dặn/ký tên cuối trang không có nhãn rõ.
3. Có nhãn luôn thắng Không nhãn: hễ cụm nào có nhãn (vd "MST: ...", "Địa chỉ: ...", "Số: ...") phải tách thành key riêng, KHÔNG gộp vào `header_info`.
4. Bỏ qua số trang, watermark, slogan quảng cáo. Nếu ảnh bị trắng xóa/mờ không đọc nổi hoặc không phải tài liệu giấy tờ -> đặt `"is_blank_or_non_doc": true`, `"part2_json": {}`, `"part1_json": {}`.
5. Cấu trúc:
   - Mọi trường có nhãn mặc định đặt phẳng ở cấp ngoài cùng (KHÔNG bọc toàn tài liệu vào 1 key tên văn bản).
   - Chỉ tạo nested object khi có từ 2 khối lặp nhãn đối xứng (vd `ben_a`/`ben_b`, `nguoi_gui`/`nguoi_nhan`).
   - Mọi bảng biểu (danh sách thuốc, hàng hóa, chi tiết...) xuất dạng List[Dict] (`[{"stt": "...", "ten_thuoc": "...", ...}]`), mỗi cột là 1 key viết thường không dấu đúng theo tiêu đề cột.
   - Ô có nhãn nhưng để trống -> `null`. Giữ nguyên văn 100% giá trị trên ảnh (dấu tiếng Việt, định dạng ngày, dấu chấm/phẩy tiền tệ, đơn vị). Không bịa chữ không nhìn thấy.

QUY TẮC CHO `part1_json` (Schema-Guided — KHÔNG cần xuất `part1_schema`):
- Chọn 5–12 trường quan trọng nhất (gồm cả nested object / list bảng nếu có) với tên key tự nhiên (tiếng Anh chuẩn hoặc tiếng Việt sát đề thi như `document_id`, `issue_date`, `patient_name`, `total_amount`, `items`, `seller`, `buyer`...).
- Nếu user yêu cầu thêm trường bẫy `null`, thêm 1–2 trường hợp lý nhưng KHÔNG xuất hiện trên ảnh với giá trị `null` (vd `"tax_id": null`, `"email": null`, `"phone_number": null`) để model học chống bịa.
- Giá trị trích xuất giữ nguyên văn 100% như trên ảnh."""


def encode_image_b64(image_path: Path, max_dim: int = 1536, jpeg_quality: int = 90) -> str:
    """Load, EXIF-orient, optionally downscale preserving aspect ratio, and base64-encode as JPEG."""
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode != "RGB":
            im = im.convert("RGB")
        w, h = im.size
        longest = max(w, h)
        if max_dim > 0 and longest > max_dim:
            scale = max_dim / float(longest)
            im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_response_text(resp_json: dict[str, Any]) -> str:
    """Extract assistant text content from standard OpenAI Chat Completions JSON."""
    choices = resp_json.get("choices") or []
    if not choices:
        raise ValueError(f"Empty choices in API response: {str(resp_json)[:300]}")
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in ("text", "output_text"):
                parts.append(str(item.get("text") or ""))
        return "\n".join(parts).strip()
    raise ValueError(f"Unsupported message content format: {type(content)}")


def _parse_and_validate_entry(raw_text: str, expected_image_id: str, domain_hint: str) -> dict[str, Any]:
    """Parse API text into a single validated label dict compatible with `import_chatgpt_labels`."""
    entries = _parse_label_payload(raw_text)
    if not entries:
        raise ValueError(f"Could not parse JSON object from response: {raw_text[:250]}")

    entry = entries[0]
    if len(entries) > 1:
        for cand in entries:
            cid = Path(str(cand.get("image_id") or "")).stem
            if cid == expected_image_id:
                entry = cand
                break

    raw_p2 = entry.get("part2_json")
    if isinstance(raw_p2, str):
        raw_p2 = json.loads(raw_p2)
    san_p2 = sanitize_part2_dict(raw_p2)
    if san_p2 is None:
        raise ValueError("Missing or invalid `part2_json` dict in model output")

    is_blank = bool(entry.get("is_blank_or_non_doc")) or (san_p2 == {})
    raw_p1 = entry.get("part1_json")
    if isinstance(raw_p1, str):
        try:
            raw_p1 = json.loads(raw_p1)
        except Exception:
            raw_p1 = None
    if not isinstance(raw_p1, dict):
        raw_p1 = {}

    out: dict[str, Any] = {
        "image_id": expected_image_id,
        "domain": str(entry.get("domain") or domain_hint or "real_viet_document").strip(),
        "is_blank_or_non_doc": is_blank,
        "part2_json": san_p2,
    }
    if raw_p1:
        out["part1_json"] = raw_p1
    return out


class RouterClient:
    """Thread-safe OpenAI-compatible Chat Completions client with adaptive parameter fallback."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: int = 120,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        reasoning_effort: str = "",
        use_json_mode: bool = True,
    ) -> None:
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort.strip()
        self.use_json_mode = use_json_mode
        self._lock = threading.Lock()
        self._disable_json_mode = not use_json_mode
        self._disable_reasoning = not bool(self.reasoning_effort)
        self._disable_temperature = False

    def _build_payload(self, user_text: str, image_b64: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_b64}",
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
            "max_tokens": self.max_tokens,
        }
        with self._lock:
            if not self._disable_temperature:
                payload["temperature"] = self.temperature
            if not self._disable_json_mode:
                payload["response_format"] = {"type": "json_object"}
            if not self._disable_reasoning and self.reasoning_effort:
                payload["reasoning_effort"] = self.reasoning_effort
        return payload

    def call_vision(self, user_text: str, image_b64: str, max_retries: int = 5) -> str:
        last_err: Exception | None = None
        for attempt in range(1, max_retries + 1):
            payload = self._build_payload(user_text, image_b64)
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(
                self.endpoint,
                data=data,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "OpenAI/Python",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = resp.read().decode("utf-8")
                parsed = json.loads(body)
                return _extract_response_text(parsed)
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")[:500]
                last_err = RuntimeError(f"HTTP {e.code}: {err_body}")
                # Adaptively drop optional params if router/model rejects them with 400/422
                if e.code in (400, 422):
                    low = err_body.lower()
                    changed = False
                    with self._lock:
                        if "reasoning" in low and not self._disable_reasoning:
                            self._disable_reasoning = True
                            changed = True
                        if "response_format" in low and not self._disable_json_mode:
                            self._disable_json_mode = True
                            changed = True
                        if "temperature" in low and not self._disable_temperature:
                            self._disable_temperature = True
                            changed = True
                    if changed:
                        continue
                if e.code in (401, 403):
                    raise last_err
                backoff = min(30.0, (2.0 ** (attempt - 1)) + random.uniform(0.2, 1.0))
                if e.code == 429:
                    backoff = min(45.0, backoff * 2.0)
                time.sleep(backoff)
            except Exception as e:
                last_err = e
                backoff = min(20.0, (1.8 ** (attempt - 1)) + random.uniform(0.2, 0.8))
                time.sleep(backoff)
        raise RuntimeError(f"Failed after {max_retries} attempts: {last_err}")


def load_existing_ids(labels_dir: Path, cache_dir: Path) -> dict[str, dict[str, Any]]:
    """Load already-labeled entries from both batch_*.json and per-image _cache/*.json."""
    existing: dict[str, dict[str, Any]] = {}
    for fp in sorted(labels_dir.glob("batch_*.json")):
        try:
            entries = _parse_label_payload(fp.read_text(encoding="utf-8"))
            for e in entries:
                img_id = Path(str(e.get("image_id") or "")).stem
                if img_id:
                    existing[img_id] = e
        except Exception:
            continue
    if cache_dir.exists():
        for fp in sorted(cache_dir.glob("*.json")):
            try:
                e = json.loads(fp.read_text(encoding="utf-8"))
                img_id = Path(str(e.get("image_id") or fp.stem)).stem
                if img_id:
                    existing[img_id] = e
            except Exception:
                continue
    return existing


def write_completed_batches(
    manifest_rows: list[dict[str, Any]],
    all_entries: dict[str, dict[str, Any]],
    labels_dir: Path,
) -> list[str]:
    """Assemble and atomically write batch_XXX.json for every batch that has >= 1 newly completed items."""
    by_batch: dict[str, list[str]] = defaultdict(list)
    for row in manifest_rows:
        bname = Path(str(row.get("batch_dir") or "batch_001")).name
        by_batch[bname].append(str(row["image_id"]))

    written: list[str] = []
    for bname, ids in sorted(by_batch.items()):
        batch_fp = labels_dir / f"{bname}.json"
        if batch_fp.exists():
            # Preserve existing complete batch files untouched
            try:
                cur = _parse_label_payload(batch_fp.read_text(encoding="utf-8"))
                cur_ids = {Path(str(x.get("image_id") or "")).stem for x in cur}
                if all(i in cur_ids for i in ids):
                    continue
            except Exception:
                pass
        if all(i in all_entries for i in ids):
            batch_list = [all_entries[i] for i in ids]
            tmp_fp = labels_dir / f".{bname}.json.tmp"
            tmp_fp.write_text(
                json.dumps(batch_list, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp_fp, batch_fp)
            written.append(bname)
    return written


def run_labeling(args: argparse.Namespace) -> int:
    api_key = (args.api_key or os.environ.get("OPENAI_API_KEY") or "").strip()
    if not api_key:
        print("ERROR: Missing API key. Pass --api-key or set OPENAI_API_KEY.", file=sys.stderr)
        return 2

    manifest_path = Path(args.manifest)
    labels_dir = Path(args.labels_dir)
    cache_dir = labels_dir / "_cache"
    labels_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Filter by batch range if requested
    target_rows = manifest_rows
    if args.batches:
        allowed = {b.strip() for b in args.batches.split(",") if b.strip()}
        target_rows = [r for r in manifest_rows if Path(str(r.get("batch_dir", ""))).name in allowed]

    existing = load_existing_ids(labels_dir, cache_dir)
    todo = [r for r in target_rows if str(r["image_id"]) not in existing]
    if args.limit > 0:
        todo = todo[: args.limit]

    print(
        f"Manifest: {len(manifest_rows)} total | Already labeled: {len(existing)} | "
        f"Remaining to label: {len(todo)} | Workers: {args.workers} | Model: {args.model}",
        flush=True,
    )
    if not todo:
        written = write_completed_batches(manifest_rows, existing, labels_dir)
        if written:
            print(f"Assembled {len(written)} batch files: {written}", flush=True)
        if args.auto_import:
            summary = import_chatgpt_labels(
                manifest_path=manifest_path,
                labels_dir=labels_dir,
                output_raw_jsonl=args.output_raw,
            )
            print("Auto-import summary:", json.dumps(summary, ensure_ascii=False), flush=True)
        return 0

    client = RouterClient(
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        timeout=args.timeout,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        use_json_mode=not args.no_json_mode,
    )

    state_lock = threading.Lock()
    done_ok = 0
    done_err = 0
    failed_ids: list[tuple[str, str]] = []
    t_start = time.time()

    def process_one(idx: int, row: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str, float]:
        t0 = time.time()
        img_id = str(row["image_id"])
        img_path = Path(str(row["image_path"]))
        domain_hint = str(row.get("domain_hint") or "real_viet_document")
        add_null_trap = (idx % 5) in (0, 2)  # 40% deterministic null-trap instruction

        user_text = (
            f"image_id: {img_id}\n"
            f"domain_hint: {domain_hint}\n"
            + (
                "Yêu cầu thêm cho part1_json: thêm 1-2 trường hợp lý KHÔNG có trên ảnh với giá trị null.\n"
                if add_null_trap
                else "Yêu cầu part1_json: chọn 5-12 trường quan trọng nhất (không cần trường bẫy).\n"
            )
            + "Trích xuất đầy đủ, chính xác 100% nội dung trên ảnh sang 1 JSON object hợp lệ."
        )

        try:
            img_b64 = encode_image_b64(img_path, max_dim=args.max_image_dim, jpeg_quality=90)
            last_parse_err = ""
            for parse_try in range(2):
                raw_text = client.call_vision(user_text, img_b64, max_retries=args.max_retries)
                try:
                    entry = _parse_and_validate_entry(raw_text, img_id, domain_hint)
                    # Atomic per-image checkpoint
                    cpath = cache_dir / f"{img_id}.json"
                    ctmp = cache_dir / f".{img_id}.json.tmp"
                    ctmp.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
                    os.replace(ctmp, cpath)
                    return img_id, entry, "", time.time() - t0
                except Exception as pe:
                    last_parse_err = str(pe)
                    if parse_try == 0:
                        user_text += "\nCHÚ Ý: Lần trước JSON sai định dạng. Bắt buộc trả về 1 JSON object hợp lệ có `part2_json`."
            return img_id, None, f"ParseError: {last_parse_err}", time.time() - t0
        except Exception as e:
            return img_id, None, str(e), time.time() - t0

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(process_one, idx, row): row
            for idx, row in enumerate(todo)
        }
        for fut in as_completed(futs):
            row = futs[fut]
            bname = Path(str(row.get("batch_dir") or "")).name
            img_id, entry, err, dt = fut.result()
            with state_lock:
                if entry is not None:
                    existing[img_id] = entry
                    done_ok += 1
                    newly_written = write_completed_batches(manifest_rows, existing, labels_dir)
                else:
                    done_err += 1
                    failed_ids.append((img_id, err))
                    newly_written = []

                completed = done_ok + done_err
                elapsed = max(0.01, time.time() - t_start)
                rate = completed / elapsed
                eta_min = ((len(todo) - completed) / rate) / 60.0 if rate > 0 else 0.0
                status = f"OK ({dt:.1f}s)" if entry is not None else f"ERR: {err[:120]}"
                batch_msg = f" -> SAVED {newly_written}" if newly_written else ""
                print(
                    f"[{completed}/{len(todo)}] {bname} | {img_id} | {status} | "
                    f"{rate:.2f} img/s | ETA {eta_min:.1f}m | ok={done_ok} err={done_err}{batch_msg}",
                    flush=True,
                )

    final_written = write_completed_batches(manifest_rows, existing, labels_dir)
    if final_written:
        print(f"Final assembled batches: {final_written}", flush=True)

    if failed_ids:
        fail_log = labels_dir / "_failed_ids.json"
        fail_log.write_text(
            json.dumps([{"image_id": i, "error": e} for i, e in failed_ids], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"WARNING: {len(failed_ids)} images failed (logged to {fail_log}). Re-run the same command to retry only failed images!", flush=True)

    if args.auto_import:
        summary = import_chatgpt_labels(
            manifest_path=manifest_path,
            labels_dir=labels_dir,
            output_raw_jsonl=args.output_raw,
        )
        print("Auto-import summary:", json.dumps(summary, ensure_ascii=False), flush=True)

    return 0 if done_err == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent Vietnamese document labeling via OpenAI-compatible Vision API.")
    parser.add_argument("--base-url", default="http://localhost:20128/v1", help="OpenAI-compatible base URL")
    parser.add_argument("--api-key", default="", help="API key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--model", default="cx/gpt-6-luna", help="Vision model ID")
    parser.add_argument("--manifest", default="data/real_viet_for_chatgpt/manifest.jsonl")
    parser.add_argument("--labels-dir", default="data/real_viet_for_chatgpt/chatgpt_labels")
    parser.add_argument("--output-raw", default="data/real_viet_for_chatgpt/chatgpt_labeled_raw.jsonl")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent API requests (4-8 recommended)")
    parser.add_argument("--max-image-dim", type=int, default=1536, help="Max width/height px (0 = no resize)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--reasoning-effort", default="medium", help="Optional reasoning_effort (low/medium/high or empty)")
    parser.add_argument("--no-json-mode", action="store_true", help="Disable response_format=json_object")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--batches", default="", help="Optional comma-separated batch names, e.g. batch_003,batch_004")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of images to label (for quick test)")
    parser.add_argument("--no-auto-import", dest="auto_import", action="store_false", help="Skip auto-running import_chatgpt_labels at the end")
    parser.set_defaults(auto_import=True)
    args = parser.parse_args()
    raise SystemExit(run_labeling(args))


if __name__ == "__main__":
    main()
