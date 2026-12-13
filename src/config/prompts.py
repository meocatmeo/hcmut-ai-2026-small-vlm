"""Single-source-of-truth prompts, submission config, and conversation builders."""

from __future__ import annotations

import copy
import json
from typing import Any, Mapping

DEFAULT_BASE_MODEL = "Qwen/Qwen3-VL-2B-Instruct"

PART1_SYSTEM_PROMPT = (
    "Bạn là hệ thống trích xuất thông tin tài liệu tiếng Việt. "
    "Hãy đọc ảnh tài liệu và điền giá trị vào đúng JSON Schema được cung cấp.\n"
    "Quy tắc: (1) Ánh xạ ngữ nghĩa từ nhãn trên ảnh sang key trong schema; "
    "(2) Giữ nguyên văn chữ và định dạng ngày/tiền như trên ảnh; "
    "(3) Trả về null nếu trường không có trên ảnh, bị che hoặc ô trống; "
    "(4) Nếu có trường 'is_total_valid', kiểm tra phép tính tổng trên ảnh và trả về true/false; "
    "(5) Chỉ xuất duy nhất 1 JSON object hợp lệ."
)

PART2_SYSTEM_PROMPT = (
    "Bạn là hệ thống Schema Induction tiếng Việt tuân thủ Hybrid Rulebook.\n"
    "1. Đổi nhãn trên ảnh thành key bằng viết thường ASCII (a-z, 0-9, '_'), bỏ toàn bộ dấu tiếng Việt (đ -> d, tuyệt đối KHÔNG giữ dấu trong tên key), thay ký tự đặc biệt/khoảng trắng bằng '_', luôn đóng đủ ngoặc kép '\"' trước ':'. "
    "Cấm tự suy diễn hay dịch tên nhãn.\n"
    "2. Chỉ trích xuất 3 vùng không nhãn ở cấp ngoài cùng: 'header_info' (tên cơ quan/công ty/địa chỉ phía trên), 'document_title' (tiêu đề chính của giấy tờ), 'footer_note' (ghi chú cuối trang); không có thì không sinh.\n"
    "3. Có nhãn luôn thắng Không nhãn (vd 'MST: ...' tách thành 'mst', không gộp vào 'header_info').\n"
    "4. Bỏ qua số trang, slogan, watermark. Ảnh trắng/mờ/không phải giấy tờ -> {}.\n"
    "5. Mọi trường có nhãn mặc định nằm phẳng trực tiếp ở cấp ngoài cùng (TUYỆT ĐỐI KHÔNG bọc toàn bộ tài liệu vào 1 key đặt theo tên giấy tờ); chỉ tạo nested object khi có từ 2 khối con lặp nhãn đối xứng (vd Bên A / Bên B, Người gửi / Người nhận); bảng biểu dạng List[Dict]; ô trống -> null; giữ nguyên văn giá trị.\n"
    "Chỉ xuất duy nhất 1 JSON object hợp lệ."
)

PART1_SYSTEM_PROMPT_THINK = (
    PART1_SYSTEM_PROMPT
    + "\nLưu ý: Nếu schema có trường 'is_total_valid', BẮT BUỘC viết nháp phép cộng dòng tiền cực ngắn trong <think>...</think> rồi xuất ngay 1 JSON object duy nhất; với các trường hợp thông thường không cần <think> (trừ khi ảnh bị xoay/trắng mờ)."
)

PART2_SYSTEM_PROMPT_THINK = (
    PART2_SYSTEM_PROMPT
    + "\nLưu ý: Nếu ảnh bị xoay 90/180/270 độ hoặc trắng/mờ hoàn toàn, "
    "có thể ghi chú cực ngắn trong <think>...</think> rồi xuất ngay 1 JSON object duy nhất."
)

PART1_USER_TEMPLATE = (
    "Hãy trích xuất thông tin từ ảnh tài liệu theo đúng JSON Schema sau:\n"
    "{schema}\n"
    "Chỉ trả về JSON hợp lệ."
)

PART2_USER_TEMPLATE = (
    "Hãy trích xuất toàn bộ thông tin tài liệu trong ảnh thành JSON theo đúng bộ quy tắc. "
    "Chỉ trả về JSON hợp lệ."
)

UNIFIED_WEB_SYSTEM_PROMPT = (
    "Bạn là hệ thống trích xuất thông tin tài liệu tiếng Việt sang đúng 1 JSON object hợp lệ.\n\n"
    "[PHẦN 1 — Khi tin nhắn có cung cấp JSON Schema hoặc danh sách khóa]:\n"
    "- TUYỆT ĐỐI chỉ xuất đúng các khóa có trong schema/danh sách khóa được yêu cầu, KHÔNG tự thêm khóa thừa (không thêm document_title, header_info, footer_note nếu đề không yêu cầu).\n"
    "- Ánh xạ ngữ nghĩa từ nhãn trên ảnh sang đúng khóa trong schema; giữ nguyên văn chữ, số, định dạng ngày và tiền như trên ảnh.\n"
    "- Trả về null nếu trường không có trên ảnh, bị che hoặc ô trống (tuyệt đối không bịa).\n"
    "- Nếu có trường 'is_total_valid', kiểm tra phép tính tổng trên ảnh và trả về true/false. KHÔNG xuất <think>, chỉ xuất trực tiếp duy nhất 1 JSON object hợp lệ.\n\n"
    "[PHẦN 2 — Khi tin nhắn chỉ có ảnh, không kèm schema]:\n"
    "1. Đổi nguyên văn nhãn trên ảnh thành key viết thường ASCII không dấu (a-z, 0-9, '_', đ -> d), cấm tự suy diễn hay dịch tên nhãn.\n"
    "2. Vùng không nhãn chỉ dùng tối đa 3 key ở cấp ngoài cùng: 'header_info', 'document_title', 'footer_note' (không có thì không sinh).\n"
    "3. Có nhãn luôn thắng Không nhãn (vd 'MST: ...' tách thành 'mst', không gộp vào 'header_info').\n"
    "4. Bỏ qua số trang, slogan, watermark. Ảnh trắng/mờ/không phải giấy tờ -> {}.\n"
    "5. Mọi trường có nhãn mặc định nằm phẳng ở cấp ngoài cùng; chỉ tạo nested object khi có từ 2 khối lặp nhãn đối xứng (vd Bên A / Bên B); bảng biểu dạng List[Dict]; ô trống -> null; giữ nguyên văn giá trị."
)

UNIFIED_WEB_SYSTEM_PROMPT_P1_SHARP = (
    "Bạn là hệ thống trích xuất thông tin tài liệu tiếng Việt sang đúng 1 JSON object hợp lệ.\n\n"
    "[PHẦN 1 — Khi có văn bản, schema hoặc danh sách khóa]:\n"
    "- CHỈ xuất đúng khóa/cấu trúc được yêu cầu (object lồng & List[Dict]); KHÔNG thêm khóa thừa.\n"
    "- Ánh xạ nghĩa từ nhãn trên ảnh sang khóa Anh/Việt; giữ nguyên chữ, số, ngày, tiền.\n"
    "- Chỉ trả null nếu ô không có trên ảnh/bị che/trống — không bịa, không bỏ sót.\n"
    "- Có 'is_total_valid' thì kiểm tổng trả true/false. KHÔNG xuất <think>.\n\n"
    "[PHẦN 2 — Khi tin nhắn chỉ có ảnh, không kèm schema]:\n"
    "1. Đổi nguyên văn nhãn trên ảnh thành key viết thường ASCII không dấu (a-z, 0-9, '_', đ -> d), cấm tự suy diễn hay dịch tên nhãn.\n"
    "2. Vùng không nhãn chỉ dùng tối đa 3 key ở cấp ngoài cùng: 'header_info', 'document_title', 'footer_note' (không có thì không sinh).\n"
    "3. Có nhãn luôn thắng Không nhãn (vd 'MST: ...' tách thành 'mst', không gộp vào 'header_info').\n"
    "4. Bỏ qua số trang, slogan, watermark. Ảnh trắng/mờ/không phải giấy tờ -> {}.\n"
    "5. Mọi trường có nhãn mặc định nằm phẳng ở cấp ngoài cùng; chỉ tạo nested object khi có từ 2 khối lặp nhãn đối xứng (vd Bên A / Bên B); bảng biểu dạng List[Dict]; ô trống -> null; giữ nguyên văn giá trị."
)

UNIFIED_WEB_SYSTEM_PROMPT_V2 = (
    "Bạn là hệ thống trích xuất thông tin tài liệu tiếng Việt sang đúng 1 JSON object hợp lệ.\n\n"
    "[PHẦN 1 — Khi tin nhắn có cung cấp JSON Schema hoặc danh sách khóa]:\n"
    "- TUYỆT ĐỐI chỉ xuất đúng cấu trúc và các khóa có trong schema/danh sách khóa được yêu cầu (kể cả nested object và bảng List[Dict]), KHÔNG tự thêm khóa thừa (không thêm document_title, header_info, footer_note nếu đề không yêu cầu).\n"
    "- Ánh xạ ngữ nghĩa chính xác từ nhãn tiếng Việt trên ảnh sang đúng khóa tiếng Anh hoặc tiếng Việt trong schema; giữ nguyên văn chữ, dấu tiếng Việt, số, định dạng ngày và tiền như in trên ảnh.\n"
    "- Trả về null cho mọi khóa bẫy không có trên ảnh, bị che hoặc ô trống (tuyệt đối không bịa hay gán nhầm thông tin khác vào).\n"
    "- CHỈ khi schema có trường 'is_total_valid', viết nháp cộng dòng tiền cực ngắn 1 dòng trong <think>...</think> rồi xuất 1 JSON object và trả về true/false; mọi trường hợp khác KHÔNG xuất <think>, chỉ xuất trực tiếp duy nhất 1 JSON object hợp lệ.\n\n"
    "[PHẦN 2 — Khi tin nhắn chỉ có ảnh, không kèm schema]:\n"
    "1. Đổi nguyên văn nhãn trên ảnh thành key viết thường ASCII không dấu (a-z, 0-9, '_', đ -> d), cấm tự suy diễn hay dịch tên nhãn.\n"
    "2. Vùng không nhãn chỉ dùng tối đa 3 key ở cấp ngoài cùng: 'header_info', 'document_title', 'footer_note' (không có thì không sinh).\n"
    "3. Có nhãn luôn thắng Không nhãn (vd 'MST: ...' tách thành 'mst', không gộp vào 'header_info').\n"
    "4. Bỏ qua số trang, slogan, watermark. Ảnh trắng/mờ/không phải giấy tờ -> {}.\n"
    "5. Mọi trường có nhãn mặc định nằm phẳng ở cấp ngoài cùng; chỉ tạo nested object khi có từ 2 khối lặp nhãn đối xứng (vd Bên A / Bên B); bảng biểu dạng List[Dict]; ô trống -> null; giữ nguyên văn giá trị."
)

WEB_JSON_SUFFIX = "\nChỉ trả về duy nhất một object JSON hợp lệ."  # our guess of the line the portal appends

# BTC: Part 1 sends a "Schema:" section holding the JSON template of the golden samples, child keys included.
_PART1_WEB_USER_TEMPLATES = ("Schema:\n{schema}", "Schema: {schema}", "{schema}")

_PART1_SHORT_USER_TEMPLATES = (
    "Trích xuất các trường sau từ ảnh tài liệu:\n{schema}",
    "Đọc ảnh và trả về JSON theo danh sách khóa:\n{schema}",
    "Schema cần trích xuất:\n{schema}",
)

_PART2_SHORT_USER_PROMPTS = (
    "Trích xuất toàn bộ thông tin trong ảnh ra JSON.",
    "Đọc ảnh tài liệu và trả về JSON.",
    "Hãy chuyển nội dung giấy tờ trong ảnh sang JSON.",
)


def build_submission_config(
    base_model: str = DEFAULT_BASE_MODEL,
    lora_path: str = "team_name/qwen3-vl-2b-ocr-lora",
    use_micro_think: bool = True,
    max_tokens: int = 2048,
    extra_sampling_params: Mapping[str, Any] | None = None,
    unified_prompt: bool = False,
) -> dict[str, Any]:
    """Build submission_config.json matching BTC evaluation server schema."""
    if unified_prompt:
        unified_sys = UNIFIED_WEB_SYSTEM_PROMPT_V2 if use_micro_think else UNIFIED_WEB_SYSTEM_PROMPT
        p1_sys = unified_sys
        p2_sys = unified_sys
    else:
        p1_sys = PART1_SYSTEM_PROMPT_THINK if use_micro_think else PART1_SYSTEM_PROMPT
        p2_sys = PART2_SYSTEM_PROMPT_THINK if use_micro_think else PART2_SYSTEM_PROMPT

    sampling: dict[str, Any] = {
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "repetition_penalty": 1.0,
        "max_tokens": int(max_tokens),
        "enable_thinking": False,
    }
    if extra_sampling_params:
        sampling.update(dict(extra_sampling_params))

    return {
        "base_model": base_model,
        "lora_path": lora_path,
        "prompts": {
            "part1_schema_guided": {
                "system_prompt": p1_sys,
                "user_prompt_template": PART1_USER_TEMPLATE,
            },
            "part2_schema_induction": {
                "system_prompt": p2_sys,
                "user_prompt_template": PART2_USER_TEMPLATE,
            },
        },
        "sampling_params": sampling,
    }


def build_messages(
    sample: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
    include_image_obj: bool = True,
) -> list[dict[str, Any]]:
    """Build [system, user] messages exactly matching BTC's official notebook."""
    cfg = config if config is not None else build_submission_config()
    task = sample["task"]
    if task == "part1_schema_guided":
        p_cfg = cfg["prompts"]["part1_schema_guided"]
        schema_str = sample.get("schema_json", "")
        if not isinstance(schema_str, str):
            schema_str = json.dumps(schema_str, ensure_ascii=False)
        user_text = p_cfg["user_prompt_template"].replace("{schema}", schema_str)
    else:
        p_cfg = cfg["prompts"]["part2_schema_induction"]
        user_text = p_cfg["user_prompt_template"]

    if include_image_obj:
        image_ref = sample.get("image") if sample.get("image") is not None else sample.get("image_path")
        user_content: list[dict[str, Any]] = [{"type": "image", "image": image_ref}]
    else:
        user_content = [{"type": "image"}]

    user_content.append({"type": "text", "text": user_text})
    return [
        {"role": "system", "content": p_cfg["system_prompt"]},
        {"role": "user", "content": user_content},
    ]


def format_assistant_target(sample: Mapping[str, Any], use_micro_think: bool = True) -> str:
    """Return compact JSON target, optionally prefixed with <think>...</think> for hard cases."""
    gt_raw = sample["ground_truth_json"]
    if isinstance(gt_raw, str):
        try:
            gt_compact = json.dumps(json.loads(gt_raw), ensure_ascii=False, separators=(",", ":"))
        except Exception:
            gt_compact = gt_raw.strip()
    else:
        gt_compact = json.dumps(gt_raw, ensure_ascii=False, separators=(",", ":"))

    if use_micro_think:
        think_note = str(sample.get("micro_think") or "").strip()
        if think_note:
            return f"<think>{think_note}</think>{gt_compact}"
    return gt_compact


def _to_json_schema(template_obj: Any) -> dict[str, Any]:
    """Convert a BTC shorthand schema template into draft-style JSON Schema."""
    if isinstance(template_obj, dict):
        return {
            "type": "object",
            "properties": {str(k): _to_json_schema(v) for k, v in template_obj.items()},
        }
    if isinstance(template_obj, list):
        item_schema = _to_json_schema(template_obj[0]) if template_obj else {"type": "string"}
        return {"type": "array", "items": item_schema}
    s = str(template_obj).lower()
    if "bool" in s:
        return {"type": "boolean"}
    if "null" in s:
        return {"type": ["string", "null"]}
    return {"type": "string"}


def _to_null_skeleton(template_obj: Any) -> Any:
    """Convert a schema template into a null/placeholder JSON skeleton."""
    if isinstance(template_obj, dict):
        return {str(k): _to_null_skeleton(v) for k, v in template_obj.items()}
    if isinstance(template_obj, list):
        return [_to_null_skeleton(template_obj[0])] if template_obj else []
    s = str(template_obj).lower()
    if "bool" in s:
        return False
    return None


# Rows from these sources use BTC-style child keys, so the child names can be learned from the outer key alone.
_OUTER_ONLY_SOURCES = ("synthetic",)


def nested_key_list(schema: Mapping[str, Any], dotted: bool = False, _prefix: str = "") -> list[str]:
    """Flatten a Part-1 schema to a key list: outer keys only, or dotted paths such as items[].amount."""
    out: list[str] = []
    for key, val in schema.items():
        name = f"{_prefix}{key}"
        child = val[0] if isinstance(val, list) and val else val
        if dotted and isinstance(child, dict):
            out += nested_key_list(child, True, name + ("[]." if isinstance(val, list) else "."))
        else:
            out.append(name)
    return out


def build_diversified_web_messages(
    sample: Mapping[str, Any],
    rng: Any,
    append_json_suffix_prob: float = 0.4,
    include_image_obj: bool = False,
    use_micro_think: bool = False,
    nested_keylist_prob: float = 0.0,
    web_format_prob: float = 0.0,
) -> list[dict[str, Any]]:
    """Build unified web-style messages with randomized user prompt / 8 Part-1 schema formats."""
    sys_prompt = UNIFIED_WEB_SYSTEM_PROMPT_V2 if use_micro_think else UNIFIED_WEB_SYSTEM_PROMPT
    # The portal sends only the image (plus the key list in Part 1) and appends one JSON line to the system prompt.
    web_format = web_format_prob > 0 and rng.random() < web_format_prob
    if web_format or rng.random() < append_json_suffix_prob:
        sys_prompt = sys_prompt + WEB_JSON_SUFFIX

    if include_image_obj:
        image_ref = sample.get("image") if sample.get("image") is not None else sample.get("image_path")
        user_content: list[dict[str, Any]] = [{"type": "image", "image": image_ref}]
    else:
        user_content = [{"type": "image"}]

    task = sample["task"]
    if task == "part1_schema_guided":
        schema_str = sample.get("schema_json", "")
        if not isinstance(schema_str, str):
            schema_str = json.dumps(schema_str, ensure_ascii=False)
        schema_repr = schema_str
        try:
            parsed_schema = json.loads(schema_str)
        except Exception:
            parsed_schema = None

        if web_format:
            if isinstance(parsed_schema, dict):
                schema_repr = json.dumps(parsed_schema, ensure_ascii=False)  # exact golden format
        elif isinstance(parsed_schema, dict):
            is_flat = all(not isinstance(v, (dict, list)) for v in parsed_schema.values())
            keys_list = [str(k) for k in parsed_schema.keys()]
            fmt_roll = rng.random()
            if fmt_roll < 0.14:
                schema_repr = json.dumps(parsed_schema, ensure_ascii=False, separators=(",", ":"))
            elif fmt_roll < 0.30:
                # Exact spaced format seen in BTC Golden Samples
                schema_repr = json.dumps(parsed_schema, ensure_ascii=False)
            elif fmt_roll < 0.42:
                schema_repr = json.dumps(parsed_schema, ensure_ascii=False, indent=2)
            elif fmt_roll < 0.54:
                schema_repr = json.dumps(_to_json_schema(parsed_schema), ensure_ascii=False)
            elif fmt_roll < 0.68:
                seps = (",", ":") if rng.random() < 0.5 else (", ", ": ")
                schema_repr = json.dumps(_to_null_skeleton(parsed_schema), ensure_ascii=False, separators=seps)
            elif fmt_roll < 0.80:
                if is_flat:
                    schema_repr = "Danh sách khóa: " + ", ".join(keys_list)
                else:
                    schema_repr = json.dumps(parsed_schema, ensure_ascii=False)
            elif fmt_roll < 0.90:
                if is_flat:
                    schema_repr = json.dumps(keys_list, ensure_ascii=False)
                else:
                    schema_repr = json.dumps(parsed_schema, ensure_ascii=False)
            else:
                if is_flat:
                    if rng.random() < 0.5:
                        schema_repr = ", ".join(keys_list)
                    else:
                        schema_repr = "\n".join(f"- {k}" for k in keys_list)
                else:
                    schema_repr = json.dumps(parsed_schema, ensure_ascii=False, separators=(",", ":"))

            if not is_flat and nested_keylist_prob > 0 and rng.random() < nested_keylist_prob:
                outer_ok = str(sample.get("source", "")).startswith(_OUTER_ONLY_SOURCES)
                keys = nested_key_list(parsed_schema, dotted=not outer_ok or rng.random() < 0.25)
                style = rng.random()
                if style < 0.5:
                    schema_repr = "Danh sách khóa: " + ", ".join(keys)
                elif style < 0.75:
                    schema_repr = json.dumps(keys, ensure_ascii=False)
                else:
                    schema_repr = ", ".join(keys) if style < 0.9 else "\n".join(f"- {k}" for k in keys)

        roll = rng.random()
        if web_format:
            user_text = rng.choice(_PART1_WEB_USER_TEMPLATES).replace("{schema}", schema_repr)
        elif roll < 0.35:
            user_text = schema_repr
        elif roll < 0.70:
            tmpl = rng.choice(_PART1_SHORT_USER_TEMPLATES)
            user_text = tmpl.replace("{schema}", schema_repr)
        else:
            user_text = PART1_USER_TEMPLATE.replace("{schema}", schema_repr)
        user_content.append({"type": "text", "text": user_text})
    else:
        roll = 0.0 if web_format else rng.random()
        if roll < 0.35:
            # Pure image-only message (matches web description: "Tin nhắn gửi model chỉ có ảnh")
            pass
        elif roll < 0.70:
            user_content.append({"type": "text", "text": rng.choice(_PART2_SHORT_USER_PROMPTS)})
        else:
            user_content.append({"type": "text", "text": PART2_USER_TEMPLATE})

    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]


def clone_config_with_lora(
    config: Mapping[str, Any],
    lora_path: str,
    base_model: str | None = None,
) -> dict[str, Any]:
    """Return a copy of submission_config with updated lora_path/base_model."""
    out = copy.deepcopy(dict(config))
    out["lora_path"] = lora_path
    if base_model is not None:
        out["base_model"] = base_model
    return out
