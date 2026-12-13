"""Convert one or more raw JSONL files (synthetic + real public) into unified SFT JSONL."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.config.prompts import (
    build_diversified_web_messages,
    build_messages,
    build_submission_config,
    format_assistant_target,
)

_VI_PRIORITY_PUBLIC_SOURCES = (
    "public_viet_invoices",
    "public_viet_mcocr",
    "public_viet_tablevqa",
)


def _permute_schema_json(schema_str: str, rng: random.Random) -> str:
    if not schema_str:
        return schema_str
    try:
        obj = json.loads(schema_str)
    except Exception:
        return schema_str
    if not isinstance(obj, dict):
        return schema_str
    keys = list(obj.keys())
    has_valid = "is_total_valid" in keys
    other_keys = [k for k in keys if k != "is_total_valid"]
    rng.shuffle(other_keys)
    if has_valid:
        other_keys.append("is_total_valid")
    reordered = {k: obj[k] for k in other_keys}
    return json.dumps(reordered, ensure_ascii=False, separators=(",", ":"))


def _stratified_public_cap(
    public_rows: list[dict[str, Any]],
    max_public_samples: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample up to max_public_samples evenly across sources, giving Vietnamese sources round-robin priority."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in public_rows:
        buckets[str(row.get("source", "public_unknown"))].append(row)
    for rows in buckets.values():
        rng.shuffle(rows)

    ordered_keys = [k for k in _VI_PRIORITY_PUBLIC_SOURCES if k in buckets]
    ordered_keys.extend(sorted(k for k in buckets if k not in ordered_keys))

    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < max_public_samples:
        added_round = False
        for k in ordered_keys:
            if idx < len(buckets[k]):
                selected.append(buckets[k][idx])
                added_round = True
                if len(selected) >= max_public_samples:
                    break
        if not added_round:
            break
        idx += 1
    return selected


def _assert_no_val_leakage(
    train_rows: Sequence[dict[str, Any]],
    val_paths: Sequence[str | Path],
) -> None:
    """Raise ValueError if any sample_id or normalized image_path overlaps held-out validation splits."""
    train_ids = {str(r.get("sample_id", "")) for r in train_rows if r.get("sample_id")}
    train_imgs = {Path(str(r.get("image_path", ""))).as_posix() for r in train_rows if r.get("image_path")}

    for vp in val_paths:
        p = Path(vp)
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                vrow = json.loads(line)
                sid = str(vrow.get("sample_id", ""))
                if sid and sid in train_ids:
                    raise ValueError(f"Data leakage: sample_id '{sid}' appears in both train and '{p.as_posix()}'.")
                img_p = str(vrow.get("image_path", ""))
                if img_p and Path(img_p).as_posix() in train_imgs:
                    raise ValueError(f"Data leakage: image_path '{img_p}' appears in both train and '{p.as_posix()}'.")


def convert_raw_to_sft(
    input_path: str | Path | Sequence[str | Path],
    output_path: str | Path,
    use_micro_think: bool = True,
    permute_p1_schema: bool = True,
    part1_repeat: int = 1,
    part2_repeat: int = 1,
    max_public_samples: int | None = None,
    check_no_leak_against: Sequence[str | Path] | None = None,
    seed: int = 42,
    max_tokens: int = 2048,
    unified_web_prompt: bool = False,
    diversify_user_prompts: bool = False,
    nested_keylist_prob: float = 0.0,
    web_format_prob: float = 0.0,
) -> dict[str, Any]:
    """Convert raw JSONL file(s) into Qwen3-VL conversation JSONL ready for SFTTrainer."""
    rng = random.Random(seed)
    cfg = build_submission_config(
        use_micro_think=use_micro_think,
        max_tokens=max_tokens,
        unified_prompt=unified_web_prompt,
    )
    in_paths = [Path(input_path)] if isinstance(input_path, (str, Path)) else [Path(p) for p in input_path]
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    raw_rows: list[dict[str, Any]] = []
    public_rows: list[dict[str, Any]] = []
    for p in in_paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if str(obj.get("source", "")).startswith("public_"):
                    public_rows.append(obj)
                else:
                    raw_rows.append(obj)

    if max_public_samples is not None and len(public_rows) > max_public_samples:
        public_rows = _stratified_public_cap(public_rows, max_public_samples=max_public_samples, rng=rng)

    combined_raw = raw_rows + public_rows
    if check_no_leak_against:
        _assert_no_val_leakage(combined_raw, check_no_leak_against)

    public_by_source = dict(sorted(Counter(str(r.get("source", "")) for r in public_rows).items()))
    sft_rows: list[dict[str, Any]] = []
    p1_count = 0
    p2_count = 0

    for row in combined_raw:
        repeat = part1_repeat if row["task"] == "part1_schema_guided" else part2_repeat
        for rep_idx in range(max(1, repeat)):
            rec = dict(row)
            if permute_p1_schema and rec["task"] == "part1_schema_guided" and rec.get("schema_json"):
                rec["schema_json"] = _permute_schema_json(rec["schema_json"], rng)

            if diversify_user_prompts:
                msgs = build_diversified_web_messages(
                    rec,
                    rng=rng,
                    include_image_obj=False,
                    use_micro_think=use_micro_think,
                    nested_keylist_prob=nested_keylist_prob,
                    web_format_prob=web_format_prob,
                )
            else:
                msgs = build_messages(rec, config=cfg, include_image_obj=False)
            target_text = format_assistant_target(rec, use_micro_think=use_micro_think)
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": target_text}]})
            sft_item: dict[str, Any] = {
                "sample_id": f"{rec['sample_id']}_r{rep_idx}" if repeat > 1 else rec["sample_id"],
                "task": rec["task"],
                "images": [rec["image_path"]],
                "messages": msgs,
                "domain": rec.get("domain", ""),
                "difficulty": rec.get("difficulty", ""),
                "source": rec.get("source", "synthetic"),
                "challenges": rec.get("challenges", []),
            }
            clean_img_p = str(rec.get("clean_image_path") or "").strip()
            if clean_img_p:
                sft_item["clean_images"] = [clean_img_p]
            sft_rows.append(sft_item)
            if rec["task"] == "part1_schema_guided":
                p1_count += 1
            else:
                p2_count += 1

    rng.shuffle(sft_rows)
    with out_p.open("w", encoding="utf-8") as f:
        for item in sft_rows:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    total_out = len(sft_rows)
    return {
        "input_rows": len(combined_raw),
        "synthetic_rows": len(raw_rows),
        "public_rows": len(public_rows),
        "public_by_source": public_by_source,
        "output_rows": total_out,
        "part1_rows": p1_count,
        "part2_rows": p2_count,
        "part1_ratio": round(p1_count / total_out, 4) if total_out else 0.0,
        "part2_ratio": round(p2_count / total_out, 4) if total_out else 0.0,
        "output_path": out_p.as_posix(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified Qwen3-VL SFT JSONL from synthetic + public JSONLs.")
    parser.add_argument("--input", nargs="+", required=True, help="One or more raw JSONL paths.")
    parser.add_argument("--output", type=str, required=True, help="Output SFT JSONL path.")
    parser.add_argument("--use-micro-think", action="store_true", help="Include <think> scratchpad on hard cases.")
    parser.add_argument("--no-permute-schema", action="store_true")
    parser.add_argument("--part1-repeat", type=int, default=1)
    parser.add_argument("--part2-repeat", type=int, default=1)
    parser.add_argument("--max-public-samples", type=int, default=None)
    parser.add_argument(
        "--check-no-leak-against",
        nargs="+",
        default=None,
        help="Validation JSONL path(s) to verify zero sample_id/image_path overlap.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--unified-web-prompt", action="store_true")
    parser.add_argument("--diversify-user-prompts", action="store_true")
    parser.add_argument("--nested-keylist-prob", type=float, default=0.0, help="Share of nested Part-1 rows asked with a key list.")
    parser.add_argument("--web-format-prob", type=float, default=0.0, help="Share of rows in the exact portal message format.")
    args = parser.parse_args()

    res = convert_raw_to_sft(
        input_path=args.input,
        output_path=args.output,
        use_micro_think=args.use_micro_think,
        permute_p1_schema=not args.no_permute_schema,
        part1_repeat=args.part1_repeat,
        part2_repeat=args.part2_repeat,
        max_public_samples=args.max_public_samples,
        check_no_leak_against=args.check_no_leak_against,
        seed=args.seed,
        max_tokens=args.max_tokens,
        unified_web_prompt=args.unified_web_prompt,
        diversify_user_prompts=args.diversify_user_prompts,
        nested_keylist_prob=args.nested_keylist_prob,
        web_format_prob=args.web_format_prob,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
