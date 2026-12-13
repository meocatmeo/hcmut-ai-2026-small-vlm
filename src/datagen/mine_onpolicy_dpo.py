"""On-policy DPO preference pair miner using Unified Web Prompt + official BTC scorer."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from src.config.prompts import (
    DEFAULT_BASE_MODEL,
    build_diversified_web_messages,
    build_messages,
    build_submission_config,
)
from src.datagen.build_sft_data import _assert_no_val_leakage as assert_no_leakage
from src.datagen.label_noise import has_null_on_printed_field, is_real_photo_row, rollouts_contradict_label
from src.eval.scorer import compute_btc_reward, parse_model_output, score_part1_sample, score_part2_sample
from src.eval_local import bucket_indices_by_task


def _score_rollout_text(txt: str, row: dict[str, Any], gt_dict: dict[str, Any]) -> tuple[float, float, str]:
    pred_dict, valid = parse_model_output(txt)
    if not valid:
        sc = 0.0
    elif row["task"] == "part1_schema_guided":
        sc = score_part1_sample(pred_dict, gt_dict)["score"]
    else:
        sc = score_part2_sample(pred_dict, gt_dict)["score"]
    rew = compute_btc_reward(txt, gt_dict, row["task"])
    return float(sc), float(rew), txt


def _select_stratified_rows(
    rows: list[dict[str, Any]],
    max_samples: int,
    p1_ratio: float | None,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Select up to max_samples rows with optional Part-1/Part-2 stratification and top-up."""
    if p1_ratio is None:
        pool = list(rows)
        rng.shuffle(pool)
        return pool[:max_samples]
    p1 = [r for r in rows if r.get("task") == "part1_schema_guided"]
    p2 = [r for r in rows if r.get("task") != "part1_schema_guided"]
    rng.shuffle(p1)
    rng.shuffle(p2)
    n_p1 = min(len(p1), round(max_samples * float(p1_ratio)))
    n_p2 = min(len(p2), max_samples - n_p1)
    selected = p1[:n_p1] + p2[:n_p2]
    target_total = min(max_samples, len(rows))
    if len(selected) < target_total:
        rem = p1[n_p1:] + p2[n_p2:]
        selected.extend(rem[: target_total - len(selected)])
    rng.shuffle(selected)
    return selected


def mine_onpolicy_pairs(
    adapter_path: str | Path,
    input_files: list[str | Path],
    output_file: str | Path,
    base_model: str = DEFAULT_BASE_MODEL,
    max_samples: int = 500,
    num_rollouts: int = 2,
    max_new_tokens: int = 1536,
    batch_size: int = 8,
    min_pixels: int = 256 * 32 * 32,
    max_pixels: int = 1024 * 32 * 32,
    p1_ratio: float | None = 0.70,
    diversify_user_prompts: bool = False,
    check_no_leak_against: list[str | Path] | None = None,
    drop_suspect_labels: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate greedy + sampled rollouts on non-val training docs and harvest hard mistakes as DPO pairs."""
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    rng = random.Random(seed)
    raw_rows: list[dict[str, Any]] = []
    for p in input_files:
        fp = Path(p)
        if fp.exists():
            with fp.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        raw_rows.append(json.loads(line))
    n_null_dropped = 0
    if drop_suspect_labels:
        kept = [r for r in raw_rows if not has_null_on_printed_field(r)]
        n_null_dropped = len(raw_rows) - len(kept)
        raw_rows = kept
    rows = _select_stratified_rows(raw_rows, max_samples=max_samples, p1_ratio=p1_ratio, rng=rng)
    if check_no_leak_against:
        assert_no_leakage(rows, check_no_leak_against)

    proc_src = str(adapter_path) if (Path(adapter_path) / "preprocessor_config.json").exists() else base_model
    processor = AutoProcessor.from_pretrained(proc_src, min_pixels=min_pixels, max_pixels=max_pixels)
    tok = getattr(processor, "tokenizer", None)
    if tok is not None:
        tok.padding_side = "left"
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    base = AutoModelForImageTextToText.from_pretrained(
        base_model,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model = PeftModel.from_pretrained(base, str(adapter_path))
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    model.eval()

    cfg = build_submission_config(base_model=base_model, use_micro_think=False, unified_prompt=True)
    mined: list[dict[str, Any]] = []
    n_passes = max(1, int(num_rollouts) + 1)
    bsz = max(1, int(batch_size))
    t0 = time.time()
    scanned = 0
    suspect_ids: list[str] = []

    def _is_suspect(row: dict[str, Any], cands: list[tuple[float, float, str]], gt: dict[str, Any]) -> bool:
        if not (drop_suspect_labels and is_real_photo_row(row)):
            return False
        if rollouts_contradict_label([c[2] for c in cands], gt):
            suspect_ids.append(str(row["sample_id"]))
            return True
        return False

    def _make_messages(row: dict[str, Any]) -> list[dict[str, Any]]:
        if diversify_user_prompts:
            return build_diversified_web_messages(
                row,
                rng=rng,
                append_json_suffix_prob=0.3,
                include_image_obj=False,
                use_micro_think=False,
            )
        return build_messages(row, config=cfg, include_image_obj=False)

    def _mine_single(row: dict[str, Any]) -> dict[str, Any] | None:
        with Image.open(row["image_path"]) as im:
            img = im.convert("RGB")
        msgs = _make_messages(row)
        prompt_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt_text], images=[img], return_tensors="pt").to(model.device)
        gt_dict = json.loads(row["ground_truth_json"])
        gt_compact = json.dumps(gt_dict, ensure_ascii=False, separators=(",", ":"))
        candidates: list[tuple[float, float, str]] = []
        with torch.inference_mode():
            for r_i in range(n_passes):
                gen_kw = {"do_sample": False} if r_i == 0 else {"do_sample": True, "temperature": 0.7, "top_p": 0.95}
                out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, **gen_kw)
                txt = processor.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                candidates.append(_score_rollout_text(txt, row, gt_dict))
        if _is_suspect(row, candidates, gt_dict):
            return None
        candidates.sort(key=lambda x: (x[1], x[0]))
        worst_sc, _, worst_txt = candidates[0]
        if worst_sc < 0.96 and worst_txt and worst_txt != gt_compact:
            return {
                "sample_id": row["sample_id"],
                "task": row["task"],
                "image_path": row["image_path"],
                "prompt": msgs,
                "chosen": gt_compact,
                "rejected": worst_txt,
                "rejected_score": round(float(worst_sc), 4),
                "pair_type": "negative_sample" if not gt_dict else "onpolicy_mistake",
            }
        return None

    for idxs in bucket_indices_by_task(rows, bsz):
        if len(idxs) == 1:
            res = _mine_single(rows[idxs[0]])
            if res is not None:
                mined.append(res)
            scanned += 1
        else:
            batch_rows = [rows[i] for i in idxs]
            batch_msgs = [_make_messages(r) for r in batch_rows]
            batch_prompts = [
                processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_msgs
            ]
            batch_imgs: list[Image.Image] = []
            for r in batch_rows:
                with Image.open(r["image_path"]) as im:
                    batch_imgs.append(im.convert("RGB"))
            batch_gts = [json.loads(r["ground_truth_json"]) for r in batch_rows]
            batch_gt_compacts = [json.dumps(g, ensure_ascii=False, separators=(",", ":")) for g in batch_gts]

            try:
                inputs = processor(
                    text=batch_prompts,
                    images=batch_imgs,
                    padding=True,
                    return_tensors="pt",
                ).to(model.device)
                input_len = int(inputs["input_ids"].shape[1])
                per_row_cands: list[list[tuple[float, float, str]]] = [[] for _ in batch_rows]
                with torch.inference_mode():
                    # One greedy pass, then every sampled rollout in a single wider batch.
                    passes: list[tuple[int, dict[str, Any]]] = [(1, {"do_sample": False})]
                    if n_passes > 1:
                        passes.append((n_passes - 1, {"do_sample": True, "temperature": 0.7, "top_p": 0.95}))
                    for n_seq, gen_kw in passes:
                        out_ids = model.generate(
                            **inputs, max_new_tokens=max_new_tokens, num_return_sequences=n_seq, **gen_kw
                        )
                        for j, seq in enumerate(out_ids):
                            k = j // n_seq
                            txt = processor.decode(seq[input_len:], skip_special_tokens=True).strip()
                            per_row_cands[k].append(_score_rollout_text(txt, batch_rows[k], batch_gts[k]))
                for k, row in enumerate(batch_rows):
                    cands = per_row_cands[k]
                    if _is_suspect(row, cands, batch_gts[k]):
                        continue
                    cands.sort(key=lambda x: (x[1], x[0]))
                    worst_sc, _, worst_txt = cands[0]
                    if worst_sc < 0.96 and worst_txt and worst_txt != batch_gt_compacts[k]:
                        mined.append(
                            {
                                "sample_id": row["sample_id"],
                                "task": row["task"],
                                "image_path": row["image_path"],
                                "prompt": batch_msgs[k],
                                "chosen": batch_gt_compacts[k],
                                "rejected": worst_txt,
                                "rejected_score": round(float(worst_sc), 4),
                                "pair_type": "negative_sample" if not batch_gts[k] else "onpolicy_mistake",
                            }
                        )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                for row in batch_rows:
                    res = _mine_single(row)
                    if res is not None:
                        mined.append(res)
            scanned += len(batch_rows)

        if scanned % 40 < len(idxs) or scanned == len(rows):
            elapsed = max(1e-3, time.time() - t0)
            print(
                f"[mine_onpolicy_dpo] {scanned}/{len(rows)} scanned | mined={len(mined)} | {scanned / elapsed:.2f} samples/s",
                flush=True,
            )

    out_p = Path(output_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for item in mined:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = {
        "scanned": len(rows),
        "mined": len(mined),
        "by_task": dict(Counter(item["task"] for item in mined)),
        "by_pair_type": dict(Counter(item["pair_type"] for item in mined)),
        "avg_rejected_score": round(sum(float(item["rejected_score"]) for item in mined) / len(mined), 4)
        if mined
        else 0.0,
        "mined_real_photo": sum(is_real_photo_row(r) for r in rows if r["sample_id"] in {m["sample_id"] for m in mined}),
        "dropped_null_label_rows": n_null_dropped,
        "dropped_suspect_rows": len(set(suspect_ids)),
        "output_file": out_p.as_posix(),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Mine on-policy mistakes for NLL-anchored DPO.")
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--max-samples", type=int, default=450)
    ap.add_argument("--num-rollouts", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--p1-ratio", type=float, default=0.70)
    ap.add_argument("--diversify-user-prompts", action="store_true")
    ap.add_argument("--check-no-leak-against", nargs="*", default=None)
    ap.add_argument("--drop-suspect-labels", action="store_true", help="Skip real-photo rows whose label looks wrong.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    mine_onpolicy_pairs(
        adapter_path=args.adapter_path,
        input_files=args.inputs,
        output_file=args.output,
        base_model=args.base_model,
        max_samples=args.max_samples,
        num_rollouts=args.num_rollouts,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        p1_ratio=args.p1_ratio,
        diversify_user_prompts=args.diversify_user_prompts,
        check_no_leak_against=args.check_no_leak_against,
        drop_suspect_labels=args.drop_suspect_labels,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
