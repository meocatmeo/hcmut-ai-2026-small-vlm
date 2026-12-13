"""Local / vLLM API / HF evaluator producing official BTC scores and ErrorAnalyzer reports."""

from __future__ import annotations

import argparse
import base64
import io
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from src.config.prompts import DEFAULT_BASE_MODEL, build_messages, build_submission_config
from src.eval.error_analyzer import analyze_errors, format_error_report
from src.eval.scorer import parse_model_output, score_part1_sample, score_part2_sample


def bucket_indices_by_task(samples: Sequence[Mapping[str, Any]], batch_size: int) -> list[list[int]]:
    """Batch indices by task, longest expected output first, so short answers never wait on one long table.

    Ground-truth length only schedules batches; it never reaches the model.
    """
    bsz = max(1, int(batch_size))
    by_task: dict[str, list[int]] = defaultdict(list)
    for idx, sample in enumerate(samples):
        by_task[str(sample.get("task", ""))].append(idx)
    batches: list[list[int]] = []
    for task_key in sorted(by_task):
        idxs = sorted(by_task[task_key], key=lambda i: -len(str(samples[i].get("ground_truth_json", ""))))
        for start in range(0, len(idxs), bsz):
            batches.append(idxs[start : start + bsz])
    return batches


def _load_eval_samples(dataset_arg: str) -> list[dict[str, Any]]:
    p = Path(dataset_arg)
    if p.exists():
        rows: list[dict[str, Any]] = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    from datasets import load_dataset

    ds = load_dataset(dataset_arg, split="train")
    return [dict(row) for row in ds]


def _encode_image_data_url(img_or_path: Any) -> str:
    if isinstance(img_or_path, Image.Image):
        img = img_or_path.convert("RGB")
    else:
        with Image.open(str(img_or_path)) as im:
            img = im.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _infer_vllm_api(
    samples: list[dict[str, Any]],
    sub_cfg: dict[str, Any],
    api_base: str,
    model_name: str,
) -> list[str]:
    import urllib.request

    outputs: list[str] = []
    endpoint = api_base.rstrip("/") + "/chat/completions"
    sp = sub_cfg["sampling_params"]
    total = len(samples)

    for idx, s in enumerate(samples, start=1):
        msgs = build_messages(s, config=sub_cfg, include_image_obj=False)
        img_obj = s.get("image") if s.get("image") is not None else s.get("image_path")
        data_url = _encode_image_data_url(img_obj)
        api_msgs = []
        for m in msgs:
            if m["role"] == "system":
                api_msgs.append({"role": "system", "content": m["content"]})
            else:
                parts = []
                for c in m["content"]:
                    if c["type"] == "image":
                        parts.append({"type": "image_url", "image_url": {"url": data_url}})
                    else:
                        parts.append({"type": "text", "text": c["text"]})
                api_msgs.append({"role": "user", "content": parts})

        body_obj: dict[str, Any] = {
            "model": model_name,
            "messages": api_msgs,
            "temperature": sp.get("temperature", 0.0),
            "top_p": sp.get("top_p", 1.0),
            "top_k": sp.get("top_k", -1),
            "repetition_penalty": sp.get("repetition_penalty", 1.0),
            "max_tokens": sp.get("max_tokens", 2048),
            "chat_template_kwargs": {"enable_thinking": bool(sp.get("enable_thinking", False))},
        }
        payload = json.dumps(body_obj).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        outputs.append(body["choices"][0]["message"]["content"])
        if idx % 10 == 0 or idx == total:
            print(f"[eval_local:vllm_api] {idx}/{total} done", flush=True)
    return outputs


def _infer_hf(
    samples: list[dict[str, Any]],
    sub_cfg: dict[str, Any],
    base_model: str,
    adapter_path: str | None,
    min_pixels: int = 256 * 32 * 32,
    max_pixels: int = 1024 * 32 * 32,
    eval_batch_size: int = 1,
) -> list[str]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    proc_src = base_model
    if adapter_path and (Path(adapter_path) / "preprocessor_config.json").exists():
        proc_src = adapter_path
    processor = AutoProcessor.from_pretrained(proc_src, min_pixels=min_pixels, max_pixels=max_pixels)
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    model = AutoModelForImageTextToText.from_pretrained(
        base_model,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        if hasattr(model, "merge_and_unload"):
            model = model.merge_and_unload()
    model.eval()

    max_new_tokens = int(sub_cfg["sampling_params"].get("max_tokens", 2048))
    total = len(samples)
    outputs: list[str] = [""] * total
    bsz = max(1, int(eval_batch_size))

    def _run_single(sample: dict[str, Any]) -> str:
        msgs = build_messages(sample, config=sub_cfg, include_image_obj=False)
        prompt_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        img_obj = sample.get("image") if sample.get("image") is not None else sample.get("image_path")
        if isinstance(img_obj, Image.Image):
            img = img_obj.convert("RGB")
        else:
            with Image.open(str(img_obj)) as im:
                img = im.convert("RGB")
        inputs = processor(text=[prompt_text], images=[img], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return processor.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    if bsz > 1 and total > 1:
        tok = getattr(processor, "tokenizer", None)
        if tok is not None:
            tok.padding_side = "left"
        done = 0
        for idxs in bucket_indices_by_task(samples, bsz):
            if len(idxs) == 1:
                outputs[idxs[0]] = _run_single(samples[idxs[0]])
                done += 1
            else:
                chunk_prompts: list[str] = []
                chunk_imgs: list[Image.Image] = []
                for orig_idx in idxs:
                    s = samples[orig_idx]
                    msgs = build_messages(s, config=sub_cfg, include_image_obj=False)
                    chunk_prompts.append(
                        processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    )
                    img_obj = s.get("image") if s.get("image") is not None else s.get("image_path")
                    if isinstance(img_obj, Image.Image):
                        chunk_imgs.append(img_obj.convert("RGB"))
                    else:
                        with Image.open(str(img_obj)) as im:
                            chunk_imgs.append(im.convert("RGB"))
                try:
                    inputs = processor(
                        text=chunk_prompts,
                        images=chunk_imgs,
                        padding=True,
                        return_tensors="pt",
                    ).to(model.device)
                    input_len = int(inputs["input_ids"].shape[1])
                    with torch.inference_mode():
                        out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
                    for k, orig_idx in enumerate(idxs):
                        outputs[orig_idx] = processor.decode(out_ids[k][input_len:], skip_special_tokens=True)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    for orig_idx in idxs:
                        outputs[orig_idx] = _run_single(samples[orig_idx])
                done += len(idxs)
            if done % 10 < len(idxs) or done == total:
                print(f"[eval_local:hf] {done}/{total} done", flush=True)
        return outputs

    for idx, s in enumerate(samples, start=1):
        outputs[idx - 1] = _run_single(s)
        if idx % 10 == 0 or idx == total:
            print(f"[eval_local:hf] {idx}/{total} done", flush=True)
    return outputs


def evaluate_dataset(
    dataset_arg: str,
    backend: str = "precomputed",
    predictions_file: str | None = None,
    submission_config_path: str | None = None,
    base_model: str = DEFAULT_BASE_MODEL,
    adapter_path: str | None = None,
    api_base: str = "http://localhost:8000/v1",
    vllm_model_name: str = "qwen3-vl-ocr",
    min_pixels: int = 256 * 32 * 32,
    max_pixels: int = 1024 * 32 * 32,
    eval_batch_size: int = 1,
    max_samples: int | None = None,
    report_out: str | None = None,
    records_out: str | None = None,
) -> dict[str, Any]:
    """Run evaluation & ErrorAnalyzer on dataset and return full diagnostic report."""
    samples = _load_eval_samples(dataset_arg)
    if max_samples is not None and max_samples > 0:
        samples = samples[:max_samples]
    if submission_config_path and Path(submission_config_path).exists():
        sub_cfg = json.loads(Path(submission_config_path).read_text(encoding="utf-8"))
    else:
        sub_cfg = build_submission_config(base_model=base_model, lora_path=adapter_path or "team/lora")

    if backend == "precomputed":
        pred_map: dict[str, str] = {}
        if predictions_file and Path(predictions_file).exists():
            with Path(predictions_file).open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        pred_map[str(obj["sample_id"])] = str(obj.get("raw_output", ""))
        raw_outputs = [pred_map.get(str(s["sample_id"]), s.get("raw_output", s["ground_truth_json"])) for s in samples]
    elif backend == "vllm_api":
        raw_outputs = _infer_vllm_api(samples, sub_cfg, api_base=api_base, model_name=vllm_model_name)
    elif backend == "hf":
        raw_outputs = _infer_hf(
            samples,
            sub_cfg,
            base_model=base_model,
            adapter_path=adapter_path,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            eval_batch_size=eval_batch_size,
        )
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    records: list[dict[str, Any]] = []
    for s, raw_out in zip(samples, raw_outputs):
        pred_dict, valid = parse_model_output(raw_out)
        gt_dict = json.loads(s["ground_truth_json"]) if isinstance(s["ground_truth_json"], str) else s["ground_truth_json"]
        metrics = (
            score_part1_sample(pred_dict, gt_dict)
            if s["task"] == "part1_schema_guided"
            else score_part2_sample(pred_dict, gt_dict)
        )
        records.append(
            {
                "sample_id": s["sample_id"],
                "task": s["task"],
                "domain": s.get("domain", ""),
                "difficulty": s.get("difficulty", ""),
                "challenges": s.get("challenges", []),
                "raw_output": raw_out,
                "pred_dict": pred_dict,
                "gt_dict": gt_dict,
                "valid_json": valid,
                "metrics": metrics,
            }
        )

    report = analyze_errors(records)
    if report_out:
        out_p = Path(report_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    rec_target = records_out
    if rec_target is None and report_out:
        out_p = Path(report_out)
        rec_target = str(out_p.with_name(f"{out_p.stem}.records.jsonl"))
    if rec_target:
        rec_p = Path(rec_target)
        rec_p.parent.mkdir(parents=True, exist_ok=True)
        with rec_p.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate model predictions with BTC official scorer.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="danny2507/HoiThiKyThuatAI2026_VLM_OCR_golden_samples",
        help="Local JSONL path or HuggingFace dataset ID.",
    )
    parser.add_argument("--backend", choices=["precomputed", "vllm_api", "hf"], default="precomputed")
    parser.add_argument("--predictions-file", type=str, default=None)
    parser.add_argument("--submission-config", type=str, default=None)
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--api-base", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--vllm-model-name", type=str, default="qwen3-vl-ocr")
    parser.add_argument("--min-pixels", type=int, default=256 * 32 * 32)
    parser.add_argument("--max-pixels", type=int, default=1024 * 32 * 32)
    parser.add_argument("--eval-batch-size", type=int, default=1, help="Batch size for HF backend generation.")
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap on samples to evaluate (<=0 means all).")
    parser.add_argument("--report-out", type=str, default=None)
    parser.add_argument("--records-out", type=str, default=None)
    args = parser.parse_args()

    report = evaluate_dataset(
        dataset_arg=args.dataset,
        backend=args.backend,
        predictions_file=args.predictions_file,
        submission_config_path=args.submission_config,
        base_model=args.base_model,
        adapter_path=args.adapter_path,
        api_base=args.api_base,
        vllm_model_name=args.vllm_model_name,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        eval_batch_size=args.eval_batch_size,
        max_samples=args.max_samples if args.max_samples > 0 else None,
        report_out=args.report_out,
        records_out=args.records_out,
    )
    print(format_error_report(report))


if __name__ == "__main__":
    main()
