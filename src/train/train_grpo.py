"""Stage-2 Dr. GRPO / RLVR trainer using BTC's official scorer as verifiable reward."""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from typing import Any

from src.config.prompts import DEFAULT_BASE_MODEL, build_messages, build_submission_config
from src.eval.scorer import compute_btc_reward


def _load_raw_for_grpo(path: str | Path, config: dict[str, Any]) -> Any:
    from datasets import Dataset
    from datasets import Image as HfImage

    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            msgs = build_messages(r, config=config, include_image_obj=False)
            # Store all message contents as uniform strings for PyArrow Dataset.from_list;
            # TRL GRPOTrainer's prepare_multimodal_messages automatically injects the PIL image block.
            str_msgs = []
            for m in msgs:
                if isinstance(m.get("content"), list):
                    txt_parts = [str(c.get("text", "")) for c in m["content"] if c.get("type") == "text"]
                    str_msgs.append({"role": m["role"], "content": "\n".join(p for p in txt_parts if p)})
                else:
                    str_msgs.append({"role": m["role"], "content": str(m.get("content", ""))})
            rows.append(
                {
                    "prompt": str_msgs,
                    "image": r["image_path"],
                    "ground_truth_json": r["ground_truth_json"],
                    "task": r["task"],
                }
            )
    ds = Dataset.from_list(rows)
    if "image" in ds.column_names:
        ds = ds.cast_column("image", HfImage())
    return ds


def btc_verifiable_reward_fn(
    completions: list[Any],
    ground_truth_json: list[str],
    task: list[str],
    **kwargs: Any,
) -> list[float]:
    """TRL GRPOTrainer-compatible verifiable reward powered by BTC's official scorer."""
    rewards: list[float] = []
    for comp, gt_str, t in zip(completions, ground_truth_json, task):
        if isinstance(comp, list) and comp:
            raw_text = str(comp[0].get("content", ""))
        else:
            raw_text = str(comp)
        gt_dict = json.loads(gt_str)
        rewards.append(compute_btc_reward(raw_text, gt_dict, t))
    return rewards


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2 Dr. GRPO RLVR fine-tuning for Qwen3-VL-2B.")
    parser.add_argument("--raw-file", type=str, required=True, help="Hard samples JSONL (e.g., L2/L3/L4 + negative).")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-path", type=str, required=True, help="Starting SFT LoRA adapter.")
    parser.add_argument("--output-dir", type=str, default="outputs/qwen3_vl_2b_grpo")
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=1536)
    parser.add_argument("--min-pixels", type=int, default=256 * 32 * 32)
    parser.add_argument("--max-pixels", type=int, default=1024 * 32 * 32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--no-micro-think", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from trl import GRPOConfig, GRPOTrainer

    sub_cfg = build_submission_config(base_model=args.base_model, use_micro_think=not args.no_micro_think)
    dataset = _load_raw_for_grpo(args.raw_file, sub_cfg)

    processor = AutoProcessor.from_pretrained(
        args.base_model, min_pixels=args.min_pixels, max_pixels=args.max_pixels
    )
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    base_model = AutoModelForImageTextToText.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if not args.no_gradient_checkpointing:
        base_model.config.use_cache = False
        base_model.gradient_checkpointing_enable()
        base_model.enable_input_require_grads()
    model = PeftModel.from_pretrained(base_model, args.adapter_path, is_trainable=True)

    grpo_sig = inspect.signature(GRPOConfig.__init__).parameters
    grpo_kwargs: dict[str, Any] = {
        "output_dir": args.output_dir,
        "learning_rate": args.lr,
        "num_generations": args.num_generations,
        "max_completion_length": args.max_completion_length,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "max_steps": args.max_steps,
        "logging_steps": 5,
        "save_steps": 50,
        "bf16": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "report_to": "none",
        "seed": args.seed,
    }
    # Enable Dr. GRPO length-bias removal if supported by installed TRL version
    if "loss_type" in grpo_sig:
        grpo_kwargs["loss_type"] = "dr_grpo"
    if "scale_rewards" in grpo_sig:
        grpo_kwargs["scale_rewards"] = False

    grpo_args = GRPOConfig(**grpo_kwargs)
    trainer = GRPOTrainer(
        model=model,
        processing_class=processor,
        reward_funcs=[btc_verifiable_reward_fn],
        args=grpo_args,
        train_dataset=dataset,
    )
    trainer.train()

    out_dir = Path(args.output_dir) / "adapter"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    print(f"Saved GRPO adapter to {out_dir}")


if __name__ == "__main__":
    main()
