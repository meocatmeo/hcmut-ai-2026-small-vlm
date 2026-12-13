"""Stage-2 SimPO + mDPO (Conditional Image Corruption Preference) & Rejection Sampling."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from src.config.prompts import DEFAULT_BASE_MODEL, build_messages, build_submission_config
from src.eval.scorer import compute_btc_reward


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _corrupt_image_for_mdpo(img: Image.Image, rng: random.Random) -> Image.Image:
    """Create a heavily degraded visual counterpart for mDPO conditional preference anchoring."""
    w, h = img.size
    small = img.convert("RGB").resize((max(24, w // 12), max(24, h // 12)), Image.Resampling.BILINEAR)
    return small.resize((w, h), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=12))


def _find_last_subsequence(seq: list[int], sub: list[int]) -> int:
    if not sub or len(seq) < len(sub):
        return -1
    for i in range(len(seq) - len(sub), -1, -1):
        if seq[i : i + len(sub)] == sub:
            return i
    return -1


def _sequence_avg_logp(
    model: torch.nn.Module,
    processor: Any,
    messages: list[dict[str, Any]],
    image: Image.Image,
    completion_text: str,
    max_length: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Compute length-normalized average log-probability log P(y | x, image) for SimPO/mDPO."""
    tokenizer = getattr(processor, "tokenizer", processor)
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    eos_tok = getattr(tokenizer, "eos_token", None) or ""
    full_text = prompt_text + completion_text + eos_tok

    # Never pass truncation=True to Qwen3VLProcessor (truncating <|image_pad|> tokens crashes forward())
    full_inputs = processor(
        text=[full_text],
        images=[image],
        return_tensors="pt",
    )
    if max_length > 0 and int(full_inputs["input_ids"].shape[1]) > max_length:
        return None

    marker_ids = getattr(tokenizer, "_resp_marker_ids", None)
    if marker_ids is None:
        marker_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        try:
            setattr(tokenizer, "_resp_marker_ids", marker_ids)
        except Exception:
            pass
    ids_list = full_inputs["input_ids"][0].tolist()
    pos = _find_last_subsequence(ids_list, marker_ids)
    if pos != -1:
        prompt_len = pos + len(marker_ids)
    else:
        prompt_inputs = processor(text=[prompt_text], images=[image], return_tensors="pt")
        prompt_len = int(prompt_inputs["input_ids"].shape[1])

    full_inputs = full_inputs.to(device)
    start_idx = max(0, prompt_len - 1)
    comp_labels = full_inputs["input_ids"][:, start_idx + 1 :]
    if comp_labels.numel() == 0:
        return torch.tensor(0.0, device=device, dtype=torch.float32)

    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(inner, "model") and hasattr(inner, "lm_head"):
        hidden_states = inner.model(**full_inputs)[0]
        comp_logits = inner.lm_head(hidden_states[:, start_idx:-1, :]).float()
    else:
        outputs = model(**full_inputs)
        comp_logits = outputs.logits[:, start_idx:-1, :].float()

    return -F.cross_entropy(
        comp_logits.reshape(-1, comp_logits.size(-1)),
        comp_labels.reshape(-1),
        reduction="none",
    ).mean()


def simpo_mdpo_loss(
    chosen_lp: torch.Tensor,
    rejected_lp: torch.Tensor,
    corrupt_chosen_lp: torch.Tensor | None = None,
    beta: float = 2.0,
    gamma_margin: float = 0.5,
    mdpo_weight: float = 0.5,
    nll_weight: float = 0.5,
) -> torch.Tensor:
    """Reference-free SimPO margin loss + mDPO image-conditional anchor + NLL stability anchor."""
    loss = -F.logsigmoid(beta * (chosen_lp - rejected_lp) - gamma_margin)
    if corrupt_chosen_lp is not None and mdpo_weight > 0:
        loss = loss + mdpo_weight * (-F.logsigmoid(beta * (chosen_lp - corrupt_chosen_lp)))
    if nll_weight > 0:
        loss = loss + nll_weight * (-chosen_lp)
    return loss


def mine_rejection_pairs(args: argparse.Namespace) -> None:
    """Run stochastic rollouts from SFT adapter, score with BTC scorer, and save hard pairs."""
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(
        args.base_model, min_pixels=args.min_pixels, max_pixels=args.max_pixels
    )
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    base = AutoModelForImageTextToText.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model = PeftModel.from_pretrained(base, args.adapter_path)
    model.eval()

    raw_rows = _load_jsonl(args.input_file)[: args.max_samples]
    sub_cfg = build_submission_config(base_model=args.base_model, use_micro_think=not args.no_micro_think)

    mined: list[dict[str, Any]] = []
    for row in raw_rows:
        with Image.open(row["image_path"]) as im:
            img = im.convert("RGB")
        msgs = build_messages(row, config=sub_cfg, include_image_obj=False)
        prompt_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt_text], images=[img], return_tensors="pt").to(model.device)
        gt_dict = json.loads(row["ground_truth_json"])

        cands: list[tuple[float, str]] = []
        with torch.inference_mode():
            for _ in range(args.num_rollouts):
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=0.65,
                    top_p=0.95,
                )
                txt = processor.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
                rew = compute_btc_reward(txt, gt_dict, row["task"])
                cands.append((rew, txt))

        cands.sort(key=lambda x: x[0], reverse=True)
        best_r, best_txt = cands[0]
        worst_r, worst_txt = cands[-1]
        # Prefer verified GT if even best rollout fell short
        chosen_txt = best_txt if best_r >= 0.99 else row["ground_truth_json"]
        if best_r - worst_r >= args.min_margin or worst_r < 0.8:
            mined.append(
                {
                    "sample_id": row["sample_id"],
                    "task": row["task"],
                    "image_path": row["image_path"],
                    "prompt": msgs,
                    "chosen": chosen_txt,
                    "rejected": worst_txt,
                    "pair_type": "rejection_sampled",
                }
            )

    out_p = Path(args.output_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for item in mined:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Mined {len(mined)} preference pairs -> {out_p}")


def train_preference(args: argparse.Namespace) -> None:
    """Fine-tune existing SFT LoRA adapter using reference-free SimPO + mDPO."""
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

    rng = random.Random(args.seed)
    pairs = _load_jsonl(args.pref_file)
    rng.shuffle(pairs)

    processor = AutoProcessor.from_pretrained(
        args.base_model, min_pixels=args.min_pixels, max_pixels=args.max_pixels
    )
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    base = AutoModelForImageTextToText.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if not args.no_gradient_checkpointing:
        base.config.use_cache = False
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()

    model = PeftModel.from_pretrained(base, args.adapter_path, is_trainable=True)
    model.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.02,
        fused=torch.cuda.is_available(),
    )
    total_opt_steps = max(1, math.ceil(len(pairs) * args.epochs / max(1, args.grad_accum)))
    warmup_steps = max(1, int(0.1 * total_opt_steps)) if total_opt_steps > 4 else 0
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)
    device = next(model.parameters()).device

    use_mdpo = not args.no_mdpo
    step = 0
    pending_grads = 0
    skipped = 0
    optimizer.zero_grad()
    total_loss = 0.0
    for epoch in range(args.epochs):
        for idx, ex in enumerate(pairs):
            with Image.open(ex["image_path"]) as im:
                img = im.convert("RGB")
            msgs = ex["prompt"]

            chosen_lp = _sequence_avg_logp(model, processor, msgs, img, ex["chosen"], args.max_length, device)
            if chosen_lp is None:
                skipped += 1
                continue
            rejected_lp = _sequence_avg_logp(model, processor, msgs, img, ex["rejected"], args.max_length, device)
            if rejected_lp is None:
                skipped += 1
                continue

            corrupt_lp = None
            if use_mdpo and ex.get("pair_type") != "negative_blur_hallucination":
                corrupt_img = _corrupt_image_for_mdpo(img, rng)
                corrupt_lp = _sequence_avg_logp(model, processor, msgs, corrupt_img, ex["chosen"], args.max_length, device)

            loss = simpo_mdpo_loss(
                chosen_lp=chosen_lp,
                rejected_lp=rejected_lp,
                corrupt_chosen_lp=corrupt_lp,
                beta=args.beta,
                gamma_margin=args.gamma,
                mdpo_weight=args.mdpo_weight,
                nll_weight=args.nll_weight,
            ) / args.grad_accum
            loss.backward()
            total_loss += float(loss.item()) * args.grad_accum
            pending_grads += 1

            if pending_grads >= args.grad_accum or ((idx + 1) == len(pairs) and pending_grads > 0):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                pending_grads = 0
                step += 1
                if step % 10 == 0:
                    print(f"Epoch {epoch+1} | Step {step} | avg_loss={total_loss / 10:.4f}")
                    total_loss = 0.0

    if skipped:
        print(f"[INFO] Skipped {skipped} preference samples exceeding max_length={args.max_length}.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    print(f"Saved SimPO+mDPO adapter to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2 SimPO + mDPO & Rejection Sampling for Qwen3-VL-2B.")
    parser.add_argument("--mode", choices=["mine_pairs", "train"], required=True)
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-path", type=str, required=True)
    parser.add_argument("--input-file", type=str, help="Raw JSONL for mine_pairs")
    parser.add_argument("--output-file", type=str, default="data/mined_pairs.jsonl")
    parser.add_argument("--pref-file", type=str, help="Preference JSONL for train")
    parser.add_argument("--output-dir", type=str, default="outputs/qwen3_vl_2b_simpo")
    parser.add_argument("--num-rollouts", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--min-margin", type=float, default=0.15)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--min-pixels", type=int, default=256 * 32 * 32)
    parser.add_argument("--max-pixels", type=int, default=1024 * 32 * 32)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--mdpo-weight", type=float, default=0.5)
    parser.add_argument("--nll-weight", type=float, default=0.5, help="NLL anchor on chosen to prevent Part 2 collapse.")
    parser.add_argument("--no-mdpo", action="store_true")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--no-micro-think", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "mine_pairs":
        mine_rejection_pairs(args)
    else:
        train_preference(args)


if __name__ == "__main__":
    main()
