"""Safe KL-Regularized NLL-Anchored DPO for Qwen3-VL-2B-Instruct LoRA."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from PIL import Image

from src.config.prompts import DEFAULT_BASE_MODEL

from .train_preference import _corrupt_image_for_mdpo, _load_jsonl, _sequence_avg_logp


def dpo_nll_loss(
    policy_chosen_lp: torch.Tensor,
    policy_rejected_lp: torch.Tensor,
    ref_chosen_lp: torch.Tensor | float,
    ref_rejected_lp: torch.Tensor | float,
    corrupt_chosen_lp: torch.Tensor | None = None,
    beta: float = 1.0,
    nll_weight: float = 1.0,
    mdpo_weight: float = 0.25,
) -> torch.Tensor:
    """Compute reference-anchored DPO loss + NLL(chosen) stability loss (+ optional mDPO visual anchor)."""
    ref_c = torch.as_tensor(ref_chosen_lp, device=policy_chosen_lp.device, dtype=policy_chosen_lp.dtype).detach()
    ref_r = torch.as_tensor(ref_rejected_lp, device=policy_rejected_lp.device, dtype=policy_rejected_lp.dtype).detach()
    pi_logratios = policy_chosen_lp - policy_rejected_lp
    ref_logratios = ref_c - ref_r
    dpo_term = -F.logsigmoid(float(beta) * (pi_logratios - ref_logratios))
    loss = dpo_term
    if nll_weight > 0.0:
        loss = loss + float(nll_weight) * (-policy_chosen_lp)
    if corrupt_chosen_lp is not None and mdpo_weight > 0.0:
        loss = loss + float(mdpo_weight) * (-F.logsigmoid(float(beta) * (policy_chosen_lp - corrupt_chosen_lp)))
    return loss


def train_dpo_nll(args: argparse.Namespace) -> dict[str, Any]:
    """Train LoRA adapter with precomputed reference log-probs + KL-regularized NLL-anchored DPO."""
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

    rng = random.Random(args.seed)
    pairs = _load_jsonl(args.pref_file)
    if args.max_pairs and len(pairs) > args.max_pairs:
        rng.shuffle(pairs)
        pairs = pairs[: args.max_pairs]

    proc_src = args.adapter_path if (Path(args.adapter_path) / "preprocessor_config.json").exists() else args.base_model
    processor = AutoProcessor.from_pretrained(proc_src, min_pixels=args.min_pixels, max_pixels=args.max_pixels)

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    base = AutoModelForImageTextToText.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model = PeftModel.from_pretrained(base, args.adapter_path, is_trainable=True)
    device = next(model.parameters()).device

    # 1. Precompute frozen reference log-probabilities under the initial SFT adapter (zero extra VRAM)
    model.eval()
    cached_pairs: list[dict[str, Any]] = []
    skipped = 0
    with torch.inference_mode():
        for p_idx, ex in enumerate(pairs, start=1):
            with Image.open(ex["image_path"]) as im:
                img = im.convert("RGB")
            msgs = ex["prompt"]
            rc = _sequence_avg_logp(model, processor, msgs, img, ex["chosen"], args.max_length, device)
            rr = _sequence_avg_logp(model, processor, msgs, img, ex["rejected"], args.max_length, device)
            if rc is None or rr is None:
                skipped += 1
                continue
            item = dict(ex)
            item["ref_chosen_lp"] = float(rc.item())
            item["ref_rejected_lp"] = float(rr.item())
            cached_pairs.append(item)
            if p_idx % 25 == 0 or p_idx == len(pairs):
                print(f"[dpo_nll] Precomputed ref logps: {p_idx}/{len(pairs)} (kept={len(cached_pairs)}, skipped={skipped})", flush=True)

    if not cached_pairs:
        raise RuntimeError("No valid preference pairs remained after max_length filtering.")

    if not args.no_gradient_checkpointing:
        base.config.use_cache = False
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()

    # 2. DPO + NLL training loop
    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.02,
        fused=torch.cuda.is_available(),
    )
    total_opt_steps = max(1, math.ceil(len(cached_pairs) * args.epochs / max(1, args.grad_accum)))
    warmup_steps = max(1, int(0.1 * total_opt_steps)) if total_opt_steps > 4 else 0
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    optimizer.zero_grad()
    pending_grads = 0
    step = 0
    loss_acc = 0.0
    total_steps_loss: list[float] = []

    for epoch in range(args.epochs):
        rng.shuffle(cached_pairs)
        for idx, ex in enumerate(cached_pairs):
            with Image.open(ex["image_path"]) as im:
                img = im.convert("RGB")
            msgs = ex["prompt"]

            pi_c = _sequence_avg_logp(model, processor, msgs, img, ex["chosen"], args.max_length, device)
            pi_r = _sequence_avg_logp(model, processor, msgs, img, ex["rejected"], args.max_length, device)
            if pi_c is None or pi_r is None:
                continue

            corrupt_c = None
            if (not args.no_mdpo) and ex.get("pair_type") != "negative_sample":
                corrupt_img = _corrupt_image_for_mdpo(img, rng)
                corrupt_c = _sequence_avg_logp(model, processor, msgs, corrupt_img, ex["chosen"], args.max_length, device)

            loss = dpo_nll_loss(
                policy_chosen_lp=pi_c,
                policy_rejected_lp=pi_r,
                ref_chosen_lp=ex["ref_chosen_lp"],
                ref_rejected_lp=ex["ref_rejected_lp"],
                corrupt_chosen_lp=corrupt_c,
                beta=args.beta,
                nll_weight=args.nll_weight,
                mdpo_weight=args.mdpo_weight,
            ) / args.grad_accum
            loss.backward()
            val_loss = float(loss.item()) * args.grad_accum
            loss_acc += val_loss
            pending_grads += 1

            if pending_grads >= args.grad_accum or ((idx + 1) == len(cached_pairs) and pending_grads > 0):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                pending_grads = 0
                step += 1
                if step % 10 == 0:
                    avg_l = loss_acc / 10.0
                    total_steps_loss.append(avg_l)
                    print(f"[dpo_nll] Epoch {epoch+1} | Step {step}/{total_opt_steps} | avg_loss={avg_l:.4f}", flush=True)
                    loss_acc = 0.0

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    metrics = {
        "pairs_used": len(cached_pairs),
        "pairs_skipped": skipped,
        "opt_steps": step,
        "final_avg_loss": total_steps_loss[-1] if total_steps_loss else loss_acc,
        "beta": args.beta,
        "nll_weight": args.nll_weight,
        "lr": args.lr,
    }
    (out_dir / "dpo_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved NLL-anchored DPO adapter to {out_dir}")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Safe KL-regularized NLL-anchored DPO trainer.")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--pref-file", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-pairs", type=int, default=800)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--min-pixels", type=int, default=256 * 32 * 32)
    ap.add_argument("--max-pixels", type=int, default=1024 * 32 * 32)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--nll-weight", type=float, default=1.0)
    ap.add_argument("--mdpo-weight", type=float, default=0.25)
    ap.add_argument("--no-mdpo", action="store_true")
    ap.add_argument("--no-gradient-checkpointing", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    train_dpo_nll(args)


if __name__ == "__main__":
    main()
