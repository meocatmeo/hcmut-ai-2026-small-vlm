"""Competition SFT trainer for Qwen3-VL-2B-Instruct (DFT + Critical-Token Loss + LoRA+ + NEFTune)."""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from PIL import Image
from transformers import Trainer, TrainingArguments

from src.config.prompts import DEFAULT_BASE_MODEL, build_submission_config

from .lora_plus import create_lora_plus_param_groups
from .losses import (
    compute_critical_token_weights,
    dft_weighted_ce_loss,
    dft_weighted_ce_loss_from_active,
    paired_kl_distill_loss,
)


def _load_sft_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _find_last_subsequence(seq: list[int], sub: list[int]) -> int:
    if not sub or len(seq) < len(sub):
        return -1
    for i in range(len(seq) - len(sub), -1, -1):
        if seq[i : i + len(sub)] == sub:
            return i
    return -1


class VisionResponseOnlyCollator:
    """Multimodal collator that preserves high-res OCR sharpness and masks prompt/image tokens."""

    def __init__(
        self,
        processor: Any,
        max_length: int = 4096,
        response_marker: str = "<|im_start|>assistant\n",
        use_critical_weights: bool = True,
        key_weight: float = 2.5,
        critical_weight: float = 3.0,
        short_val_weight: float | None = None,
        enable_clean_pairs: bool = False,
    ) -> None:
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.max_length = max_length
        self.use_critical_weights = use_critical_weights
        self.key_weight = float(key_weight)
        self.critical_weight = float(critical_weight)
        self.short_val_weight = float(short_val_weight) if short_val_weight is not None else None
        self.enable_clean_pairs = bool(enable_clean_pairs)
        self.response_marker_ids: list[int] = self.tokenizer.encode(
            response_marker, add_special_tokens=False
        )
        self._verified_first_batch = False
        self._warned_oversized = False

    def _mask_labels(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        for i in range(input_ids.size(0)):
            non_pad_len = int(attention_mask[i].sum().item())
            if self.max_length > 0 and non_pad_len > self.max_length:
                labels[i, :] = -100
                if not self._warned_oversized:
                    print(
                        f"[WARN] Sample length {non_pad_len} > max_length={self.max_length}; "
                        "masking labels cleanly without truncating visual tokens."
                    )
                    self._warned_oversized = True
                continue
            ids_list = input_ids[i].tolist()
            pos = _find_last_subsequence(ids_list, self.response_marker_ids)
            if pos != -1:
                labels[i, : pos + len(self.response_marker_ids)] = -100
            else:
                labels[i, :] = -100
        return labels

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        texts: list[str] = []
        images: list[Image.Image] = []
        tasks: list[str] = []
        clean_texts: list[str] = []
        clean_images: list[Image.Image] = []
        clean_cand_indices: list[int] = []

        for idx, ex in enumerate(features):
            msgs = ex["messages"]
            # Ensure image entry inside user content does not hold stale string paths for apply_chat_template
            clean_msgs = []
            for m in msgs:
                if isinstance(m.get("content"), list):
                    new_c = []
                    for c in m["content"]:
                        if c.get("type") == "image":
                            new_c.append({"type": "image"})
                        else:
                            new_c.append(c)
                    clean_msgs.append({"role": m["role"], "content": new_c})
                else:
                    clean_msgs.append(m)

            text = self.processor.apply_chat_template(
                clean_msgs,
                tokenize=False,
                add_generation_prompt=False,
            )
            texts.append(text)

            img_path = ex["images"][0] if isinstance(ex.get("images"), list) else ex.get("image")
            if isinstance(img_path, Image.Image):
                images.append(img_path.convert("RGB"))
            else:
                with Image.open(str(img_path)) as im:
                    images.append(im.convert("RGB"))
            if ex.get("resize_to"):  # small-image rows: shrink the student input, never the clean teacher image
                images[-1] = images[-1].resize(tuple(ex["resize_to"]), Image.Resampling.LANCZOS)
            tasks.append(str(ex.get("task", "part1_schema_guided")))

            if self.enable_clean_pairs and ex.get("clean_images"):
                c_ref = ex["clean_images"][0]
                if isinstance(c_ref, Image.Image):
                    clean_images.append(c_ref.convert("RGB"))
                    clean_texts.append(text)
                    clean_cand_indices.append(idx)
                elif Path(str(c_ref)).exists():
                    with Image.open(str(c_ref)) as cim:
                        clean_images.append(cim.convert("RGB"))
                    clean_texts.append(text)
                    clean_cand_indices.append(idx)

        # Never pass truncation=True to Qwen3VLProcessor (truncating <|image_pad|> tokens crashes forward())
        batch = self.processor(
            text=texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = self._mask_labels(input_ids, attention_mask)

        if not self._verified_first_batch:
            active_count = int((labels != -100).sum().item())
            assert active_count > 0, (
                "VisionResponseOnlyCollator masked ALL tokens to -100 on first batch! "
                "Check response_marker vs chat_template or increase max_length."
            )
            self._verified_first_batch = True

        batch["labels"] = labels
        batch["task_types"] = tasks
        if self.use_critical_weights:
            batch["token_weights"] = compute_critical_token_weights(
                input_ids=input_ids,
                labels=labels,
                tokenizer=self.tokenizer,
                task_types=tasks,
                key_w=self.key_weight,
                critical_w=self.critical_weight,
                short_val_w=self.short_val_weight,
            )

        if self.enable_clean_pairs and clean_images:
            c_batch = self.processor(
                text=clean_texts,
                images=clean_images,
                padding=True,
                return_tensors="pt",
            )
            c_labels = self._mask_labels(c_batch["input_ids"], c_batch["attention_mask"])
            # Keep only pairs whose active assistant token count matches the dirty row cleanly
            keep_c: list[int] = []
            keep_b: list[int] = []
            for k, b_idx in enumerate(clean_cand_indices):
                n_dirty = int((labels[b_idx, 1:] != -100).sum().item())
                n_clean = int((c_labels[k, 1:] != -100).sum().item())
                if n_dirty > 0 and n_dirty == n_clean:
                    keep_c.append(k)
                    keep_b.append(b_idx)
            if keep_c:
                c_batch["labels"] = c_labels
                batch["clean_batch"] = dict(c_batch)
                batch["clean_pair_indices"] = torch.tensor(keep_b, dtype=torch.long)
                batch["clean_sub_indices"] = torch.tensor(keep_c, dtype=torch.long)
        return batch


class ChampionSFTTrainer(Trainer):
    """Custom Trainer applying DFT + Critical-Token Weighted Loss + LoRA+ optimizer + Paired Clean->Dirty KL."""

    def __init__(
        self,
        *args: Any,
        processing_tokenizer: Any = None,
        use_dft: bool = True,
        use_critical_weights: bool = True,
        lora_plus_ratio: float = 16.0,
        clean_distill_weight: float = 0.0,
        clean_distill_temp: float = 1.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.processing_tokenizer = processing_tokenizer
        self.use_dft = use_dft
        self.use_critical_weights = use_critical_weights
        self.lora_plus_ratio = lora_plus_ratio
        self.clean_distill_weight = float(clean_distill_weight)
        self.clean_distill_temp = float(clean_distill_temp)

    def create_optimizer(self) -> torch.optim.Optimizer:
        if self.optimizer is None:
            groups = create_lora_plus_param_groups(
                self.model,
                lr=self.args.learning_rate,
                lr_ratio=self.lora_plus_ratio,
                weight_decay=self.args.weight_decay,
            )
            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
            self.optimizer = optimizer_cls(groups, **optimizer_kwargs)
        return self.optimizer

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        task_types = inputs.pop("task_types", None)
        token_weights = inputs.pop("token_weights", None)
        clean_batch = inputs.pop("clean_batch", None)
        clean_pair_indices = inputs.pop("clean_pair_indices", None)
        clean_sub_indices = inputs.pop("clean_sub_indices", None)
        labels = inputs.get("labels")
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}

        inner = model.get_base_model() if hasattr(model, "get_base_model") else model
        if not return_outputs and labels is not None and hasattr(inner, "model") and hasattr(inner, "lm_head"):
            backbone_outputs = inner.model(**model_inputs)
            hidden_states = backbone_outputs[0]
            shift_hidden = hidden_states[..., :-1, :]
            shift_labels = labels[..., 1:]
            active_mask = shift_labels != -100
            if not torch.any(active_mask):
                return hidden_states.sum() * 0.0

            if self.use_critical_weights and token_weights is None and self.processing_tokenizer is not None:
                token_weights = compute_critical_token_weights(
                    input_ids=inputs["input_ids"],
                    labels=labels,
                    tokenizer=self.processing_tokenizer,
                    task_types=task_types,
                )

            active_logits = inner.lm_head(shift_hidden[active_mask])
            active_weights = token_weights[..., 1:][active_mask] if token_weights is not None else None
            loss = dft_weighted_ce_loss_from_active(
                active_logits=active_logits,
                active_labels=shift_labels[active_mask],
                active_weights=active_weights,
                use_dft=self.use_dft,
            )

            if (
                self.clean_distill_weight > 0.0
                and model.training
                and clean_batch is not None
                and clean_pair_indices is not None
                and clean_sub_indices is not None
                and clean_pair_indices.numel() > 0
            ):
                dev = active_logits.device
                c_inputs = {
                    k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
                    for k, v in clean_batch.items()
                    if k != "labels"
                }
                c_labels = clean_batch["labels"].to(dev)
                c_sub = clean_sub_indices.to(dev)
                p_idx = clean_pair_indices.to(dev)

                with torch.no_grad():
                    c_backbone = inner.model(**c_inputs)
                    c_shift_h = c_backbone[0][c_sub][..., :-1, :]
                    c_mask = c_labels[c_sub][..., 1:] != -100
                    teacher_paired_logits = inner.lm_head(c_shift_h[c_mask])

                paired_row_flag = torch.zeros_like(active_mask)
                paired_row_flag[p_idx] = True
                student_paired_logits = active_logits[paired_row_flag[active_mask]]
                if student_paired_logits.shape == teacher_paired_logits.shape and student_paired_logits.numel() > 0:
                    loss = loss + self.clean_distill_weight * paired_kl_distill_loss(
                        student_active_logits=student_paired_logits,
                        teacher_active_logits=teacher_paired_logits,
                        temperature=self.clean_distill_temp,
                    )

            return loss

        outputs = model(**model_inputs)
        logits = outputs.logits

        if self.use_critical_weights and token_weights is None and labels is not None and self.processing_tokenizer is not None:
            token_weights = compute_critical_token_weights(
                input_ids=inputs["input_ids"],
                labels=labels,
                tokenizer=self.processing_tokenizer,
                task_types=task_types,
            )

        loss = dft_weighted_ce_loss(
            logits=logits,
            labels=labels,
            token_weights=token_weights,
            use_dft=self.use_dft,
        )
        return (loss, outputs) if return_outputs else loss


def _load_model_and_processor(args: argparse.Namespace) -> tuple[Any, Any]:
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    if args.backend == "unsloth":
        from unsloth import FastVisionModel  # type: ignore

        model, tokenizer = FastVisionModel.from_pretrained(
            args.base_model,
            load_in_4bit=args.load_in_4bit,
            use_gradient_checkpointing="unsloth",
        )
        model = FastVisionModel.get_peft_model(
            model,
            finetune_vision_layers=args.finetune_vision_layers,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            use_dora=False,
            random_state=args.seed,
        )
        FastVisionModel.for_training(model)
        return model, tokenizer

    # Pure HuggingFace Transformers + PEFT bf16 LoRA (recommended for vLLM alignment)
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    resume_adapter = getattr(args, "resume_adapter", None)
    proc_src = (
        resume_adapter
        if resume_adapter and (Path(resume_adapter) / "preprocessor_config.json").exists()
        else args.base_model
    )
    processor = AutoProcessor.from_pretrained(
        proc_src,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        device_map=None,
    )
    if not args.no_gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    # Freeze vision tower unless explicitly requested for Finals merged 16-bit training
    if not args.finetune_vision_layers:
        for name, p in model.named_parameters():
            if "visual" in name or "vision" in name:
                p.requires_grad = False

    if resume_adapter:
        rcfg_path = Path(resume_adapter) / "adapter_config.json"
        rcfg = json.loads(rcfg_path.read_text(encoding="utf-8")) if rcfg_path.exists() else {}
        if args.finetune_vision_layers and "qkv" not in (rcfg.get("target_modules") or []):
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            lora_cfg = LoraConfig(
                r=int(rcfg.get("r", args.lora_r)),
                lora_alpha=int(rcfg.get("lora_alpha", args.lora_alpha)),
                lora_dropout=float(rcfg.get("lora_dropout", args.lora_dropout)),
                target_modules=target_modules + ["qkv", "proj", "linear_fc1", "linear_fc2"],
                bias="none",
                use_dora=False,
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_cfg)
            st_path = Path(resume_adapter) / "adapter_model.safetensors"
            if st_path.exists():
                set_peft_model_state_dict(model, load_file(str(st_path)))
            print("[INFO] Expanded resumed LLM LoRA with trainable Vision+Merger LoRA (qkv/proj/linear_fc1/linear_fc2).")
            model.print_trainable_parameters()
            return model, processor

        model = PeftModel.from_pretrained(model, resume_adapter, is_trainable=True)
        model.print_trainable_parameters()
        return model, processor

    # Use explicit list of module names for vLLM --enable-lora compatibility.
    # Verified in Qwen3VLForConditionalGeneration: vision blocks use qkv/proj/linear_fc1/linear_fc2,
    # whereas LLM blocks use q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj.
    if args.finetune_vision_layers:
        lora_target = target_modules + ["qkv", "proj", "linear_fc1", "linear_fc2"]
    else:
        lora_target = target_modules

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=lora_target,
        bias="none",
        use_dora=False,  # Strictly forbidden for vLLM --enable-lora compatibility
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model, processor


def _filter_oversized_samples(
    rows: list[dict[str, Any]],
    processor: Any,
    max_length: int,
    split_name: str,
) -> list[dict[str, Any]]:
    if max_length <= 0:
        return rows
    tok = getattr(processor, "tokenizer", processor)
    max_text_toks = max(512, max_length - 1024)
    kept: list[dict[str, Any]] = []
    for ex in rows:
        clean_msgs = []
        for m in ex["messages"]:
            if isinstance(m.get("content"), list):
                clean_msgs.append(
                    {
                        "role": m["role"],
                        "content": [
                            {"type": "image"} if c.get("type") == "image" else c
                            for c in m["content"]
                        ],
                    }
                )
            else:
                clean_msgs.append(m)
        txt = processor.apply_chat_template(clean_msgs, tokenize=False, add_generation_prompt=False)
        if len(tok.encode(txt, add_special_tokens=False)) <= max_text_toks:
            kept.append(ex)
    dropped = len(rows) - len(kept)
    if dropped > 0:
        print(f"[INFO] Filtered {dropped} oversized {split_name} samples (text tokens > {max_text_toks})")
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Qwen3-VL-2B-Instruct with DFT + Critical-Token Loss + LoRA+.")
    parser.add_argument("--train-file", type=str, required=True, help="Path to train_sft.jsonl")
    parser.add_argument("--eval-file", type=str, default=None, help="Optional held-out val SFT JSONL for best-checkpoint selection.")
    parser.add_argument("--output-dir", type=str, default="outputs/qwen3_vl_2b_sft")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument(
        "--resume-adapter",
        type=str,
        default=None,
        help="Optional existing LoRA adapter directory to continue fine-tuning from.",
    )
    parser.add_argument("--backend", choices=["hf", "unsloth"], default="hf")
    parser.add_argument("--load-in-4bit", action="store_true", help="Only used with --backend unsloth on 16GB T4.")
    parser.add_argument(
        "--finetune-vision-layers",
        action="store_true",
        help="WARNING: only enable for Finals merged 16-bit! Keep OFF for Chung khao vLLM --enable-lora.",
    )
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-plus-ratio", type=float, default=4.0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--min-pixels", type=int, default=256 * 32 * 32)
    parser.add_argument("--max-pixels", type=int, default=1024 * 32 * 32)
    parser.add_argument("--neftune-noise-alpha", type=float, default=5.0)
    parser.add_argument("--no-dft", action="store_true")
    parser.add_argument("--no-critical-weights", action="store_true")
    parser.add_argument("--no-micro-think", action="store_true")
    parser.add_argument("--unified-prompt", action="store_true")
    parser.add_argument("--key-weight", type=float, default=2.5)
    parser.add_argument("--critical-weight", type=float, default=3.0)
    parser.add_argument("--short-val-weight", type=float, default=None)
    parser.add_argument("--clean-distill-weight", type=float, default=0.0)
    parser.add_argument("--clean-distill-temp", type=float, default=1.5)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--num-workers", type=int, default=8 if os.name != "nt" else 0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.finetune_vision_layers:
        print(
            "[WARNING] --finetune-vision-layers is ON. Do NOT submit unmerged vision LoRA to vLLM --enable-lora "
            "unless verified; merge 16-bit for Finals instead."
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_data = _load_sft_jsonl(args.train_file)
    eval_data = _load_sft_jsonl(args.eval_file) if args.eval_file and Path(args.eval_file).exists() else None

    model, processor = _load_model_and_processor(args)
    train_data = _filter_oversized_samples(train_data, processor, args.max_length, "train")
    if eval_data is not None:
        eval_data = _filter_oversized_samples(eval_data, processor, args.max_length, "eval")
    tokenizer = getattr(processor, "tokenizer", processor)
    collator = VisionResponseOnlyCollator(
        processor=processor,
        max_length=args.max_length,
        use_critical_weights=not args.no_critical_weights,
        key_weight=args.key_weight,
        critical_weight=args.critical_weight,
        short_val_weight=args.short_val_weight,
        enable_clean_pairs=args.clean_distill_weight > 0.0,
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    has_eval = bool(eval_data)
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    warmup_kw = {"warmup_ratio": 0.05} if "warmup_ratio" in ta_params else {"warmup_steps": 0.05}
    effective_workers = min(args.num_workers, max(1, os.cpu_count() or 2)) if args.num_workers > 0 else 0
    dl_extra_kw: dict[str, Any] = {}
    if "dataloader_persistent_workers" in ta_params:
        dl_extra_kw["dataloader_persistent_workers"] = effective_workers > 0
    if "dataloader_prefetch_factor" in ta_params and effective_workers > 0:
        dl_extra_kw["dataloader_prefetch_factor"] = 2
    train_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        **warmup_kw,
        lr_scheduler_type="cosine",
        weight_decay=0.02,
        max_grad_norm=1.0,
        optim="adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch",
        logging_steps=10,
        eval_strategy="epoch" if has_eval else "no",
        prediction_loss_only=True,
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=has_eval,
        metric_for_best_model="eval_loss" if has_eval else None,
        greater_is_better=False if has_eval else None,
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
        remove_unused_columns=False,
        dataloader_num_workers=effective_workers,
        dataloader_pin_memory=torch.cuda.is_available(),
        **dl_extra_kw,
        neftune_noise_alpha=args.neftune_noise_alpha if args.neftune_noise_alpha > 0 else None,
        report_to="none",
        seed=args.seed,
    )

    trainer = ChampionSFTTrainer(
        model=model,
        args=train_args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        data_collator=collator,
        processing_tokenizer=tokenizer,
        use_dft=not args.no_dft,
        use_critical_weights=not args.no_critical_weights,
        lora_plus_ratio=args.lora_plus_ratio,
        clean_distill_weight=args.clean_distill_weight,
        clean_distill_temp=args.clean_distill_temp,
    )
    stats = trainer.train()

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))

    sub_cfg = build_submission_config(
        base_model=args.base_model,
        lora_path=str(adapter_dir),
        use_micro_think=not args.no_micro_think,
        max_tokens=2048,
        unified_prompt=args.unified_prompt,
    )
    (out_dir / "submission_config.json").write_text(
        json.dumps(sub_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "train_metrics.json").write_text(
        json.dumps(stats.metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved LoRA adapter to {adapter_dir} and submission_config.json to {out_dir}")


if __name__ == "__main__":
    main()
