"""LoRA+ optimizer parameter grouping (B matrix lr = lr_ratio * A matrix lr)."""

from __future__ import annotations

from typing import Any

import torch


def create_lora_plus_param_groups(
    model: torch.nn.Module,
    lr: float,
    lr_ratio: float = 16.0,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Split trainable parameters into LoRA-A (lr), LoRA-B (lr * lr_ratio), and other groups."""
    lora_a_decay: list[torch.nn.Parameter] = []
    lora_b_decay: list[torch.nn.Parameter] = []
    other_decay: list[torch.nn.Parameter] = []
    other_no_decay: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if "lora_b" in lname:
            lora_b_decay.append(param)
        elif "lora_a" in lname:
            lora_a_decay.append(param)
        elif param.ndim <= 1 or name.endswith(".bias") or "norm" in lname:
            other_no_decay.append(param)
        else:
            other_decay.append(param)

    groups: list[dict[str, Any]] = []
    if lora_a_decay:
        groups.append({"params": lora_a_decay, "lr": lr, "weight_decay": weight_decay, "name": "lora_A"})
    if lora_b_decay:
        groups.append({"params": lora_b_decay, "lr": lr * lr_ratio, "weight_decay": weight_decay, "name": "lora_B"})
    if other_decay:
        groups.append({"params": other_decay, "lr": lr, "weight_decay": weight_decay, "name": "other_decay"})
    if other_no_decay:
        groups.append({"params": other_no_decay, "lr": lr, "weight_decay": 0.0, "name": "other_no_decay"})
    return groups
