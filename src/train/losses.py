"""ICLR 2026 Dynamic Fine-Tuning (DFT) + ANLS-aware Critical-Token Weighted Loss."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Sequence

import torch
import torch.nn.functional as F

_SYNTAX_CHARS = set("{}[]:,\"' \t\n\r")
_DIGIT_OR_CURRENCY_RE = re.compile(r"[0-9đĐ₫%$.,/\-]")


def _has_vi_diacritic(s: str) -> bool:
    for ch in s:
        if ch in ("đ", "Đ"):
            return True
        if ord(ch) > 127 and unicodedata.category(ch) != "Mn":
            # Check decomposed NFD for combining marks
            decomp = unicodedata.normalize("NFD", ch)
            if any(unicodedata.category(c) == "Mn" for c in decomp):
                return True
    return False


def _get_tok_cache(tokenizer: Any) -> dict[int, str]:
    cache = getattr(tokenizer, "_critical_piece_cache", None)
    if cache is None:
        cache = {}
        try:
            setattr(tokenizer, "_critical_piece_cache", cache)
        except Exception:
            pass
    return cache


def _decode_token_piece(tokenizer: Any, tid: int) -> str:
    cache = _get_tok_cache(tokenizer)
    cached = cache.get(tid)
    if cached is not None:
        return cached
    try:
        piece = tokenizer.decode([tid], skip_special_tokens=False)
    except Exception:
        piece = ""
    cache[tid] = piece
    return piece


def compute_critical_token_weights(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    tokenizer: Any,
    task_types: Sequence[str] | None = None,
    syntax_w: float = 0.5,
    text_w: float = 1.0,
    key_w: float = 2.5,
    critical_w: float = 3.0,
    short_val_w: float | None = None,
) -> torch.Tensor:
    """Assign per-token loss weights aligned with BTC's ANLS >= 0.9 & normalize_key rules.

    Weight hierarchy on unmasked assistant tokens (labels != -100):
    - short_val_w (optional, e.g. 4.0): short string values (<10 chars) where 1 char error zeroes ANLS >= 0.9
    - critical_w  (3.0): digits, currency/date punctuation, Vietnamese diacritics, null, true, false
    - key_w       (2.5): Part 2 JSON keys (tokens inside "..." directly preceding ':')
    - text_w      (1.0): normal text tokens
    - syntax_w    (0.5): structural JSON punctuation ({, }, [, ], :, ,, ", whitespace)
    """
    bsz, seq_len = labels.shape
    weights = torch.zeros((bsz, seq_len), dtype=torch.float32)
    labels_cpu = labels.detach().cpu().tolist()

    for b in range(bsz):
        row = labels_cpu[b]
        active_pos = [pos for pos, tid in enumerate(row) if tid != -100]
        if not active_pos:
            continue

        is_part2 = (
            task_types is not None
            and b < len(task_types)
            and task_types[b] == "part2_schema_induction"
        )

        # Decode active token pieces in order using per-tokenizer cache
        pieces = [_decode_token_piece(tokenizer, row[pos]) for pos in active_pos]

        full_str = ""
        spans: list[tuple[int, int]] = []
        if is_part2 or short_val_w is not None:
            for p in pieces:
                start = len(full_str)
                full_str += p
                spans.append((start, len(full_str)))

        # Identify Part 2 JSON key positions: tokens inside "..." whose closing quote is followed by ':'
        key_indices: set[int] = set()
        if is_part2:
            key_char_ranges = [(m.start(1), m.end(1)) for m in re.finditer(r'"([^"\\]*)"\s*:', full_str)]
            for idx, (ts, te) in enumerate(spans):
                if te <= ts:
                    continue
                for ks, ke in key_char_ranges:
                    if ts < ke and te > ks:
                        key_indices.add(idx)
                        break

        # Identify short JSON string values (<10 chars) sensitive to ANLS >= 0.9 cliff
        short_val_indices: set[int] = set()
        if short_val_w is not None:
            sv_ranges = [(m.start(1), m.end(1)) for m in re.finditer(r':\s*"([^"\\]{1,9})"', full_str)]
            for idx, (ts, te) in enumerate(spans):
                if te <= ts:
                    continue
                for vs, ve in sv_ranges:
                    if ts < ve and te > vs:
                        short_val_indices.add(idx)
                        break

        # Detect literal keywords 'null', 'true', 'false' across tokens
        full_lower = "".join(pieces).lower()
        kw_ranges: list[tuple[int, int]] = [
            (m.start(), m.end()) for m in re.finditer(r"\b(null|true|false)\b", full_lower)
        ]
        # Compute spans for keyword check
        char_cursor = 0
        kw_indices: set[int] = set()
        for idx, p in enumerate(pieces):
            ts, te = char_cursor, char_cursor + len(p)
            char_cursor = te
            for ks, ke in kw_ranges:
                if ts < ke and te > ks:
                    kw_indices.add(idx)
                    break

        for idx, pos in enumerate(active_pos):
            piece = pieces[idx]
            stripped = piece.strip()
            if not stripped or all(ch in _SYNTAX_CHARS for ch in piece):
                w = syntax_w
            elif idx in kw_indices or _DIGIT_OR_CURRENCY_RE.search(piece) or _has_vi_diacritic(piece):
                w = critical_w
            elif idx in key_indices:
                w = key_w
            else:
                w = text_w

            # Part 2 keys that also contain digits/underscores still deserve >= key_w
            if idx in key_indices and w < key_w:
                w = key_w
            if short_val_w is not None and idx in short_val_indices and w < float(short_val_w):
                w = float(short_val_w)
            weights[b, pos] = float(w)

    return weights.to(labels.device)


def dft_weighted_ce_loss_from_active(
    active_logits: torch.Tensor,
    active_labels: torch.Tensor,
    active_weights: torch.Tensor | None = None,
    use_dft: bool = True,
) -> torch.Tensor:
    """Compute DFT + Critical-Token weighted CE directly on active (unmasked) token logits."""
    if active_labels.numel() == 0:
        return active_logits.sum() * 0.0

    ce_active = F.cross_entropy(active_logits.float(), active_labels, reduction="none")
    if active_weights is not None:
        base_weights = active_weights.to(device=ce_active.device, dtype=torch.float32)
    else:
        base_weights = torch.ones_like(ce_active)

    if use_dft:
        probs = torch.exp(-ce_active.detach()).clamp(0.0, 1.0)
        scaled_ce = ce_active * probs
    else:
        scaled_ce = ce_active

    denom = base_weights.sum().clamp_min(1e-6)
    return (scaled_ce * base_weights).sum() / denom


def dft_weighted_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    token_weights: torch.Tensor | None = None,
    use_dft: bool = True,
) -> torch.Tensor:
    """Compute Dynamic Fine-Tuning (ICLR 2026) + Critical-Token Weighted Cross-Entropy loss.

    DFT scales each token's CE loss by its detached softmax probability p_theta(y_t | x, y_<t),
    rectifying SFT's implicit 1/p reward bias and improving out-of-domain generalization.
    """
    shift_logits = logits[..., :-1, :]
    shift_labels = labels[..., 1:]

    active_mask = shift_labels != -100
    if not torch.any(active_mask):
        return shift_logits.sum() * 0.0

    active_logits = shift_logits[active_mask]
    active_labels = shift_labels[active_mask]
    active_weights = token_weights[..., 1:][active_mask] if token_weights is not None else None
    return dft_weighted_ce_loss_from_active(
        active_logits=active_logits,
        active_labels=active_labels,
        active_weights=active_weights,
        use_dft=use_dft,
    )


def paired_kl_distill_loss(
    student_active_logits: torch.Tensor,
    teacher_active_logits: torch.Tensor,
    temperature: float = 1.5,
) -> torch.Tensor:
    """Compute KL(p_clean || p_dirty) over aligned active assistant tokens for degradation invariance."""
    if student_active_logits.numel() == 0 or student_active_logits.shape != teacher_active_logits.shape:
        return student_active_logits.sum() * 0.0
    t = float(max(temperature, 1e-3))
    log_p_student = F.log_softmax(student_active_logits.float() / t, dim=-1)
    p_teacher = F.softmax(teacher_active_logits.detach().float() / t, dim=-1)
    return F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (t * t)
