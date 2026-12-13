"""LoRA merging (Linear Soup, TIES, KnOTS SVD-aligned) & Chung Ket 16-bit full model export."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any, Sequence

import torch
from safetensors.torch import load_file, save_file

from src.config.prompts import DEFAULT_BASE_MODEL


def _ties_merge_tensors(tensors: list[torch.Tensor], weights: list[float], density: float = 0.7) -> torch.Tensor:
    """TIES-Merging: Trim low-magnitude entries, Elect dominant sign, Disjoint mean."""
    trimmed: list[torch.Tensor] = []
    for t in tensors:
        flat = t.float().abs().reshape(-1)
        if 0.0 < density < 1.0 and flat.numel() > 0:
            k = max(1, int(flat.numel() * density))
            thresh = torch.topk(flat, k, largest=True).values[-1]
            mask = t.float().abs() >= thresh
            trimmed.append(t.float() * mask.float())
        else:
            trimmed.append(t.float())

    weighted_sum = torch.zeros_like(trimmed[0])
    for t, w in zip(trimmed, weights):
        weighted_sum = weighted_sum + w * t
    elected_sign = torch.sign(weighted_sum)

    num = torch.zeros_like(trimmed[0])
    den = torch.zeros_like(trimmed[0])
    for t, w in zip(trimmed, weights):
        agree = (torch.sign(t) == elected_sign) & (t != 0)
        num = num + w * t * agree.float()
        den = den + w * agree.float()
    return torch.where(den > 0, num / den.clamp_min(1e-8), torch.zeros_like(num))


def _svd_flip_cols(mat: torch.Tensor) -> torch.Tensor:
    """Deterministically orient each column so its largest-magnitude entry is non-negative."""
    if mat.numel() == 0 or mat.shape[1] == 0:
        return mat
    idx = mat.abs().argmax(dim=0)
    cols = torch.arange(mat.shape[1], device=mat.device)
    signs = torch.where(mat[idx, cols] >= 0, 1.0, -1.0).to(mat.dtype)
    return mat * signs.unsqueeze(0)


def _load_lora_state(adapter_dir: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    cfg_path = adapter_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.exists():
        sd = load_file(str(st_path))
    else:
        bin_path = adapter_dir / "adapter_model.bin"
        sd = torch.load(str(bin_path), map_location="cpu", weights_only=True)
    return sd, cfg


def merge_lora_adapters(
    adapter_dirs: Sequence[str | Path],
    output_dir: str | Path,
    method: str = "knots",
    weights: Sequence[float] | None = None,
    ties_density: float = 0.7,
) -> dict[str, Any]:
    """Merge multiple same-rank LoRA adapters into 1 standard vLLM-compatible LoRA adapter."""
    dirs = [Path(d) for d in adapter_dirs]
    if len(dirs) < 2:
        raise ValueError("Need at least 2 adapter directories to merge.")

    if weights is None:
        w_list = [1.0 / len(dirs)] * len(dirs)
    else:
        if len(weights) != len(dirs):
            raise ValueError("weights length must match adapter_dirs length.")
        s = sum(weights)
        w_list = [float(w) / s for w in weights]

    states: list[dict[str, torch.Tensor]] = []
    configs: list[dict[str, Any]] = []
    for d in dirs:
        sd, cfg = _load_lora_state(d)
        states.append(sd)
        configs.append(cfg)

    base_cfg = dict(configs[0])
    rank = int(base_cfg.get("r", 32))
    out_sd: dict[str, torch.Tensor] = {}
    all_keys = list(states[0].keys())

    if method == "linear":
        for k in all_keys:
            orig_dtype = states[0][k].dtype
            acc = sum(w * sd[k].float() for w, sd in zip(w_list, states))
            out_sd[k] = acc.to(orig_dtype)
    elif method == "ties":
        for k in all_keys:
            orig_dtype = states[0][k].dtype
            merged = _ties_merge_tensors([sd[k] for sd in states], w_list, density=ties_density)
            out_sd[k] = merged.to(orig_dtype)
    elif method == "knots":
        # Group by module prefix holding lora_A and lora_B
        a_keys = [k for k in all_keys if ".lora_A." in k or k.endswith("lora_A.weight")]
        handled: set[str] = set()
        for ak in a_keys:
            bk = ak.replace("lora_A", "lora_B")
            if bk not in states[0]:
                continue
            handled.add(ak)
            handled.add(bk)
            orig_dtype = states[0][ak].dtype
            r_eff = int(states[0][ak].shape[0])

            # Joint stacked KnOTS subspace via Thin-QR without forming dense (m x n) matrices:
            # Left space of [B_0 A_0, ..., B_k A_k] == left space of [B_0 R_A0^T, ..., B_k R_Ak^T]
            # Right space of [B_0 A_0; ...; B_k A_k] == right space of [R_B0 A_0; ...; R_Bk A_k]
            bs = [sd[bk].float() for sd in states]
            as_ = [sd[ak].float() for sd in states]
            b_scaled = []
            a_scaled = []
            for b, a in zip(bs, as_):
                _, ra = torch.linalg.qr(a.T, mode="reduced")
                _, rb = torch.linalg.qr(b, mode="reduced")
                b_scaled.append(b @ ra.T)
                a_scaled.append(rb @ a)

            q_b, r_b = torch.linalg.qr(torch.cat(b_scaled, dim=1), mode="reduced")
            u_sub, _, _ = torch.linalg.svd(r_b, full_matrices=False)
            q_a, r_a = torch.linalg.qr(torch.cat(a_scaled, dim=0).T, mode="reduced")
            v_sub, _, _ = torch.linalg.svd(r_a, full_matrices=False)

            k_eff = min(r_eff, u_sub.shape[1], v_sub.shape[1])
            u_r = _svd_flip_cols(q_b @ u_sub[:, :k_eff])
            vh_r = _svd_flip_cols(q_a @ v_sub[:, :k_eff]).T

            # Project each expert's delta into core space (U_r^T B_i) @ (A_i V_r^T) (tiny r x r)
            core_mats = [(u_r.T @ b) @ (a @ vh_r.T) for b, a in zip(bs, as_)]
            merged_core = _ties_merge_tensors(core_mats, w_list, density=ties_density)

            # Re-factorize merged core back into rank-r (B_merged, A_merged) via SVD
            uc, sc, vhc = torch.linalg.svd(merged_core, full_matrices=False)
            sqrt_s = torch.sqrt(sc[:k_eff].clamp_min(0.0))
            b_new = (u_r @ uc[:, :k_eff]) * sqrt_s.unsqueeze(0)
            a_new = sqrt_s.unsqueeze(1) * (vhc[:k_eff, :] @ vh_r)
            if k_eff < r_eff:
                b_pad = torch.zeros((b_new.shape[0], r_eff), dtype=b_new.dtype)
                a_pad = torch.zeros((r_eff, a_new.shape[1]), dtype=a_new.dtype)
                b_pad[:, :k_eff] = b_new
                a_pad[:k_eff, :] = a_new
                b_new, a_new = b_pad, a_pad

            out_sd[ak] = a_new.to(orig_dtype)
            out_sd[bk] = b_new.to(orig_dtype)

        # Linearly average any remaining non-AB keys if present
        for k in all_keys:
            if k not in handled:
                orig_dtype = states[0][k].dtype
                out_sd[k] = sum(w * sd[k].float() for w, sd in zip(w_list, states)).to(orig_dtype)
    else:
        raise ValueError(f"Unknown merge method: {method}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(out_path / "adapter_model.safetensors"))

    for fname in dirs[0].iterdir():
        if fname.is_file() and fname.name not in ("adapter_model.safetensors", "adapter_model.bin"):
            shutil.copy2(fname, out_path / fname.name)

    if base_cfg:
        base_cfg["r"] = rank
        (out_path / "adapter_config.json").write_text(
            json.dumps(base_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return {
        "method": method,
        "num_adapters": len(dirs),
        "weights": w_list,
        "output_dir": out_path.as_posix(),
        "num_tensors": len(out_sd),
    }


def _parse_layer_index(key: str) -> int | None:
    m = re.search(r"\.layers\.(\d+)\.", key)
    return int(m.group(1)) if m else None


def refine_lora_adapter(
    adapter_dir: str | Path,
    output_dir: str | Path,
    global_scale: float = 1.0,
    early_layer_cutoff: int = 0,
    early_layer_min_scale: float = 1.0,
    svd_keep_rank: int | None = None,
    svd_tail_scale: float = 0.2,
) -> dict[str, Any]:
    """Post-process a LoRA adapter via WiSE-FT scaling, early-layer attenuation, and SVD denoising."""
    src_path = Path(adapter_dir)
    sd, _cfg = _load_lora_state(src_path)
    out_sd: dict[str, torch.Tensor] = {}
    all_keys = list(sd.keys())
    a_keys = [k for k in all_keys if ".lora_A." in k or k.endswith("lora_A.weight")]
    handled: set[str] = set()
    tail_ratios: list[float] = []
    attenuated_modules = 0

    for ak in a_keys:
        bk = ak.replace("lora_A", "lora_B")
        if bk not in sd:
            continue
        handled.add(ak)
        handled.add(bk)
        a = sd[ak]
        b = sd[bk]
        orig_a_dtype, orig_b_dtype = a.dtype, b.dtype
        r_eff = int(a.shape[0])

        if svd_keep_rank is not None and 0 < svd_keep_rank < r_eff:
            q_b, r_b = torch.linalg.qr(b.float(), mode="reduced")
            q_a, r_a = torch.linalg.qr(a.float().T, mode="reduced")
            core = r_b @ r_a.T
            uc, s, vhc = torch.linalg.svd(core, full_matrices=False)
            total_e = float((s**2).sum().item())
            if svd_keep_rank < s.numel() and total_e > 0.0:
                tail_ratios.append(float((s[svd_keep_rank:] ** 2).sum().item()) / total_e)
            s_scaled = s.clone()
            if svd_keep_rank < s_scaled.numel():
                s_scaled[svd_keep_rank:] *= float(svd_tail_scale)
            sqrt_s = torch.sqrt(s_scaled.clamp_min(0.0))
            k_min = int(sqrt_s.numel())
            b_new = (q_b @ uc) * sqrt_s.unsqueeze(0)
            a_new = sqrt_s.unsqueeze(1) * (vhc @ q_a.T)
            if k_min < r_eff:
                b_pad = torch.zeros((b_new.shape[0], r_eff), dtype=b_new.dtype)
                a_pad = torch.zeros((r_eff, a_new.shape[1]), dtype=a_new.dtype)
                b_pad[:, :k_min] = b_new
                a_pad[:k_min, :] = a_new
                b_new, a_new = b_pad, a_pad
        else:
            a_new = a.float()
            b_new = b.float()

        layer_scale = 1.0
        if early_layer_cutoff > 0:
            layer_idx = _parse_layer_index(ak)
            if layer_idx is not None and layer_idx < early_layer_cutoff:
                layer_scale = float(early_layer_min_scale) + (
                    1.0 - float(early_layer_min_scale)
                ) * (layer_idx / float(early_layer_cutoff))
                if layer_scale < 1.0:
                    attenuated_modules += 1

        b_new = b_new * (float(global_scale) * layer_scale)
        out_sd[ak] = a_new.to(orig_a_dtype)
        out_sd[bk] = b_new.to(orig_b_dtype)

    for k in all_keys:
        if k not in handled:
            out_sd[k] = sd[k].clone()

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(out_path / "adapter_model.safetensors"))

    for fname in src_path.iterdir():
        if fname.is_file() and fname.name not in ("adapter_model.safetensors", "adapter_model.bin"):
            shutil.copy2(fname, out_path / fname.name)

    return {
        "method": "refine",
        "adapter_dir": src_path.as_posix(),
        "output_dir": out_path.as_posix(),
        "num_tensors": len(out_sd),
        "global_scale": float(global_scale),
        "early_layer_cutoff": int(early_layer_cutoff),
        "early_layer_min_scale": float(early_layer_min_scale),
        "svd_keep_rank": int(svd_keep_rank) if svd_keep_rank is not None else None,
        "svd_tail_scale": float(svd_tail_scale),
        "avg_tail_energy_ratio": float(sum(tail_ratios) / len(tail_ratios)) if tail_ratios else 0.0,
        "attenuated_modules": int(attenuated_modules),
    }


def export_merged_16bit(
    base_model: str,
    adapter_dir: str | Path,
    output_dir: str | Path,
    max_params: int = 2_500_000_000,
) -> dict[str, Any]:
    """Merge LoRA into base model in bfloat16 for Vong Chung Ket full-model submission."""
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(base_model)
    base = AutoModelForImageTextToText.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()

    total_params = sum(p.numel() for p in merged.parameters())
    if total_params > max_params:
        raise ValueError(f"Merged model total_params={total_params:,} exceeds {max_params:,} limit!")

    merged.save_pretrained(str(out_path), safe_serialization=True)
    processor.save_pretrained(str(out_path))

    return {
        "base_model": base_model,
        "adapter_dir": str(adapter_dir),
        "output_dir": out_path.as_posix(),
        "total_params": int(total_params),
        "within_2_5B_limit": total_params <= max_params,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapters (linear/ties/knots), refine LoRA, or export 16-bit full model.")
    parser.add_argument("--adapters", nargs="+", help="List of LoRA adapter directories.")
    parser.add_argument("--method", choices=["linear", "ties", "knots"], default="knots")
    parser.add_argument("--weights", nargs="+", type=float, default=None)
    parser.add_argument("--ties-density", type=float, default=0.7)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--export-merged-16bit", action="store_true")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--global-scale", type=float, default=1.0)
    parser.add_argument("--early-layer-cutoff", type=int, default=0)
    parser.add_argument("--early-layer-min-scale", type=float, default=1.0)
    parser.add_argument("--svd-keep-rank", type=int, default=None)
    parser.add_argument("--svd-tail-scale", type=float, default=0.2)
    args = parser.parse_args()

    if args.export_merged_16bit:
        if not args.adapters or len(args.adapters) != 1:
            raise ValueError("--export-merged-16bit requires exactly 1 --adapters path.")
        res = export_merged_16bit(args.base_model, args.adapters[0], args.output_dir)
    elif args.refine:
        if not args.adapters or len(args.adapters) != 1:
            raise ValueError("--refine requires exactly 1 --adapters path.")
        res = refine_lora_adapter(
            adapter_dir=args.adapters[0],
            output_dir=args.output_dir,
            global_scale=args.global_scale,
            early_layer_cutoff=args.early_layer_cutoff,
            early_layer_min_scale=args.early_layer_min_scale,
            svd_keep_rank=args.svd_keep_rank,
            svd_tail_scale=args.svd_tail_scale,
        )
    else:
        res = merge_lora_adapters(
            adapter_dirs=args.adapters,
            output_dir=args.output_dir,
            method=args.method,
            weights=args.weights,
            ties_density=args.ties_density,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
