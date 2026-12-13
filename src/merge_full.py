"""Build `-merged` full checkpoints by editing only language_model weights of the vanilla base safetensors.

Every other tensor (visual, merger, embeddings, norms) and every non-weight file is copied from the base
snapshot untouched, then verified. Supports asymmetric WiSE-FT and DARE-TIES over LoRA task vectors.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

TARGET_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj\.weight$"
)


def load_task_vectors(adapter_dir: str | Path) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    """Map base weight name -> (A, B, scaling). Rejects any LoRA outside language_model projections."""
    src = Path(adapter_dir)
    cfg = json.loads((src / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("use_dora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise ValueError("merge_full supports plain LoRA only; merge DoRA with merge_and_unload().")
    r = int(cfg["r"])
    scale = float(cfg["lora_alpha"]) / (r**0.5 if cfg.get("use_rslora") else r)
    sd = load_file(str(src / "adapter_model.safetensors"))
    out: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for key in sd:
        if ".lora_B." in key:
            continue
        if ".lora_A." not in key:
            raise ValueError(f"Unexpected adapter tensor {key}")
        name = key.removeprefix("base_model.model.").replace(".lora_A.weight", ".weight")
        if not TARGET_RE.match(name):
            raise ValueError(f"Adapter touches a non-language_model projection: {name}")
        out[name] = (sd[key].float(), sd[key.replace(".lora_A.", ".lora_B.")].float(), scale)
    return out


def dare_ties(
    deltas: Sequence[torch.Tensor], weights: Sequence[float], density: float, generator: torch.Generator
) -> torch.Tensor:
    """DARE drop+rescale, TIES sign election, then weighted mean of the sign-agreeing experts."""
    kept = [d * (torch.rand(d.shape, generator=generator) < density) / density for d in deltas]
    sign = torch.sign(sum(w * d for w, d in zip(weights, kept)))
    num = torch.zeros_like(deltas[0])
    den = torch.zeros_like(deltas[0])
    # A dropped entry still votes 0 in the mean, so DARE's expectation stays unbiased for agreeing experts.
    for w, d in zip(weights, kept):
        agree = ((torch.sign(d) == sign) | (d == 0)).float()
        num += w * d * agree
        den += w * agree
    return torch.where(den > 0, num / den.clamp_min(1e-8), torch.zeros_like(num))


def wise_alpha(name: str, attn: tuple[float, float], mlp: tuple[float, float], split: int) -> float:
    """Return alpha for a projection: (early, late) pairs per module type, `late` starting at layer `split`."""
    m = TARGET_RE.match(name)
    if m is None:
        raise ValueError(name)
    pair = attn if m.group(2) == "self_attn" else mlp
    return pair[0] if int(m.group(1)) < split else pair[1]


def verify_merged(base_dir: str | Path, out_dir: str | Path, expected_changed: set[str]) -> dict[str, int]:
    """Assert all tensors exist and that only `expected_changed` names may differ from base."""
    stats = {"total": 0, "changed": 0, "visual_identical": 0}
    for shard in sorted(Path(base_dir).glob("*.safetensors")):
        with safe_open(str(shard), "pt") as b, safe_open(str(Path(out_dir) / shard.name), "pt") as o:
            if set(b.keys()) != set(o.keys()):
                raise RuntimeError(f"Tensor names differ in {shard.name}")
            for k in b.keys():
                tb, to = b.get_tensor(k), o.get_tensor(k)
                if tb.dtype != to.dtype or tb.shape != to.shape:
                    raise RuntimeError(f"dtype/shape differ for {k}")
                stats["total"] += 1
                if not torch.equal(tb, to):
                    if k not in expected_changed:
                        raise RuntimeError(f"Frozen tensor changed: {k}")
                    if not torch.isfinite(to).all():
                        raise RuntimeError(f"Non-finite values in {k}")
                    stats["changed"] += 1
                elif "visual" in k:
                    stats["visual_identical"] += 1
    return stats


def build_merged(
    base_dir: str | Path,
    adapters: Sequence[str | Path],
    output_dir: str | Path,
    weights: Sequence[float] | None = None,
    density: float | None = None,
    attn: tuple[float, float] = (1.0, 1.0),
    mlp: tuple[float, float] = (1.0, 1.0),
    split: int = 18,
    seed: int = 42,
) -> dict[str, Any]:
    """Write base + alpha * combined_delta. `density` enables DARE-TIES, otherwise a weighted mean is used."""
    base, out = Path(base_dir), Path(output_dir)
    vecs = [load_task_vectors(a) for a in adapters]
    names = set(vecs[0])
    if not names or any(set(v) != names for v in vecs):
        raise ValueError("Adapters must target the same non-empty set of modules.")
    w = list(weights) if weights else [1.0] * len(vecs)
    if len(w) != len(vecs) or sum(w) <= 0:
        raise ValueError("Need one weight per adapter with a positive sum.")
    w = [x / sum(w) for x in w]
    gen = torch.Generator().manual_seed(seed)

    out.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    for f in sorted(base.iterdir()):
        if not f.is_file():
            continue
        if f.suffix != ".safetensors":
            shutil.copyfile(f, out / f.name)
            continue
        with safe_open(str(f), "pt") as sf:
            meta = sf.metadata()
        sd = load_file(str(f))
        for name in sorted(names & set(sd)):
            deltas = [s * (b @ a) for a, b, s in (v[name] for v in vecs)]
            delta = dare_ties(deltas, w, density, gen) if density else sum(x * d for x, d in zip(w, deltas))
            orig = sd[name]
            sd[name] = (orig.float() + wise_alpha(name, attn, mlp, split) * delta).to(orig.dtype).contiguous()
            done.add(name)
        save_file(sd, str(out / f.name), metadata=meta or {"format": "pt"})
        del sd
    if done != names:
        raise RuntimeError(f"{len(names - done)} adapter modules missing in base, e.g. {sorted(names - done)[:2]}")
    stats = verify_merged(base, out, names)
    info = {
        "adapters": [str(a) for a in adapters], "weights": w, "density": density,
        "attn": list(attn), "mlp": list(mlp), "split": split, "seed": seed, **stats,
    }
    (out / "merge_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-dir", default=None, help="Local base snapshot (default: resolve from HF cache).")
    ap.add_argument("--adapters", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--dare-ties-density", type=float, default=None)
    ap.add_argument("--attn-alpha", nargs=2, type=float, default=(1.0, 1.0), metavar=("EARLY", "LATE"))
    ap.add_argument("--mlp-alpha", nargs=2, type=float, default=(1.0, 1.0), metavar=("EARLY", "LATE"))
    ap.add_argument("--split-layer", type=int, default=18)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    base_dir = args.base_dir
    if base_dir is None:
        from huggingface_hub import snapshot_download

        from src.config.prompts import DEFAULT_BASE_MODEL

        base_dir = snapshot_download(DEFAULT_BASE_MODEL)
    info = build_merged(
        base_dir, args.adapters, args.output_dir, args.weights, args.dare_ties_density,
        tuple(args.attn_alpha), tuple(args.mlp_alpha), args.split_layer, args.seed,
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
