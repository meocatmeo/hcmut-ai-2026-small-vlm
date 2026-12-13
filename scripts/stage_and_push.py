"""Stage any LoRA adapter with clean PEFT/vLLM config + upstream tokenizer and upload to a HF repo."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from src.config.prompts import DEFAULT_BASE_MODEL
from src.package_submission import push_directory_to_hub, validate_submission

_CANONICAL_ADAPTER_KEYS = (
    "base_model_name_or_path",
    "bias",
    "fan_in_fan_out",
    "inference_mode",
    "init_lora_weights",
    "lora_alpha",
    "lora_dropout",
    "modules_to_save",
    "peft_type",
    "r",
    "target_modules",
    "task_type",
    "use_dora",
    "use_rslora",
)

_TOKENIZER_FILES = (
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "chat_template.json",
)


def stage_clean_adapter(
    adapter_dir: str | Path,
    stage_dir: str | Path = "outputs/submission_latest",
    hf_repo: str = "your-hf-user/qwen3-vl-2b-ocr",
    base_model: str = DEFAULT_BASE_MODEL,
    tokenizer_ref_dir: str | Path = "outputs/submission_chungkhao_knots_30_70",
    allow_vision_lora: bool = False,
    push: bool = False,
) -> dict[str, object]:
    """Package LoRA adapter cleanly for vLLM/PEFT compatibility, validate, and optionally push to HF Hub."""
    src = Path(adapter_dir)
    dst = Path(stage_dir)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    weights_src = src / "adapter_model.safetensors"
    if not weights_src.exists():
        raise FileNotFoundError(f"Missing {weights_src}")
    shutil.copy2(weights_src, dst / "adapter_model.safetensors")

    raw_cfg = json.loads((src / "adapter_config.json").read_text(encoding="utf-8"))
    clean_cfg = {k: raw_cfg[k] for k in _CANONICAL_ADAPTER_KEYS if k in raw_cfg}
    clean_cfg["base_model_name_or_path"] = base_model
    clean_cfg["inference_mode"] = True
    clean_cfg.setdefault("peft_type", "LORA")
    clean_cfg.setdefault("task_type", "CAUSAL_LM")
    clean_cfg.setdefault("bias", "none")
    clean_cfg.setdefault("fan_in_fan_out", False)
    clean_cfg.setdefault("init_lora_weights", True)
    clean_cfg.setdefault("use_dora", False)
    clean_cfg.setdefault("use_rslora", False)
    (dst / "adapter_config.json").write_text(json.dumps(clean_cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    # Copy upstream tokenizer files (from local verified cache or download once if absent)
    ref = Path(tokenizer_ref_dir)
    for fname in _TOKENIZER_FILES:
        if (ref / fname).exists():
            shutil.copy2(ref / fname, dst / fname)
        else:
            from huggingface_hub import hf_hub_download

            cached = hf_hub_download(repo_id=base_model, filename=fname)
            shutil.copy2(cached, dst / fname)

    from src.config.prompts import build_submission_config

    sub_cfg = build_submission_config(
        base_model=base_model,
        lora_path=hf_repo,
        use_micro_think=False,
        max_tokens=2048,
        unified_prompt=True,
    )
    cfg_path = dst / "submission_config.json"
    cfg_path.write_text(json.dumps(sub_cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    readme = (
        f"---\nbase_model: {base_model}\nlibrary_name: peft\ntags:\n  - lora\n  - vlm\n  - ocr\n  - vietnamese\n---\n\n"
        f"# {hf_repo}\n\nStaged from `{src.as_posix()}` (`r={clean_cfg.get('r')}`, `alpha={clean_cfg.get('lora_alpha')}`).\n"
    )
    (dst / "README.md").write_text(readme, encoding="utf-8")

    ok, errors, warnings = validate_submission(
        artifact_dir=dst,
        submission_config_path=cfg_path,
        round_name="chungkhao",
        allow_vision_lora=allow_vision_lora,
    )
    if not ok or warnings:
        raise RuntimeError(f"Validation failed: errors={errors}, warnings={warnings}")

    repo_url = None
    if push:
        repo_url = push_directory_to_hub(dst, hf_repo, private=False)

    return {
        "stage_dir": dst.as_posix(),
        "hf_repo": hf_repo,
        "pushed": bool(push),
        "repo_url": repo_url,
        "r": clean_cfg.get("r"),
        "lora_alpha": clean_cfg.get("lora_alpha"),
        "target_modules": clean_cfg.get("target_modules"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage clean Chung Khao LoRA and push to HF Hub.")
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--stage-dir", default="outputs/submission_latest")
    ap.add_argument("--hf-repo", default="your-hf-user/qwen3-vl-2b-ocr")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--allow-vision-lora", action="store_true")
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    res = stage_clean_adapter(
        adapter_dir=args.adapter_dir,
        stage_dir=args.stage_dir,
        hf_repo=args.hf_repo,
        base_model=args.base_model,
        allow_vision_lora=args.allow_vision_lora,
        push=args.push,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
