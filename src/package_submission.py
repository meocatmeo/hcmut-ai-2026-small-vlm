"""Submission validator, submission_config.json generator, and HuggingFace Hub uploader."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from safetensors import safe_open

from src.config.prompts import DEFAULT_BASE_MODEL, build_submission_config


def validate_submission(
    artifact_dir: str | Path,
    submission_config_path: str | Path,
    round_name: str = "chungkhao",
    allow_vision_lora: bool = False,
) -> tuple[bool, list[str], list[str]]:
    """Validate submission_config.json and model/adapter directory against BTC & vLLM rules."""
    errors: list[str] = []
    warnings: list[str] = []

    cfg_p = Path(submission_config_path)
    art_p = Path(artifact_dir)

    if not cfg_p.exists():
        return False, [f"Missing submission_config.json at {cfg_p}"], warnings
    if not art_p.exists():
        return False, [f"Missing artifact directory at {art_p}"], warnings

    cfg: dict[str, Any] = json.loads(cfg_p.read_text(encoding="utf-8"))

    # 1. Check base_model
    base_model = str(cfg.get("base_model", ""))
    if not base_model:
        errors.append("submission_config.json missing 'base_model'.")
    elif "bnb-4bit" in base_model.lower() or base_model.lower().startswith("unsloth/"):
        errors.append(
            f"base_model='{base_model}' looks like an Unsloth/4-bit repo; use official HF base e.g. '{DEFAULT_BASE_MODEL}'."
        )

    # 2. Check prompts
    prompts = cfg.get("prompts", {})
    p1 = prompts.get("part1_schema_guided", {})
    p2 = prompts.get("part2_schema_induction", {})
    if "{schema}" not in str(p1.get("user_prompt_template", "")):
        errors.append("prompts.part1_schema_guided.user_prompt_template MUST contain '{schema}'.")
    if not p1.get("system_prompt") or not p2.get("system_prompt"):
        errors.append("Both part1_schema_guided and part2_schema_induction must define system_prompt.")

    # 3. Check sampling_params
    sp = cfg.get("sampling_params", {})
    if float(sp.get("temperature", 1.0)) != 0.0:
        warnings.append(f"sampling_params.temperature={sp.get('temperature')} (0.0 recommended for deterministic JSON).")
    if sp.get("enable_thinking", True) is not False:
        errors.append("sampling_params.enable_thinking MUST be False to avoid slow thinking mode.")
    if int(sp.get("max_tokens", 0)) < 1024:
        errors.append(f"sampling_params.max_tokens={sp.get('max_tokens')} is too low (< 1024); recommend 2048.")

    # 4. Round-specific artifact checks
    if round_name == "chungkhao":
        lora_path = str(cfg.get("lora_path", "")).strip()
        if not lora_path or lora_path.startswith(("./", "/", "\\", "outputs/", "outputs\\")) or "\\" in lora_path or ":" in lora_path:
            errors.append(
                f"submission_config.json lora_path='{lora_path}' must be a public HuggingFace repo ID (e.g. 'user/repo'), not a local path."
            )
        elif lora_path.startswith("team_name/") or lora_path.startswith("YOUR_"):
            warnings.append(f"submission_config.json still uses placeholder lora_path='{lora_path}'; replace with real public HF repo before submitting.")

        adapter_cfg_p = art_p / "adapter_config.json"
        adapter_st_p = art_p / "adapter_model.safetensors"
        if not adapter_cfg_p.exists():
            errors.append(f"Chung khao requires adapter_config.json in {art_p}")
        else:
            acfg = json.loads(adapter_cfg_p.read_text(encoding="utf-8"))
            if acfg.get("use_dora", False):
                errors.append("adapter_config.json has use_dora=True, which breaks vLLM --enable-lora!")
            tmods = acfg.get("target_modules")
            if tmods is not None and not isinstance(tmods, list):
                errors.append(
                    f"adapter_config.json target_modules={tmods!r} is not a list; use explicit list of module names for vLLM --enable-lora."
                )
            acfg_base = str(acfg.get("base_model_name_or_path", ""))
            if "bnb-4bit" in acfg_base.lower() or acfg_base.lower().startswith("unsloth/"):
                errors.append(
                    f"adapter_config.json base_model_name_or_path='{acfg_base}' references an Unsloth/4-bit model!"
                )
            if acfg.get("rank_pattern") or acfg.get("alpha_pattern"):
                warnings.append("rank_pattern/alpha_pattern detected; verify vLLM supports custom patterns.")

        if not adapter_st_p.exists():
            errors.append(f"Chung khao requires adapter_model.safetensors in {art_p}")
        else:
            with safe_open(str(adapter_st_p), framework="pt", device="cpu") as f:
                keys = list(f.keys())
            if not keys:
                errors.append("adapter_model.safetensors contains 0 tensors.")
            vision_keys = [k for k in keys if "visual" in k.lower() or "merger" in k.lower() or "vision_tower" in k.lower()]
            if vision_keys and not allow_vision_lora:
                errors.append(
                    f"Found {len(vision_keys)} vision/merger LoRA keys (e.g. {vision_keys[0]}). "
                    "vLLM --enable-lora typically rejects or ignores vision LoRA unless --enable-tower-connector-lora is enabled!"
                )
    elif round_name == "chungket":
        required = ["config.json"]
        for req in required:
            if not (art_p / req).exists():
                errors.append(f"Chung ket full merged model missing {req} in {art_p}")
        st_files = list(art_p.glob("*.safetensors"))
        if not st_files:
            errors.append(f"Chung ket full merged model has no .safetensors files in {art_p}")
        if not ((art_p / "tokenizer.json").exists() or (art_p / "tokenizer_config.json").exists()):
            errors.append(f"Chung ket full merged model missing tokenizer files in {art_p}")
    else:
        errors.append(f"Unknown round_name: {round_name}")

    return len(errors) == 0, errors, warnings


def push_directory_to_hub(local_dir: str | Path, repo_id: str, private: bool = False) -> str:
    """Upload adapter or merged 16-bit model folder to HuggingFace Hub (must be public for BTC!)."""
    if private:
        raise ValueError("BTC grader requires HuggingFace repo to be PUBLIC (private=False)!")
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="model",
    )
    return f"https://huggingface.co/{repo_id}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate & package submission for Chung Khao / Chung Ket.")
    parser.add_argument("--artifact-dir", type=str, required=True, help="Adapter dir (chungkhao) or merged model dir (chungket).")
    parser.add_argument("--config-path", type=str, default=None, help="Existing submission_config.json or output path.")
    parser.add_argument("--round", choices=["chungkhao", "chungket"], default="chungkhao")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--lora-repo", type=str, default="team_name/qwen3-vl-2b-ocr-lora")
    parser.add_argument("--generate-config", action="store_true", help="Write fresh submission_config.json before validating.")
    parser.add_argument("--no-micro-think", action="store_true")
    parser.add_argument("--unified-prompt", action="store_true")
    parser.add_argument("--allow-vision-lora", action="store_true")
    parser.add_argument("--push-to-hub", type=str, default=None, help="Public HF repo_id to upload artifact_dir.")
    args = parser.parse_args()

    cfg_path = Path(args.config_path) if args.config_path else (Path(args.artifact_dir).parent / "submission_config.json")
    if args.generate_config:
        cfg = build_submission_config(
            base_model=args.base_model,
            lora_path=args.push_to_hub or args.lora_repo,
            use_micro_think=not args.no_micro_think,
            max_tokens=2048,
            unified_prompt=args.unified_prompt,
        )
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    ok, errors, warnings = validate_submission(
        artifact_dir=args.artifact_dir,
        submission_config_path=cfg_path,
        round_name=args.round,
        allow_vision_lora=args.allow_vision_lora,
    )
    for w in warnings:
        print(f"[WARN] {w}")
    for e in errors:
        print(f"[FAIL] {e}")
    if not ok:
        raise SystemExit(1)

    print(f"[PASS] Submission validated cleanly for round='{args.round}' ({cfg_path}).")
    if args.push_to_hub:
        url = push_directory_to_hub(args.artifact_dir, args.push_to_hub, private=False)
        print(f"[UPLOADED] {url}")


if __name__ == "__main__":
    main()
