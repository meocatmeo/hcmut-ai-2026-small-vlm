"""Validate a `-merged` folder, add submission_config.json, and upload it to a random PRIVATE HF repo."""

from __future__ import annotations

import argparse
import json
import secrets
from pathlib import Path

from src.config.prompts import UNIFIED_WEB_SYSTEM_PROMPT, build_submission_config
from src.merge_full import TARGET_RE, verify_merged
from src.package_submission import validate_submission

REQUIRED = (
    "config.json", "generation_config.json", "preprocessor_config.json", "video_preprocessor_config.json",
    "tokenizer.json", "tokenizer_config.json",
)


def stage(merged_dir: str | Path, base_dir: str | Path, repo_id: str) -> dict[str, int]:
    """Write submission_config.json and raise unless the folder is complete and only language_model changed."""
    d, base = Path(merged_dir), Path(base_dir)
    missing = [f for f in REQUIRED if not (d / f).exists()]
    if missing or not list(d.glob("chat_template*")):
        raise RuntimeError(f"Missing files: {missing or 'chat_template*'}")
    for f in REQUIRED:
        if (d / f).read_bytes() != (base / f).read_bytes():
            raise RuntimeError(f"{f} differs from vanilla base")
    cfg = build_submission_config(
        base_model=repo_id, lora_path="", use_micro_think=False, max_tokens=2048, unified_prompt=True
    )
    if any(p["system_prompt"] != UNIFIED_WEB_SYSTEM_PROMPT for p in cfg["prompts"].values()):
        raise RuntimeError("System prompt is not the trained UNIFIED_WEB_SYSTEM_PROMPT")
    cfg_path = d / "submission_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    ok, errors, warnings = validate_submission(d, cfg_path, round_name="chungket")
    if not ok or warnings:
        raise RuntimeError(f"errors={errors} warnings={warnings}")
    allowed = {f"model.language_model.layers.{i}.{m}_proj.weight" for i in range(28)
               for m in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "mlp.gate", "mlp.up", "mlp.down")}
    assert all(TARGET_RE.match(n) for n in allowed)
    stats = verify_merged(base, d, allowed)
    if stats["visual_identical"] == 0:
        raise RuntimeError("No identical visual tensors found")
    return stats


def push_private(merged_dir: str | Path, repo_id: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=False)
    assert api.repo_info(repo_id).private is True
    api.upload_folder(
        folder_path=str(merged_dir), repo_id=repo_id, ignore_patterns=["merge_info.json", "README.md", ".gitattributes"]
    )
    info = api.repo_info(repo_id, files_metadata=True)
    assert info.private is True
    remote = {s.rfilename: s.size for s in info.siblings}
    for f in Path(merged_dir).glob("*.safetensors"):
        assert remote.get(f.name) == f.stat().st_size, f"size mismatch for {f.name}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--merged-dir", required=True)
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--repo-id", default=None, help="Default: ThutXiDauOngBeLac/r-<8 random hex>")
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()
    repo = args.repo_id or f"ThutXiDauOngBeLac/r-{secrets.token_hex(4)}"
    print(json.dumps({"repo": repo, **stage(args.merged_dir, args.base_dir, repo)}))
    if args.push:
        push_private(args.merged_dir, repo)
        print(f"[UPLOADED private=True] {repo}")


if __name__ == "__main__":
    main()
