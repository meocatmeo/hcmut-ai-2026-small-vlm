"""Tests for submission_config.json and Chung Khao / Chung Ket package validator."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from src.config.prompts import build_submission_config
from src.package_submission import validate_submission


class TestSubmissionValidator(unittest.TestCase):
    def _write_valid_chungkhao(self, root: Path, vision_key: bool = False, use_dora: bool = False) -> tuple[Path, Path]:
        art = root / "adapter"
        art.mkdir(parents=True, exist_ok=True)
        sd = {
            "base_model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(8, 16),
            "base_model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(16, 8),
        }
        if vision_key:
            sd["base_model.model.visual.blocks.0.attn.qkv.lora_A.weight"] = torch.zeros(8, 16)
        save_file(sd, str(art / "adapter_model.safetensors"))
        (art / "adapter_config.json").write_text(
            json.dumps({"r": 8, "lora_alpha": 16, "use_dora": use_dora}), encoding="utf-8"
        )
        cfg_p = root / "submission_config.json"
        cfg_p.write_text(json.dumps(build_submission_config(), indent=2, ensure_ascii=False), encoding="utf-8")
        return art, cfg_p

    def test_valid_chungkhao_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            art, cfg_p = self._write_valid_chungkhao(Path(tmp))
            ok, errs, _ = validate_submission(art, cfg_p, round_name="chungkhao")
            self.assertTrue(ok, f"Expected pass, got errors: {errs}")

    def test_rejects_dora_and_vision_lora_in_chungkhao(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            art, cfg_p = self._write_valid_chungkhao(Path(tmp), vision_key=True, use_dora=True)
            ok, errs, _ = validate_submission(art, cfg_p, round_name="chungkhao")
            self.assertFalse(ok)
            joined = "\n".join(errs)
            self.assertIn("use_dora=True", joined)
            self.assertIn("vision/merger", joined)

    def test_rejects_bad_base_model_and_missing_schema_placeholder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            art, cfg_p = self._write_valid_chungkhao(Path(tmp))
            bad_cfg = build_submission_config(base_model="unsloth/Qwen3-VL-2B-Instruct-unsloth-bnb-4bit")
            bad_cfg["prompts"]["part1_schema_guided"]["user_prompt_template"] = "No schema placeholder!"
            bad_cfg["sampling_params"]["enable_thinking"] = True
            cfg_p.write_text(json.dumps(bad_cfg), encoding="utf-8")

            ok, errs, _ = validate_submission(art, cfg_p, round_name="chungkhao")
            self.assertFalse(ok)
            self.assertGreaterEqual(len(errs), 3)

    def test_rejects_regex_target_modules_4bit_adapter_base_and_local_lora_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art, cfg_p = self._write_valid_chungkhao(root)
            (art / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "r": 8,
                        "lora_alpha": 16,
                        "use_dora": False,
                        "target_modules": r".*language_model.*\.(q_proj|v_proj)",
                        "base_model_name_or_path": "unsloth/Qwen3-VL-2B-Instruct-unsloth-bnb-4bit",
                    }
                ),
                encoding="utf-8",
            )
            bad_cfg = build_submission_config(lora_path="outputs/v1/adapter")
            cfg_p.write_text(json.dumps(bad_cfg), encoding="utf-8")

            ok, errs, _ = validate_submission(art, cfg_p, round_name="chungkhao")
            self.assertFalse(ok)
            joined = "\n".join(errs)
            self.assertIn("not a list", joined)
            self.assertIn("base_model_name_or_path", joined)
            self.assertIn("local path", joined)


if __name__ == "__main__":
    unittest.main()
