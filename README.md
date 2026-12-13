<div align="center">

# Small VLM for Vietnamese Document Understanding

**1st Place Solution — HCMUT AI Engineering Contest 2026: Small Vision-Language Model Challenge**

Faculty of Computer Science and Engineering · Ho Chi Minh City University of Technology (HCMUT), VNU-HCM

**English** | [Tiếng Việt](README.vi.md)

[Model](https://huggingface.co/ThutXiDauOngBeLac/r-f6e13ca4-final) · [Results](#results) · [Method](#solution-overview) · [Installation](#installation) · [Usage](#usage) · [License](#license)

</div>

---

## Introduction

This repository contains the solution of **team ĐờiTV**, which took **1st place in the final round** of the HCMUT AI Engineering Contest 2026 (*Hội thi Kỹ thuật AI 2026*). The task is to extract structured information from images of Vietnamese documents with a vision-language model of **at most 2.5B parameters in total**.

The solution fine-tunes [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) and covers the full pipeline: data generation, training, evaluation with a re-implementation of the official metric, weight merging, and packaging for vLLM deployment.

## Highlights

- **1st place in the final** with **221.32 points** over 3 test packages, **24.71 points** ahead of the runner-up.
- **The only team to answer all 100/100 questions** of the last package within the 40-minute limit, thanks to a small and fast model.
- **83.83 points in the qualifying round** (Part 2: **92.95**) on 500 hidden test questions.
- **2B parameters only**: one model handles both task types, with no architecture beyond Qwen3-VL.
- **Simple deployment**: merged weights, compatible with vLLM and Transformers, deterministic decoding.
- **Reproducible pipeline**: data generation, training, evaluation and packaging are covered by unit tests.

## Task

The input is a photo or scan of a Vietnamese document (invoices, receipts, administrative papers, medical records, bank statements, shipping documents, ...). The output is JSON.

| Part | Weight | Description | Metric |
| :--- | :---: | :--- | :--- |
| Part 1 — Schema-guided extraction | 40% | Given an image and a JSON schema, fill in every field; return `null` for fields that do not appear; check whether the printed total is consistent | Value-level F1 |
| Part 2 — Schema induction | 60% | Given only the image, build the JSON structure following the organizers' Rulebook: keys derived from printed labels, nested objects, tables as lists | 0.3 × schema F1 + 0.7 × key–value pair F1 |

Strings are matched with ANLS and short strings must match exactly, so the model has to read every Vietnamese diacritic correctly.

**Format.** The qualifying round was graded online on 500 questions and selected 4 teams for the final. The final was held live on 3 topic packages (e.g. retail and invoices; administration, legal and HR; finance and banking). Each package has 100 images covering both Part 1 and Part 2 and a 40-minute run limit; teams are ranked by the sum of package scores.

## Results

### Final round

| Rank | Team | Total score (3 packages) |
| :---: | :--- | :---: |
| **1** | **ĐờiTV (this repo)** | **221.32** |
| 2 | NPT Team | 196.61 |
| 3 | Claude auto fill | 193.21 |
| 4 | ClaudeHelpMe | 165.06 |

On the last package the solution answered **100/100 questions** within the time limit and scored **78.26**; the other three teams answered 74, 72 and 58 questions.

### Qualifying round

| Total | Part 1 | Part 2 | Outcome |
| :---: | :---: | :---: | :--- |
| 83.83 | 70.15 | 92.95 | Top 4, qualified for the final |

## Solution overview

```
 Real document images ─┐
                       ├─► Label normalization ─► Leakage check ─► SFT set
 Synthetic images ─────┘        (Rulebook)        (vs. val sets)
                                                       │
                                                       ▼
          Qwen3-VL-2B-Instruct ─► LoRA on the language model ─► Merge weights
          (frozen vision encoder)                                    │
                                                                     ▼
                                   Inference: unified prompt, high-resolution input
```

### Data

- **Real Vietnamese document images** from several public datasets, with labels normalized to the Rulebook and filtered for quality.
- **Multi-domain synthetic images**: documents generated from HTML/CSS templates with realistic Vietnamese values, rendered and degraded like real photos (perspective tilt, blur, folds, stamps, signatures, JPEG compression).
- **Contrastive samples**: pairs of nearly identical images that differ only in the evidence the answer depends on, forcing the model to read the image instead of memorizing layouts.
- **Leakage control**: every training set is checked against the evaluation sets before use.

### Training

- **Parameter-efficient fine-tuning**: LoRA on the attention and MLP layers of the language model only; the vision encoder and projector keep their original weights to preserve Qwen3-VL's reading ability.
- **Token-weighted loss**: higher weight on the tokens that decide the score (key names, digits, Vietnamese diacritics, `null`, booleans), lower weight on JSON syntax characters.
- **Robustness distillation**: predictions on a degraded image are pulled toward the predictions on its clean counterpart.
- **Stable optimization**: LoRA+, NEFTune, gradient checkpointing, bf16.

### Inference

- One system prompt shared by training and inference, with thinking mode (`<think>`) disabled.
- Greedy decoding (`temperature = 0`) for stable output and valid JSON.
- A higher minimum input resolution so that small accented text is read correctly.

### Evaluation

- A scorer that re-implements the official metric (ANLS, F1, Hungarian matching for tables).
- Acceptance gates on several sets (in-domain, unseen topics, hard images): per-part scores, short-string accuracy, valid-JSON rate.
- Per-question comparison between two models and error breakdown by type.

## Repository structure

```
.
├── src/
│   ├── config/prompts.py          # system prompt and question templates
│   ├── datagen/                   # data generation, real-data import, augmentation, SFT set building
│   ├── train/                     # SFT, loss functions, preference training
│   ├── eval/                      # scorer, error analysis, model comparison
│   ├── eval_local.py              # evaluation runner (Transformers / vLLM)
│   ├── merge_lora.py              # LoRA adapter merging
│   ├── merge_full.py              # full-weight merging
│   └── package_submission.py      # model validation and packaging
├── scripts/                       # gate evaluation, packaging, speed benchmark, vLLM smoke test
├── final_prompts/                 # per-package prompts for the final
├── notebooks/                     # training notebook
└── tests/                         # unit tests
```

## Installation

```bash
git clone https://github.com/meocatmeo/smallvlm-hcmut-2026.git
cd smallvlm-hcmut-2026

pip install -r requirements-train.txt   # GPU training / inference
pip install -r requirements-local.txt   # data generation, scoring
python -m pytest -q
```

Requirements: Python 3.10+, one 24 GB GPU for training.

## Usage

### Inference with the trained model

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "ThutXiDauOngBeLac/r-f6e13ca4-final"
model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype="bfloat16", device_map="auto")
processor = AutoProcessor.from_pretrained(model_id)
```

The system prompt and question templates are in the model repo's `submission_config.json`. Recommended: `temperature = 0`, `max_tokens = 2048`.

### Data generation

```bash
python -m src.datagen.generate_dataset --num-docs 2000 --out-dir data/train_v1 --seed 42
python -m src.datagen.import_public --sources all --out-dir data/public_real
python -m src.datagen.build_sft_data --input data/train_v1/train_raw.jsonl data/public_real/public_part1_raw.jsonl \
    --output data/train_v1/train_sft.jsonl --unified-web-prompt
```

### Training

```bash
python -m src.train.train_sft \
    --train-file data/train_v1/train_sft.jsonl \
    --output-dir outputs/sft \
    --base-model Qwen/Qwen3-VL-2B-Instruct \
    --backend hf --unified-prompt --no-micro-think
```

### Evaluation

```bash
python -m src.eval_local \
    --dataset data/train_v1/val_unseen_raw.jsonl \
    --backend hf --base-model Qwen/Qwen3-VL-2B-Instruct \
    --adapter-path outputs/sft/adapter \
    --report-out outputs/sft/val_unseen_report.json
```

### Merging and packaging

```bash
python -m src.merge_lora --export-merged-16bit --base-model Qwen/Qwen3-VL-2B-Instruct \
    --adapters outputs/sft/adapter --output-dir outputs/merged
python -m src.package_submission --artifact-dir outputs/merged --round chungket \
    --config-path outputs/merged/submission_config.json --generate-config
```

## Acknowledgements

- The organizers of the HCMUT AI Engineering Contest 2026, Faculty of Computer Science and Engineering, Ho Chi Minh City University of Technology (HCMUT), VNU-HCM.
- The [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) team.
- Public datasets used: `N9h1ax/Vietnamese_invoices`, `wuiynosuy/Bill_dataset_vietnamese`, `tqhuyen/MC_OCR2021`, `YuukiAsuna/VietnameseTableVQA`, `davidle7/funsd-json`, `Humayoun/DocILE100`.
- The [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft) and [vLLM](https://github.com/vllm-project/vllm) libraries.

## Citation

```bibtex
@misc{doitv2026smallvlm,
  title        = {Small VLM for Vietnamese Document Understanding: 1st Place Solution at the HCMUT AI Engineering Contest 2026},
  author       = {Team DoiTV},
  year         = {2026},
  howpublished = {\url{https://github.com/meocatmeo/smallvlm-hcmut-2026}}
}
```

## License

Released under the [MIT License](LICENSE).

---

Contest data and intermediate checkpoints are not included in this repository.
