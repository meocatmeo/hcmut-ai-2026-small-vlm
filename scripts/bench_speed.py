"""Answer a fixed mix of local questions one at a time and in batches with a merged model, and report seconds and output tokens per question."""

from __future__ import annotations

import argparse
import json
import statistics as st
import time
from pathlib import Path

from PIL import Image

from src.config.prompts import build_messages


def main() -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--min-pixels", type=int, nargs="+", default=[262144, 65536])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in Path(a.dataset).read_text(encoding="utf-8").splitlines() if x.strip()]
    p1 = [r for r in rows if r["task"].startswith("part1")][: a.n // 2]
    rows = p1 + [r for r in rows if r["task"].startswith("part2")][: a.n - len(p1)]
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
    report = []
    for px in a.min_pixels:
        proc = AutoProcessor.from_pretrained(a.model, min_pixels=px, max_pixels=16777216)
        proc.tokenizer.padding_side = "left"
        for bs in a.batch_sizes:
            secs, toks, imgs = [], [], []
            for i in range(0, len(rows), bs):
                part = rows[i : i + bs]
                t = time.perf_counter()
                text = [proc.apply_chat_template(build_messages(r, config=cfg, include_image_obj=False), tokenize=False, add_generation_prompt=True) for r in part]
                im = [Image.open(r["image_path"]).convert("RGB") for r in part]
                x = proc(text=text, images=im, padding=True, return_tensors="pt").to("cuda")
                with torch.inference_mode():
                    y = model.generate(**x, max_new_tokens=2048, do_sample=False)
                torch.cuda.synchronize()
                secs.append(time.perf_counter() - t)
                new = y[:, x["input_ids"].shape[1] :]
                toks += [int((z != proc.tokenizer.pad_token_id).sum()) for z in new]
                imgs += [int(g.prod()) // 4 for g in x["image_grid_thw"]]
            total = sum(secs)
            report.append({"min_pixels": px, "batch": bs, "questions": len(rows), "seconds": round(total, 1), "per_question": round(total / len(rows), 2),
                           "in_3_minutes": int(180 / (total / len(rows))), "slowest_call": round(max(secs), 1), "median_output_tokens": st.median(toks),
                           "max_output_tokens": max(toks), "median_image_tokens": st.median(imgs), "max_image_tokens": max(imgs)})
            print(json.dumps(report[-1]), flush=True)
    Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
