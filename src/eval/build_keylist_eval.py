"""Build a Part-1 eval set where nested schemas are shown as key lists (outer keys only, or dotted paths).

Labels are copied unchanged from the val sets; only the question text differs. Never used for training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config.prompts import nested_key_list

GOLDEN = "danny2507/HoiThiKyThuatAI2026_VLM_OCR_golden_samples"


def is_nested(row: dict) -> bool:
    return row["task"].startswith("part1") and any(isinstance(v, (dict, list)) for v in json.loads(row["schema_json"]).values())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--per-val", type=int, default=40)
    ap.add_argument("--config", required=True, help="submission_config.json to copy with a key-list user template")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    from datasets import load_dataset

    for split in load_dataset(GOLDEN).values():
        for r in split:
            r = dict(r)
            if is_nested(r):
                p = out / "images" / f"{r['sample_id']}.png"
                r.pop("image").convert("RGB").save(p)
                rows.append({**r, "image_path": str(p)})
    for v in a.val:
        nested = [r for r in map(json.loads, Path(v).read_text(encoding="utf-8").splitlines()) if is_nested(r)]
        step = max(1, len(nested) // a.per_val)
        rows += nested[::step][: a.per_val]
    for mode in ("outer", "dotted"):
        with open(out / f"{mode}.jsonl", "w", encoding="utf-8") as h:
            for r in rows:
                keys = nested_key_list(json.loads(r["schema_json"]), dotted=mode == "dotted")
                h.write(json.dumps({**r, "schema_json": ", ".join(keys)}, ensure_ascii=False) + "\n")
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    cfg["prompts"]["part1_schema_guided"]["user_prompt_template"] = "Danh sách khóa: {schema}"
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(rows)} nested Part-1 rows -> {out}")


if __name__ == "__main__":
    main()
