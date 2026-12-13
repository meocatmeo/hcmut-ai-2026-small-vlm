"""Stage a merged folder like stage_merged.py, then raise min_pixels (default 262,144, allowed by BTC) and upload it privately."""

from __future__ import annotations

import argparse
import json
import secrets
from pathlib import Path

from huggingface_hub import snapshot_download

from scripts.stage_merged import push_private, stage


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--merged-dir", required=True)
    ap.add_argument("--min-pixels", type=int, default=262144)
    args = ap.parse_args()
    d = Path(args.merged_dir)
    base = snapshot_download("Qwen/Qwen3-VL-2B-Instruct", local_files_only=True)
    pre = d / "preprocessor_config.json"
    pre.write_bytes((Path(base) / "preprocessor_config.json").read_bytes())
    repo = f"ThutXiDauOngBeLac/r-{secrets.token_hex(4)}"
    stats = stage(d, base, repo)  # every file must equal vanilla before the one change below
    cfg = json.loads(pre.read_text(encoding="utf-8"))
    cfg["size"]["shortest_edge"] = args.min_pixels
    pre.write_text(json.dumps(cfg, indent=4), encoding="utf-8")
    push_private(d, repo)
    print(json.dumps({"repo": repo, "private": True, "size": cfg["size"], **stats}))


if __name__ == "__main__":
    main()
