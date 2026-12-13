"""Small tests for the Part-2 label-transliteration generator (Pillow fallback renderer, no browser)."""

import json
import random
import tempfile
import unittest
from pathlib import Path

from src.datagen.generate_p2_labels import (
    BANK,
    _all_labels,
    build_spec,
    generate_p2_labels,
    label_bank_stats,
)
from src.datagen.vi_faker import ViFaker
from src.eval.scorer import normalize_key
from collections import Counter

REQUIRED = {
    "sample_id", "task", "image_path", "schema_json", "ground_truth_json", "domain", "domain_group",
    "difficulty", "source", "challenges", "micro_think", "clean_image_path",
}


def _keys_of(gt: dict) -> set[str]:
    out = set()
    for k, v in gt.items():
        out.add(k)
        if isinstance(v, list):
            for row in v:
                out |= set(row)
    return out


class TestGenerateP2Labels(unittest.TestCase):
    def test_bank_size_and_topics(self) -> None:
        st = label_bank_stats()
        self.assertGreaterEqual(st["topics"], 30)
        self.assertGreaterEqual(st["distinct_keys"], 1200)
        for lbl in _all_labels():
            k = normalize_key(lbl)
            self.assertRegex(k, r"^[a-z0-9_]+$")
        self.assertEqual(set(BANK), set(BANK))

    def test_key_equals_transliteration_of_printed_label(self) -> None:
        fk = ViFaker(seed=3, split="train")
        rng = random.Random(3)
        usage: Counter = Counter()
        for i, topic in enumerate(sorted(BANK)):
            for kind in ("ht", "htf", "t", "none"):
                spec, printed = build_spec(topic, kind, fk, rng, usage, i)
                from src.datagen.domains import build_part2_gt

                gt = build_part2_gt(spec)
                json.loads(json.dumps(gt, ensure_ascii=False))
                labels = [f.label_vn for f in spec.flat_fields]
                if spec.table:
                    labels += [spec.table.title_vn] + [c for c, _ in spec.table.columns]
                self.assertEqual(sorted(labels), sorted(printed))
                self.assertGreaterEqual(len(printed), 5)
                self.assertLessEqual(len(printed), 15)
                expect = {normalize_key(x) for x in labels}
                expect |= {k for k in ("header_info", "document_title", "footer_note") if k in gt}
                self.assertEqual(_keys_of(gt) | {k for k, v in gt.items() if isinstance(v, list)}, expect)
                self.assertEqual(len(expect), len(labels) + len(expect & {"header_info", "document_title", "footer_note"}))
                self.assertEqual("header_info" in gt, kind in ("ht", "htf"))
                self.assertEqual("document_title" in gt, kind != "none")
                self.assertEqual("footer_note" in gt, kind == "htf")

    def test_generate_small_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "p2"
            s = generate_p2_labels(out_dir=out, n_docs=12, seed=7, use_playwright=False)
            self.assertEqual(s["rows"], 12)
            rows = [json.loads(x) for x in (out / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 12)
            printed = json.loads((out / "printed_labels.json").read_text(encoding="utf-8"))
            for r in rows:
                self.assertTrue(REQUIRED <= set(r), REQUIRED - set(r))
                self.assertEqual(r["source"], "synthetic_p2_labels")
                self.assertEqual(r["task"], "part2_schema_induction")
                self.assertEqual(r["schema_json"], "")
                self.assertTrue(Path(r["image_path"]).exists())
                self.assertTrue(Path(r["clean_image_path"]).exists())
                gt = json.loads(r["ground_truth_json"])
                self.assertIsInstance(gt, dict)
                # every printed label's key is in the GT and equals its transliteration
                for lbl in printed[r["sample_id"]]:
                    self.assertIn(normalize_key(lbl), _keys_of(gt) | set(gt))
                for k in _keys_of(gt):
                    self.assertRegex(k, r"^[a-z0-9_]+$")


if __name__ == "__main__":
    unittest.main()
