"""Tests for eval_local sibling .records.jsonl output and A/B compare_runs regression gate."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.eval.compare_runs import compare_run_records, format_comparison_report
from src.eval_local import evaluate_dataset


class TestCompareRuns(unittest.TestCase):
    def test_eval_local_writes_sibling_records_and_compare_detects_diffs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_path = root / "mini_val.jsonl"
            samples = [
                {
                    "sample_id": "s1_p1",
                    "task": "part1_schema_guided",
                    "image_path": "",
                    "schema_json": '{"mst":"string | null","note":"string | null"}',
                    "ground_truth_json": '{"mst":"0312345678","note":null}',
                    "domain": "test_dom",
                    "difficulty": "L1",
                    "challenges": ["null_fields"],
                },
                {
                    "sample_id": "s2_p2",
                    "task": "part2_schema_induction",
                    "image_path": "",
                    "schema_json": "",
                    "ground_truth_json": '{"so_hd":"HD-01","tong_cong":"50,000 đ"}',
                    "domain": "test_dom",
                    "difficulty": "L2",
                    "challenges": [],
                },
            ]
            ds_path.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in samples) + "\n", encoding="utf-8")

            # Run A: s1 hallucinates note, s2 is exact
            pred_a = root / "pred_a.jsonl"
            pred_a.write_text(
                "\n".join(
                    [
                        json.dumps({"sample_id": "s1_p1", "raw_output": '{"mst":"0312345678","note":"Không"}'}),
                        json.dumps({"sample_id": "s2_p2", "raw_output": '{"so_hd":"HD-01","tong_cong":"50,000 đ"}'}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            # Run B: s1 fixes note (improved), s2 has wrong key (regressed)
            pred_b = root / "pred_b.jsonl"
            pred_b.write_text(
                "\n".join(
                    [
                        json.dumps({"sample_id": "s1_p1", "raw_output": '{"mst":"0312345678","note":null}'}),
                        json.dumps({"sample_id": "s2_p2", "raw_output": '{"so_hoa_don":"HD-01","tong_cong":"50,000 đ"}'}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            rep_a_path = root / "rep_a.json"
            rep_b_path = root / "rep_b.json"
            evaluate_dataset(str(ds_path), backend="precomputed", predictions_file=str(pred_a), report_out=str(rep_a_path))
            evaluate_dataset(str(ds_path), backend="precomputed", predictions_file=str(pred_b), report_out=str(rep_b_path))

            rec_a_path = root / "rep_a.records.jsonl"
            rec_b_path = root / "rep_b.records.jsonl"
            self.assertTrue(rec_a_path.exists())
            self.assertTrue(rec_b_path.exists())

            rec_a = [json.loads(line) for line in rec_a_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            rec_b = [json.loads(line) for line in rec_b_path.read_text(encoding="utf-8").splitlines() if line.strip()]

            comp = compare_run_records(rec_a, rec_b, label_a="runA", label_b="runB")
            self.assertEqual(comp["aligned_samples"], 2)
            self.assertEqual(comp["counts"]["improved"], 1)
            self.assertEqual(comp["counts"]["regressed"], 1)
            self.assertEqual(comp["counts"]["unchanged"], 0)
            self.assertGreater(comp["deltas"]["score_p1"], 0.0)
            self.assertLess(comp["deltas"]["score_p2"], 0.0)
            self.assertIn("A/B RUN COMPARISON", format_comparison_report(comp))

            # CLI gate check: --max-regressions 0 should fail (exit 1) when 1 sample regressed
            proc_fail = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.eval.compare_runs",
                    "--run-a",
                    str(rec_a_path),
                    "--run-b",
                    str(rec_b_path),
                    "--max-regressions",
                    "0",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_fail.returncode, 1)


if __name__ == "__main__":
    unittest.main()
