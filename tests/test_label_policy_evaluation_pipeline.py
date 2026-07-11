from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from experiments_paper.baselines.evaluation.evaluate_role_evidence_chain import evaluate, validate_rows
from experiments_paper.scripts.convert_eaf_to_annotations import normalize_label as normalize_eaf
from experiments_paper.scripts.convert_manual_gt_to_char_gt import norm_label as normalize_char_gt
from experiments_paper.scripts.materialize_recording_atomic_timeline import materialize
from experiments_paper.scripts.normalize_group_annotations import normalize_label as normalize_group


class CanonicalLabelEvaluationPipelineTests(unittest.TestCase):
    def test_converter_policy_and_c_audit_evidence(self):
        self.assertEqual(normalize_eaf("C")[0], "INVALID_UNKNOWN_LABEL")
        self.assertEqual(normalize_eaf("C")[1], "invalid")
        self.assertEqual(normalize_eaf("OTH")[0], "NON_ABD")
        self.assertEqual(normalize_eaf("OTHER")[0], "NON_ABD")
        self.assertEqual(normalize_eaf("MULTI")[0], "MULTI_OVERLAP")
        self.assertEqual(normalize_eaf("")[0], "INVALID_UNSCORED")
        self.assertEqual(normalize_char_gt("OTH"), "NON_ABD")
        self.assertEqual(normalize_group("MIX")[0], "MULTI_OVERLAP")

    def test_c_fails_before_formal_materialization(self):
        with self.assertRaisesRegex(ValueError, "contains C"):
            materialize(
                [{"sample_id": "r1", "start_sec": "0", "end_sec": "1", "gold_label": "C"}],
                [{"sample_id": "r1", "start_sec": "0", "end_sec": "1", "pred_label": "A"}],
            )

    def test_multi_empty_coverage_and_half_open_timeline(self):
        rows = materialize(
            [
                {"sample_id": "r1", "start_sec": "0", "end_sec": "1", "gold_label": "MULTI"},
                {"sample_id": "r1", "start_sec": "1", "end_sec": "2", "gold_label": ""},
                {"sample_id": "r1", "start_sec": "2", "end_sec": "3", "gold_label": "A"},
            ],
            [{"sample_id": "r1", "start_sec": "0", "end_sec": "3", "pred_label": "A"}],
        )
        self.assertEqual([(r["start_sec"], r["end_sec"]) for r in rows], [
            ("0.000000", "1.000000"), ("1.000000", "2.000000"), ("2.000000", "3.000000")
        ])
        self.assertEqual(rows[0]["gold_active_labels"], "MULTI_OVERLAP")
        self.assertEqual(rows[0]["evaluation_status"], "excluded_multi")
        self.assertEqual(rows[1]["gold_active_labels"], "INVALID_UNSCORED")
        validate_rows(rows)
        metrics, _, _ = evaluate(rows)
        self.assertEqual(metrics["total_duration_sec"], 3.0)
        self.assertEqual(metrics["evaluated_single_label_duration_sec"], 1.0)
        self.assertEqual(metrics["excluded_multi_overlap_duration_sec"], 1.0)
        self.assertEqual(metrics["excluded_invalid_duration_sec"], 1.0)
        self.assertAlmostEqual(metrics["evaluation_coverage"], 1.0 / 3.0)

    def test_recordings_are_independent_and_duration_not_duplicated(self):
        rows = materialize(
            [
                {"sample_id": "r1", "start_sec": "0", "end_sec": "1", "gold_label": "A"},
                {"sample_id": "r2", "start_sec": "0", "end_sec": "2", "gold_label": "B"},
            ],
            [
                {"sample_id": "r1", "start_sec": "0", "end_sec": "1", "pred_label": "A"},
                {"sample_id": "r2", "start_sec": "0", "end_sec": "2", "pred_label": "B"},
            ],
        )
        self.assertEqual({r["session_id"] for r in rows}, {"r1", "r2"})
        self.assertEqual(sum(float(r["duration_sec"]) for r in rows), 3.0)

    def test_same_label_overlap_remains_explicit(self):
        rows = materialize(
            [
                {"sample_id": "r1", "start_sec": "0", "end_sec": "2", "gold_label": "A"},
                {"sample_id": "r1", "start_sec": "1", "end_sec": "3", "gold_label": "A"},
            ],
            [{"sample_id": "r1", "start_sec": "0", "end_sec": "3", "pred_label": "A"}],
        )
        self.assertEqual(rows[1]["gold_coverage_count"], "2")
        self.assertEqual(rows[1]["gold_status"], "overlap")
        self.assertEqual(rows[1]["evaluation_status"], "excluded_ambiguous")

    def test_evaluator_failure_writes_no_formal_results(self):
        rows = materialize(
            [{"sample_id": "r1", "start_sec": "0", "end_sec": "1", "gold_label": "A"}],
            [{"sample_id": "r1", "start_sec": "0", "end_sec": "1", "pred_label": "A"}],
        )
        rows[0].update({
            "gold_active_labels": "INVALID_UNKNOWN_LABEL", "gold_label": "",
            "evaluation_status": "excluded_invalid", "is_evaluable": "false",
        })
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); inp = root / "atomic.csv"
            with inp.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            outputs = [root / "metrics.csv", root / "duration.csv", root / "segments.csv"]
            result = subprocess.run([
                sys.executable, "experiments_paper/baselines/evaluation/evaluate_role_evidence_chain.py",
                "--input", str(inp), "--metrics-output", str(outputs[0]),
                "--confusion-duration-output", str(outputs[1]),
                "--confusion-segment-output", str(outputs[2]),
            ], text=True, capture_output=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(all(not path.exists() for path in outputs))


if __name__ == "__main__":
    unittest.main()
