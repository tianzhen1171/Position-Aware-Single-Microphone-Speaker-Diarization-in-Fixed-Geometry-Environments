from __future__ import annotations

import ast
import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from experiments_paper.scripts import aggregate_batch_results as aggregation
from experiments_paper.scripts import build_clean_stage1_v2_features as clean_v2
from experiments_paper.scripts import freeze_session_splits as splits
from experiments_paper.scripts import prepare_new_gt_batch as ingestion
from experiments_paper.scripts import run_role_evidence_chain_batch as batch
from experiments_paper.scripts import run_stage1_frozen_feature_inference as historical_stage1
from experiments_paper.scripts.materialize_recording_atomic_timeline import materialize


class CrossModuleReliabilityContractTests(unittest.TestCase):
    def setUp(self):
        self.policy = ingestion.load_label_policy(ingestion.DEFAULT_POLICY)
        self.policy_hash = hashlib.sha256(ingestion.DEFAULT_POLICY.read_bytes()).hexdigest()

    def _ingestion_row(self):
        row = {field: "0" for field in ingestion.FIELDS}
        row.update({
            "manifest_schema_version": ingestion.MANIFEST_SCHEMA_VERSION,
            "recording_id": "r1", "session_id": "r1", "source_recording_id": "r1",
            "derivation_group_id": "r1", "audio_sha256": "a" * 64,
            "duration_sec": "10", "duration_status": "verified",
            "label_policy_hash": self.policy_hash,
            "label_policy_status": "confirmed_current_policy",
            "ready_for_split": "true", "fatal_blocker_count": "0", "warning_count": "0",
            "total_segment_count": "1", "A_count": "1", "A_duration_sec": "1",
            "B_count": "0", "B_duration_sec": "0", "D_count": "0", "D_duration_sec": "0",
            "NON_ABD_count": "0", "NON_ABD_duration_sec": "0",
            "MULTI_OVERLAP_count": "0", "MULTI_OVERLAP_duration_sec": "0",
        })
        return row

    def _formal_result(self, recording_id="r1", mapping_mode="non_oracle", status="formal_valid"):
        row = {
            "recording_id": recording_id, "method_name": "m", "result_status": status,
            "evaluation_protocol_version": "recording_atomic_v1",
            "label_policy_hash": self.policy_hash, "split_hash": "split",
            "config_hash": "config", "evaluated_duration_sec": "1",
            "mapping_mode": mapping_mode, "diarization_mode": "regular",
            "label_set": "A|B|D|NON_ABD",
        }
        row.update({metric: "0.5" for metric in aggregation.METRICS})
        return row

    def test_status_strings_match_committed_capabilities(self):
        self.assertEqual(historical_stage1.METHOD_STATUS, {
            "method_status": "historical_feature_boundary_baseline",
            "checkpoint_status": "complete_for_precomputed_feature_inference",
            "full_chain_status": "diagnostic_only_due_to_supervised_feature_dependency",
            "raw_feature_production_status": "blocked_by_supervised_feature_provenance",
        })
        self.assertEqual(clean_v2.METHOD_STATUS, "clean_stage1_v2_design_and_schema_only")
        self.assertEqual(batch.RUNNER_STATUS, "safe_plan_validator_only")
        self.assertNotIn("trained", clean_v2.METHOD_STATUS)
        self.assertNotIn("ready", clean_v2.METHOD_STATUS)

    def test_policy_semantics_match_ingestion_and_atomic_materialization(self):
        expected = {
            "OTH": "NON_ABD", "OTHER": "NON_ABD", "MULTI": "MULTI_OVERLAP",
            "MIX": "MULTI_OVERLAP", "": "INVALID_UNSCORED",
        }
        for raw, normalized in expected.items():
            with self.subTest(raw=raw):
                self.assertEqual(ingestion.normalize_label(raw, self.policy)[0], normalized)
        rows = materialize(
            [
                {"sample_id": "r", "start_sec": "0", "end_sec": "1", "gold_label": "MULTI"},
                {"sample_id": "r", "start_sec": "1", "end_sec": "2", "gold_label": ""},
                {"sample_id": "r", "start_sec": "2", "end_sec": "3", "gold_label": "NON_ABD"},
            ],
            [{"sample_id": "r", "start_sec": "0", "end_sec": "3", "pred_label": "OTH"}],
        )
        self.assertEqual(rows[0]["gold_active_labels"], "MULTI_OVERLAP")
        self.assertEqual(rows[1]["gold_active_labels"], "INVALID_UNSCORED")
        self.assertEqual(rows[2]["pred_active_labels"], "NON_ABD")

    def test_c_is_fatal_in_ingestion_and_materialization(self):
        normalized, fatal = ingestion.normalize_label("C", self.policy)
        self.assertEqual(normalized, "INVALID_UNKNOWN_LABEL"); self.assertTrue(fatal)
        audit = ingestion.audit_segments([
            {"segment_id": "c", "start_sec": 0, "end_sec": 1, "label": "C", "text": "x"}
        ], self.policy, 1.0)
        self.assertTrue(audit["fatal_blockers"])
        with self.assertRaisesRegex(ValueError, "contains C"):
            materialize(
                [{"sample_id": "r", "start_sec": "0", "end_sec": "1", "gold_label": "C"}],
                [{"sample_id": "r", "start_sec": "0", "end_sec": "1", "pred_label": "A"}],
            )

    def test_policy_hash_propagates_through_split_plan_and_aggregation(self):
        split_rows, summary = splits.build_split([self._ingestion_row()], 20260710, .6, .2)
        self.assertEqual(summary["label_policy_hash"], self.policy_hash)
        plan = batch.build_plan(split_rows, [{
            "method_name": "stage1_frozen", "adapter_path": "run_stage1_frozen_feature_inference.py",
            "enabled": "true", "method_status": "inference_adapter_available",
            "method_version": "v1", "config_hash": "config",
        }], Path("planned"), "split")
        self.assertEqual(plan[0]["label_policy_hash"], self.policy_hash)
        aggregate = aggregation.aggregate([self._formal_result()])[0]
        self.assertEqual(aggregate["label_policy_hash"], self.policy_hash)

    def test_nonformal_states_never_enter_formal_aggregation(self):
        for status in ("toy", "schema_only", "diagnostic", "stale", "blocked", "invalid"):
            with self.subTest(status=status), self.assertRaises(ValueError):
                aggregation.aggregate([self._formal_result(status=status)], "formal")
        toy = aggregation.aggregate([self._formal_result(status="toy")], "toy")[0]
        self.assertEqual(toy["aggregation_status"], "toy_contract_only")

    def test_oracle_and_non_oracle_are_separate_aggregation_groups(self):
        rows = [self._formal_result("r1"), self._formal_result("r2", "oracle_upper_bound")]
        output = aggregation.aggregate(rows)
        self.assertEqual(len(output), 2)
        self.assertEqual({row["mapping_mode"] for row in output}, {"non_oracle", "oracle_upper_bound"})

    def test_tfstep_missing_artifact_fails_without_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            result = subprocess.run([
                sys.executable, "experiments_paper/scripts/run_frozen_tfstep_db_inference.py",
                "--artifact-dir", td, "--validate-only",
            ], text=True, capture_output=True, check=False)
            self.assertEqual(list(Path(td).iterdir()), [])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("FROZEN_TFSTEP_CHECKPOINT_NOT_AVAILABLE", result.stderr + result.stdout)

    def test_batch_and_clean_v2_have_no_training_or_model_execution_path(self):
        paths = [
            Path("experiments_paper/scripts/run_role_evidence_chain_batch.py"),
            Path("experiments_paper/scripts/run_clean_stage1_v2.py"),
            Path("experiments_paper/scripts/run_frozen_tfstep_db_inference.py"),
        ]
        forbidden = []
        for path in paths:
            source = path.read_text(encoding="utf-8-sig")
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call): continue
                name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id if isinstance(node.func, ast.Name) else ""
                if name in {"fit", "partial_fit", "train", "train_reproduce", "train_emission_model", "Popen", "system"}:
                    forbidden.append((path.name, name))
            if path.name == "run_role_evidence_chain_batch.py":
                self.assertNotIn("subprocess", source)
        self.assertEqual(forbidden, [])

    def test_suite_has_no_external_runtime_dependencies(self):
        source = Path(__file__).read_text(encoding="utf-8-sig")
        tree = ast.parse(source)
        imported = {
            alias.name.split(".")[0]
            for node in ast.walk(tree) if isinstance(node, ast.Import)
            for alias in node.names
        }
        self.assertNotIn("torch", imported)
        self.assertNotIn("cuda", imported)
        self.assertNotIn("transformers", imported)
        self.assertNotIn("pyannote", imported)


if __name__ == "__main__":
    unittest.main()
