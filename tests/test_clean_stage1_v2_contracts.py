from __future__ import annotations

import ast
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from experiments_paper.scripts import build_clean_stage1_v2_features as builder
from experiments_paper.scripts import run_clean_stage1_v2 as runner


class CleanStage1V2ContractTests(unittest.TestCase):
    def _axis_row(self):
        return {
            "recording_id": "toy", "char_index": "0", "char": "甲",
            "start_sec": "0", "end_sec": "0.1",
            "parent_segment_char_count": "1", "parent_segment_duration_sec": "0.1",
        }

    def _built(self):
        columns, schema_hash = builder.schema_for("structural_only")
        rows = builder.build_structural_rows([self._axis_row()], "toy", schema_hash, "config", "audio", "axis")
        return columns, schema_hash, rows

    def _write_csv(self, path: Path, fields: list[str], rows: list[dict]):
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader(); writer.writerows(rows)

    def test_forbidden_historical_identifiers_are_exact_and_complete(self):
        forbidden = [
            "gold_role", "assignment_role", "pred_label_frame_conservative",
            "activity_probability_A", "activity_probability_B", "activity_probability_D",
            "activity_probability_NON_ABD", "fallback_role_onehot", "gold_prototype",
            "parent-fallback-onehot",
        ]
        with self.assertRaisesRegex(ValueError, "FORBIDDEN_SUPERVISED_FEATURE_DETECTED") as caught:
            builder.reject_forbidden_identifiers(forbidden)
        for name in forbidden:
            self.assertIn(name, str(caught.exception))
        builder.reject_forbidden_identifiers(["gold_roleplay_duration", "activity_probability_entropy"])

    def test_forbidden_config_and_artifact_schema_are_checked(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            config = root / "config.json"; config.write_text(json.dumps({"features": ["fallback_role_A"]}), encoding="utf-8")
            artifact = root / "artifact.json"; artifact.write_text(json.dumps({"ordered_features": ["gold_prototype"]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fallback_role_A"):
                builder.validate_identifier_sources(config, [], None)
            with self.assertRaisesRegex(ValueError, "gold_prototype"):
                builder.validate_identifier_sources(None, [], artifact)
            with self.assertRaisesRegex(ValueError, "role_target"):
                builder.validate_identifier_sources(None, ["role_target"], None)

    def test_forbidden_axis_fails_before_output_is_written(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); axis = root / "axis.csv"; output = root / "features.csv"
            fields = builder.REQUIRED_AXIS_COLUMNS + ["gold_role"]
            row = self._axis_row(); row["gold_role"] = "A"
            self._write_csv(axis, fields, [row])
            result = subprocess.run([
                sys.executable, "experiments_paper/scripts/build_clean_stage1_v2_features.py",
                "--feature-set", "structural_only", "--recording-id", "toy",
                "--char-axis", str(axis), "--output", str(output),
            ], text=True, capture_output=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("FORBIDDEN_SUPERVISED_FEATURE_DETECTED", result.stderr + result.stdout)
            self.assertFalse(output.exists())

    def test_schema_hash_and_structural_rows_are_stable(self):
        columns1, hash1 = builder.schema_for("structural_only")
        columns2, hash2 = builder.schema_for("structural_only")
        self.assertEqual((columns1, hash1), (columns2, hash2))
        args = ([self._axis_row()], "toy", hash1, "config", "audio", "axis")
        rows = builder.build_structural_rows(*args)
        self.assertEqual(rows, builder.build_structural_rows(*args))
        self.assertEqual(rows[0]["method_status"], builder.METHOD_STATUS)
        self.assertEqual(rows[0]["rows_dropped"], 0)
        self.assertEqual(set(json.loads(rows[0]["missing_value_count_by_feature"]).values()), {0})

    def test_exact_order_missing_extra_and_duplicate_columns_fail(self):
        expected = list(builder.REQUIRED_AXIS_COLUMNS)
        builder.validate_exact_columns(expected, expected, "axis")
        cases = [
            list(reversed(expected)), expected[:-1], expected + ["extra"], expected + [expected[-1]],
        ]
        messages = ["FEATURE_COLUMN_ORDER_MISMATCH", "FEATURE_COLUMN_ORDER_MISMATCH", "FEATURE_COLUMN_ORDER_MISMATCH", "DUPLICATE_FEATURE_COLUMNS"]
        for actual, message in zip(cases, messages):
            with self.subTest(actual=actual), self.assertRaisesRegex(ValueError, message):
                builder.validate_exact_columns(actual, expected, "axis")

    def test_schema_hash_dtype_version_and_missing_policy_fail_closed(self):
        columns, schema_hash, rows = self._built()
        builder.validate_materialized_rows(rows, columns, schema_hash)
        mutations = [
            ("feature_schema_hash", "bad", "FEATURE_SCHEMA_HASH_MISMATCH"),
            ("feature_schema_version", "bad", "FEATURE_SCHEMA_VERSION_MISMATCH"),
            ("f_char_duration_sec", "not-a-float", "FEATURE_DTYPE_MISMATCH"),
            ("missing_value_policy_version", "", "MISSING_VALUE_POLICY_UNDECLARED"),
        ]
        for key, value, message in mutations:
            changed = [dict(rows[0])]; changed[0][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                builder.validate_materialized_rows(changed, columns, schema_hash)

    def test_missing_required_values_are_fatal_and_no_rows_drop(self):
        columns, schema_hash, rows = self._built()
        axis = self._axis_row(); axis["char"] = ""
        with self.assertRaisesRegex(ValueError, "MISSING_REQUIRED_VALUE"):
            builder.build_structural_rows([axis], "toy", schema_hash, "config", "audio", "axis")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["rows_dropped"], 0)
        for feature in builder.FEATURE_SETS["structural_only"]:
            self.assertNotEqual(rows[0][feature], "")

    def test_feature_set_allowlist_and_blocked_extractors(self):
        builder.schema_for("structural_only")
        with self.assertRaisesRegex(ValueError, "UNKNOWN_FEATURE_SET"):
            builder.schema_for("unknown")
        for feature_set, status in builder.BLOCKED_FEATURE_SET_STATUS.items():
            with self.subTest(feature_set=feature_set), self.assertRaisesRegex(RuntimeError, status):
                builder.schema_for(feature_set)

    def test_structural_only_cli_dry_run_materializes_exact_schema(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); axis = root / "axis.csv"; output = root / "features.csv"
            self._write_csv(axis, builder.REQUIRED_AXIS_COLUMNS, [self._axis_row()])
            result = subprocess.run([
                sys.executable, "experiments_paper/scripts/build_clean_stage1_v2_features.py",
                "--feature-set", "structural_only", "--recording-id", "toy",
                "--char-axis", str(axis), "--output", str(output),
            ], text=True, capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(builder.METHOD_STATUS, result.stdout)
            with output.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle); self.assertEqual(list(reader.fieldnames or []), builder.schema_for("structural_only")[0])

    def test_runner_mode_train_and_missing_artifact_guards(self):
        base = [sys.executable, "experiments_paper/scripts/run_clean_stage1_v2.py"]
        missing_mode = subprocess.run(base, text=True, capture_output=True, check=False)
        self.assertNotEqual(missing_mode.returncode, 0); self.assertIn("--mode", missing_mode.stderr)
        unknown = subprocess.run(base + ["--mode", "unknown"], text=True, capture_output=True, check=False)
        self.assertNotEqual(unknown.returncode, 0); self.assertIn("invalid choice", unknown.stderr)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); checkpoint = root / "checkpoint.bin"
            train = subprocess.run(base + ["--mode", "train", "--artifact-manifest", str(checkpoint)], text=True, capture_output=True, check=False)
            self.assertNotEqual(train.returncode, 0); self.assertIn("CLEAN_STAGE1_V2_TRAINING_NOT_AUTHORIZED", train.stderr + train.stdout)
            self.assertFalse(checkpoint.exists())
            infer = subprocess.run(base + ["--mode", "inference"], text=True, capture_output=True, check=False)
            self.assertNotEqual(infer.returncode, 0); self.assertIn("CLEAN_STAGE1_V2_FROZEN_ARTIFACT_NOT_AVAILABLE", infer.stderr + infer.stdout)

    def test_runner_rejects_toy_wrong_type_and_incomplete_provenance(self):
        required = {key: "x" for key in runner.REQUIRED_ARTIFACT_FIELDS}
        required.update({
            "artifact_type": "clean_stage1_v2", "artifact_origin": "toy_test",
            "method_status": "frozen_trained_model", "label_mapping": ["A", "B", "D", "NON_ABD"],
        })
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "manifest.json"
            path.write_text(json.dumps(required), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "toy_test artifact"):
                runner.validate_frozen_artifact(path)
            wrong = dict(required); wrong["artifact_origin"] = "real_training"; wrong["artifact_type"] = "historical_stage1"
            path.write_text(json.dumps(wrong), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "artifact_type"):
                runner.validate_frozen_artifact(path)
            incomplete = dict(required); incomplete.pop("training_code_hash")
            path.write_text(json.dumps(incomplete), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing"):
                runner.validate_frozen_artifact(path)

    def test_runner_model_artifact_hash_guard(self):
        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "model.bin"; model.write_bytes(b"contract-only-bytes")
            import hashlib
            runner.validate_model_artifact(model, hashlib.sha256(model.read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                runner.validate_model_artifact(model, "0" * 64)
            with self.assertRaisesRegex(SystemExit, "CLEAN_STAGE1_V2_FROZEN_ARTIFACT_NOT_AVAILABLE"):
                runner.validate_model_artifact(Path(td) / "missing.bin", "0" * 64)

    def test_runner_feature_file_exact_schema_and_row_metadata(self):
        columns, schema_hash, rows = self._built()
        manifest = {
            "feature_set_name": "structural_only", "feature_schema_version": builder.VERSION,
            "ordered_feature_names": builder.FEATURE_SETS["structural_only"],
            "feature_schema_hash": schema_hash, "feature_dtypes": builder.FEATURE_DTYPES,
            "missing_value_policy": builder.MISSING_VALUE_POLICY,
            "missing_value_policy_version": builder.MISSING_VALUE_POLICY_VERSION,
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "features.csv"
            self._write_csv(path, columns, rows)
            self.assertEqual(runner.validate_feature_file(path, manifest), 1)
            reordered = list(columns); reordered[5], reordered[6] = reordered[6], reordered[5]
            self._write_csv(path, reordered, rows)
            with self.assertRaisesRegex(ValueError, "FEATURE_COLUMN_ORDER_MISMATCH"):
                runner.validate_feature_file(path, manifest)
            changed = [dict(rows[0])]; changed[0]["feature_dtypes"] = json.dumps({"bad": "float64"})
            self._write_csv(path, columns, changed)
            with self.assertRaisesRegex(ValueError, "FEATURE_DTYPE_MISMATCH"):
                runner.validate_feature_file(path, manifest)

    def test_runner_status_no_training_and_module_isolation(self):
        self.assertEqual(runner.STATUS, {
            "method_status": "clean_stage1_v2_design_and_schema_only",
            "training_status": "not_authorized",
            "inference_status": "blocked_by_missing_frozen_artifact",
        })
        sources = {
            name: Path(name).read_text(encoding="utf-8-sig") for name in [
                "experiments_paper/scripts/build_clean_stage1_v2_features.py",
                "experiments_paper/scripts/run_clean_stage1_v2.py",
            ]
        }
        for name, source in sources.items():
            tree = ast.parse(source)
            forbidden_calls = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    call = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id if isinstance(node.func, ast.Name) else ""
                    if call in {"fit", "partial_fit", "train", "train_reproduce", "train_emission_model"}:
                        forbidden_calls.append(call)
            self.assertEqual(forbidden_calls, [], name)
            lowered = source.lower()
            for forbidden_module in ["tfstep", "run_stage1_frozen_feature_inference", "prepare_new_gt_batch", "reviewed_eaf"]:
                self.assertNotIn(forbidden_module, lowered)
        combined = "\n".join(sources.values())
        self.assertNotIn("historical_feature_boundary_baseline", combined)
        self.assertNotIn("trained_clean_stage1_v2", combined)


if __name__ == "__main__": unittest.main()
