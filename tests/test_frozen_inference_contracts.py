from __future__ import annotations

import ast
import csv
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments_paper.scripts import run_stage1_frozen_feature_inference as stage1
from experiments_paper.scripts.tfstep_frozen_artifacts import (
    ToyProbabilityClassifier,
    load_bundle,
    save_bundle,
)


TOY_CONFIG = {
    "switch_penalty": 0.45, "boundary_gain": 0.85, "stay_bonus": 0.08,
    "d_emission_boost": 1.2, "d_prior_scale": 1.0, "d_threshold": 0.0,
    "d_mode": "full", "d_enter_boundary_min": 0.25,
    "d_weak_enter_penalty": 0.2, "d_exit_boundary_min": 0.25,
    "d_exit_penalty": 0.3,
}


class _TensorSignature:
    def __init__(self, shape):
        self.shape = shape
        self.dtype = "torch.float32"


def _valid_payload():
    return {
        "state_dict": {name: _TensorSignature(shape) for name, shape in stage1.EXPECTED_STATE_SHAPES.items()},
        "config": {"feat_dim": 15, "hidden_dim": 96, "label_set": stage1.EXPECTED_LABEL_ORDER},
        "label_to_idx": dict(stage1.EXPECTED_LABEL_TO_IDX),
        "idx_to_label": {value: key for key, value in stage1.EXPECTED_LABEL_TO_IDX.items()},
    }


class FrozenInferenceContractTests(unittest.TestCase):
    def _write_features(self, root: Path, fields, row):
        path = root / "features.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader(); writer.writerow(row)
        return path

    def test_stage1_has_no_training_call_or_gold_requirement(self):
        source = Path("experiments_paper/scripts/run_stage1_frozen_feature_inference.py").read_text(encoding="utf-8-sig")
        tree = ast.parse(source)
        calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id if isinstance(node.func, ast.Name) else ""
                if name in {"fit", "partial_fit", "train", "train_reproduce", "train_emission_model"}:
                    calls.append(name)
        self.assertEqual(calls, [])
        self.assertNotIn("reviewed_eaf", source.lower())
        self.assertIn("FORBIDDEN_INPUT_COLUMNS", source)

    def test_stage1_feature_dimension_order_and_hash_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            valid = {name: "0" for name in stage1.META + stage1.FEATURES}
            valid.update({"sample_id": "r", "session_id": "s", "sequence_id": "q", "char_index": "0", "char": "x", "start_sec": "0", "end_sec": "1", "feature_schema_hash": stage1.FEATURE_SCHEMA_HASH})
            self.assertEqual(len(stage1.FEATURES), 15)
            self.assertEqual(stage1.read_features(self._write_features(root, stage1.META + stage1.FEATURES + ["feature_schema_hash"], valid))[0]["char"], "x")
            with self.assertRaisesRegex(ValueError, "column order/schema"):
                stage1.read_features(self._write_features(root, stage1.META + stage1.FEATURES[:-1] + ["feature_schema_hash"], valid))
            wrong_order = stage1.META + list(reversed(stage1.FEATURES)) + ["feature_schema_hash"]
            with self.assertRaisesRegex(ValueError, "column order/schema"):
                stage1.read_features(self._write_features(root, wrong_order, valid))
            bad_hash = dict(valid); bad_hash["feature_schema_hash"] = "bad"
            with self.assertRaisesRegex(ValueError, "schema hash mismatch"):
                stage1.read_features(self._write_features(root, stage1.META + stage1.FEATURES + ["feature_schema_hash"], bad_hash))

    def test_stage1_fold_label_order_fails_closed_without_real_weights(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = [root / f"stage1_fold{i}.pt" for i in range(5)]
            for path in paths: path.touch()
            payloads = {str(path): _valid_payload() for path in paths}
            payloads[str(paths[-1])]["label_to_idx"] = {"A": 0, "B": 1, "D": 3, "OTHER": 2}
            fake_torch = types.SimpleNamespace(load=lambda path, map_location: payloads[str(path)])
            with patch.dict(sys.modules, {"torch": fake_torch}):
                with self.assertRaisesRegex(ValueError, "label order"):
                    stage1.load_artifacts(root, load_weights=False)

    def test_stage1_ensemble_tie_order_and_status_contract(self):
        self.assertEqual(stage1.majority_vote(["A", "B", "D", "OTHER"]), "A")
        self.assertEqual(stage1.majority_vote(["B", "D", "OTHER", "B", "D", "OTHER"]), "B")
        self.assertEqual(stage1.METHOD_STATUS["method_status"], "historical_feature_boundary_baseline")
        self.assertEqual(stage1.METHOD_STATUS["checkpoint_status"], "complete_for_precomputed_feature_inference")
        self.assertNotIn("clean_anchor", json.dumps(stage1.METHOD_STATUS))
        self.assertNotIn("deployable_baseline", json.dumps(stage1.METHOD_STATUS))

    def test_tfstep_toy_artifact_roundtrip_origin_and_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            save_bundle(root, ToyProbabilityClassifier(), TOY_CONFIG, ["toy_train"], {}, "toy", "toy_test")
            manifest, classifier = load_bundle(root, allow_toy=True)
            self.assertEqual(manifest["artifact_origin"], "toy_test")
            self.assertEqual(classifier.predict_proba([[0] * 15]).shape, (1, 4))
            with self.assertRaisesRegex(ValueError, "toy artifact"):
                load_bundle(root, allow_toy=False)
            result = subprocess.run([
                sys.executable, "experiments_paper/scripts/run_frozen_tfstep_db_inference.py",
                "--artifact-dir", str(root), "--validate-only",
            ], text=True, capture_output=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("toy artifact", result.stderr + result.stdout)

    def test_tfstep_missing_checkpoint_and_manifest_guards_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            result = subprocess.run([
                sys.executable, "experiments_paper/scripts/run_frozen_tfstep_db_inference.py",
                "--artifact-dir", str(root), "--validate-only",
            ], text=True, capture_output=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("FROZEN_TFSTEP_CHECKPOINT_NOT_AVAILABLE", result.stderr + result.stdout)
            save_bundle(root, ToyProbabilityClassifier(), TOY_CONFIG, ["toy_train"], {}, "toy", "toy_test")
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            for key, value, message in [
                ("feature_schema_hash", "wrong", "schema hash"),
                ("feature_columns", ["wrong"], "feature order"),
                ("label_to_idx", {"A": 0}, "label order"),
            ]:
                changed = dict(manifest); changed[key] = value
                manifest_path.write_text(json.dumps(changed), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    load_bundle(root, allow_toy=True)
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def test_tfstep_entry_has_no_training_or_gold_dependencies(self):
        source = Path("experiments_paper/scripts/run_frozen_tfstep_db_inference.py").read_text(encoding="utf-8-sig")
        tree = ast.parse(source)
        calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id if isinstance(node.func, ast.Name) else ""
                if name in {"fit", "partial_fit", "train", "train_reproduce", "train_emission_model"}:
                    calls.append(name)
        self.assertEqual(calls, [])
        self.assertNotIn("run_tfstep_db_fold_safe_transition_decode", source)
        self.assertIn("FORBIDDEN", source)
        self.assertNotIn("reviewed_eaf", source.lower())


if __name__ == "__main__":
    unittest.main()
