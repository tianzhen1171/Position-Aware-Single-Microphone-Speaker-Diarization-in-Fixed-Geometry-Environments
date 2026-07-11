from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

from experiments_paper.scripts import aggregate_batch_results as aggregator
from experiments_paper.scripts import freeze_session_splits as splitter
from experiments_paper.scripts import prepare_new_gt_batch as ingestion
from experiments_paper.scripts import run_role_evidence_chain_batch as batch


class IngestionSplitBatchContractTests(unittest.TestCase):
    def setUp(self):
        self.policy = ingestion.load_label_policy(ingestion.DEFAULT_POLICY)

    def _segment(self, label="A", start=0.0, end=1.0, text="text", segment_id="s1"):
        return {"label": label, "start_sec": start, "end_sec": end, "text": text, "segment_id": segment_id}

    def _manifest_row(self, recording_id: str, source=None, derivation=None, audio_hash=None):
        row = {field: "0" for field in ingestion.FIELDS}
        row.update({
            "manifest_schema_version": ingestion.MANIFEST_SCHEMA_VERSION,
            "recording_id": recording_id, "session_id": recording_id,
            "source_recording_id": source or recording_id, "derivation_group_id": derivation or source or recording_id,
            "audio_sha256": audio_hash or hashlib.sha256(recording_id.encode()).hexdigest(),
            "duration_sec": "10", "duration_status": "verified",
            "label_policy_hash": "policyhash", "label_policy_status": "confirmed_current_policy",
            "ready_for_split": "true", "fatal_blocker_count": "0", "warning_count": "0",
            "total_segment_count": "1", "A_count": "1", "A_duration_sec": "1",
            "B_count": "0", "B_duration_sec": "0", "D_count": "0", "D_duration_sec": "0",
            "NON_ABD_count": "0", "NON_ABD_duration_sec": "0",
            "MULTI_OVERLAP_count": "0", "MULTI_OVERLAP_duration_sec": "0",
        })
        return row

    def _result_row(self, recording_id="r1", duration="1", status="formal_valid"):
        row = {
            "recording_id": recording_id, "method_name": "m", "result_status": status,
            "evaluation_protocol_version": "p1", "label_policy_hash": "lp",
            "split_hash": "sp", "config_hash": "cfg", "evaluated_duration_sec": duration,
            "mapping_mode": "non_oracle", "diarization_mode": "regular", "label_set": "A|B|D|NON_ABD",
        }
        row.update({metric: "0.5" for metric in aggregator.METRICS})
        return row

    def _write_wav(self, path: Path, seconds: int = 2):
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1); handle.setsampwidth(2); handle.setframerate(8000)
            handle.writeframes(b"\0\0" * 8000 * seconds)

    def test_policy_source_hash_and_aliases(self):
        self.assertEqual(ingestion.normalize_label("OTH", self.policy), ("NON_ABD", False))
        self.assertEqual(ingestion.normalize_label("OTHER", self.policy), ("NON_ABD", False))
        self.assertEqual(ingestion.normalize_label("MULTI", self.policy), ("MULTI_OVERLAP", False))
        self.assertEqual(ingestion.normalize_label("MIX", self.policy), ("MULTI_OVERLAP", False))
        self.assertEqual(ingestion.normalize_label("", self.policy), ("INVALID_UNSCORED", False))
        self.assertEqual(ingestion.normalize_label("C", self.policy), ("INVALID_UNKNOWN_LABEL", True))
        self.assertEqual(len(ingestion.sha256_file(ingestion.DEFAULT_POLICY)), 64)

    def test_c_unknown_multi_empty_and_statistics(self):
        audit = ingestion.audit_segments([
            self._segment("C", 0, 1, segment_id="c"), self._segment("MULTI", 1, 3, segment_id="m"),
            self._segment("", 3, 4, segment_id="e"), self._segment("OTH", 4, 5, segment_id="o"),
        ], self.policy, 5.0)
        self.assertTrue(any(item.startswith("fatal_label:c") for item in audit["fatal_blockers"]))
        self.assertEqual(audit["counts"]["MULTI_OVERLAP"], 1)
        self.assertEqual(audit["durations"]["MULTI_OVERLAP"], 2)
        self.assertEqual(audit["counts"]["INVALID_UNSCORED"], 1)
        self.assertEqual(audit["counts"]["NON_ABD"], 1)
        self.assertEqual(audit["unknown_label_count"], 1)
        unknown = ingestion.audit_segments([self._segment("Z")], self.policy, 1.0)
        self.assertTrue(unknown["fatal_blockers"])

    def test_time_overlap_text_and_bounds_fail_closed(self):
        bad = ingestion.audit_segments([
            self._segment("A", -1, 1, segment_id="negative"),
            self._segment("A", 0, float("nan"), segment_id="nan"),
            self._segment("B", 2, 1, segment_id="reverse"),
            self._segment("A", 0, 2, text="", segment_id="empty"),
            self._segment("B", 1, 3, segment_id="overlap"),
            self._segment("D", 4, 6, segment_id="bounds"),
        ], self.policy, 5.0)
        self.assertEqual(bad["time_qc_status"], "blocked")
        self.assertEqual(bad["text_qc_status"], "blocked")
        self.assertEqual(bad["overlap_qc_status"], "blocked")
        self.assertGreater(bad["overlap_duration_sec"], 0)
        self.assertTrue(any("empty_text" in item for item in bad["fatal_blockers"]))

    def test_inventory_empty_duplicates_missing_and_source_immutability(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertEqual(ingestion.build_manifest(root, "*.wav", "*.eaf", "*.csv", "*.json"), [])
            first = root / "a" / "same.wav"; second = root / "b" / "same.wav"
            first.parent.mkdir(); second.parent.mkdir(); first.write_bytes(b"x"); second.write_bytes(b"y")
            with self.assertRaisesRegex(ValueError, "duplicate stem"):
                ingestion.by_stem([first, second])
            before = first.read_bytes()
            rows = ingestion.build_manifest(root, "a/*.wav", "", "", "")
            self.assertEqual(first.read_bytes(), before)
            self.assertTrue(all(row["ready_for_split"] == "false" for row in rows))
            self.assertTrue(all(row["ready_for_experiment"] == "false" for row in rows))

    def test_toy_ingestion_c_is_nonzero_and_output_root_conflict_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); raw = root / "raw"; raw.mkdir(); derived = root / "derived"
            audio = raw / "r.wav"; self._write_wav(audio)
            eaf = raw / "r.eaf"
            eaf.write_text('''<ANNOTATION_DOCUMENT><TIME_ORDER><TIME_SLOT TIME_SLOT_ID="t1" TIME_VALUE="0"/><TIME_SLOT TIME_SLOT_ID="t2" TIME_VALUE="1000"/></TIME_ORDER><TIER TIER_ID="role"><ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="a1" TIME_SLOT_REF1="t1" TIME_SLOT_REF2="t2" TEXT="speech"><ANNOTATION_VALUE>C</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION></TIER></ANNOTATION_DOCUMENT>''', encoding="utf-8")
            def command(output):
                return [sys.executable, "experiments_paper/scripts/prepare_new_gt_batch.py", "--batch-root", str(raw), "--output-root", str(output), "--audio-pattern", "*.wav", "--eaf-pattern", "*.eaf", "--asr-text-pattern", "", "--metadata-pattern", ""]
            before = (audio.read_bytes(), eaf.read_bytes())
            result = subprocess.run(command(derived), text=True, capture_output=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            with (derived / "NEW_GT_BATCH_MANIFEST.csv").open("r", encoding="utf-8-sig", newline="") as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["ready_for_split"], "false"); self.assertEqual(row["ready_for_experiment"], "false")
            self.assertIn("fatal_label:a1:C", row["blockers"])
            self.assertEqual((audio.read_bytes(), eaf.read_bytes()), before)
            conflict = subprocess.run(command(raw / "derived"), text=True, capture_output=True, check=False)
            self.assertNotEqual(conflict.returncode, 0); self.assertIn("OUTPUT_INPUT_PATH_CONFLICT", conflict.stderr + conflict.stdout)

    def test_split_qc_policy_and_lineage_guards(self):
        rows = [self._manifest_row("r1"), self._manifest_row("r2")]
        failed = [dict(rows[0])]; failed[0]["ready_for_split"] = "false"
        with self.assertRaisesRegex(ValueError, "QC/readiness"):
            splitter.build_split(failed, 1, .6, .2)
        _, audit_summary = splitter.build_split(failed, 1, .6, .2, allow_pending=True)
        self.assertEqual(audit_summary["split_status"], "audit_only_not_frozen")
        no_policy = [dict(rows[0])]; no_policy[0]["label_policy_hash"] = ""
        with self.assertRaisesRegex(ValueError, "policy"):
            splitter.build_split(no_policy, 1, .6, .2)
        unresolved = [dict(rows[0])]; unresolved[0]["source_recording_id"] = ""
        with self.assertRaisesRegex(ValueError, "lineage"):
            splitter.build_split(unresolved, 1, .6, .2)

    def test_split_groups_same_source_derivation_and_hash(self):
        rows = [
            self._manifest_row("r1", source="source"), self._manifest_row("r2", source="source"),
            self._manifest_row("r3", derivation="derived"), self._manifest_row("r4", derivation="derived"),
            self._manifest_row("r5", audio_hash="samehash"), self._manifest_row("r6", audio_hash="samehash"),
            self._manifest_row("r7"),
        ]
        split_rows, summary = splitter.build_split(rows, 7, .6, .2)
        assignment = {row["recording_id"]: row["split"] for row in split_rows}
        self.assertEqual(assignment["r1"], assignment["r2"])
        self.assertEqual(assignment["r3"], assignment["r4"])
        self.assertEqual(assignment["r5"], assignment["r6"])
        self.assertIn("MULTI_OVERLAP_duration_sec", summary["statistics"]["train"])
        self.assertIn("D_duration_ratio", summary["statistics"]["train"])

    def test_split_is_deterministic_and_formal_output_is_immutable(self):
        rows = [self._manifest_row(f"r{i}") for i in range(6)]
        first = splitter.build_split(rows, 20260710, .6, .2)
        second = splitter.build_split(rows, 20260710, .6, .2)
        self.assertEqual(first, second)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); manifest = root / "manifest.csv"; output = root / "split.csv"
            manifest.write_text("x", encoding="utf-8"); output.write_text("existing", encoding="utf-8")
            result = subprocess.run([sys.executable, "experiments_paper/scripts/freeze_session_splits.py", "--manifest", str(manifest), "--output", str(output)], text=True, capture_output=True, check=False)
            self.assertNotEqual(result.returncode, 0); self.assertEqual(output.read_text(encoding="utf-8"), "existing")

    def test_batch_plan_is_per_recording_and_never_executes(self):
        records = [{"recording_id": "r1", "split": "test", "audio_sha256": "h1", "label_policy_hash": "p"}, {"recording_id": "r2", "split": "test", "audio_sha256": "h2", "label_policy_hash": "p"}]
        methods = [
            {"method_name": "stage1_frozen", "adapter_path": "run_stage1_frozen_feature_inference.py", "enabled": "true", "method_status": "inference_adapter_available", "method_version": "v1", "config_hash": "c1"},
            {"method_name": "placeholder", "adapter_path": "", "enabled": "true", "method_status": "placeholder", "method_version": "v1", "config_hash": "c2"},
        ]
        plan = batch.build_plan(records, methods, Path("out"), "split")
        self.assertEqual(len(plan), 4)
        self.assertEqual(len({row["expected_output_dir"] for row in plan}), 4)
        self.assertTrue(all(row["plan_status"] not in {"completed", "inference_passed", "formal_result"} for row in plan))
        self.assertTrue(any(row["plan_status"] == "placeholder" for row in plan))
        self.assertEqual(batch.RUNNER_STATUS, "safe_plan_validator_only")

    def test_batch_resume_skip_and_training_runner_guards(self):
        records = [{"recording_id": "r", "split": "test", "audio_sha256": "h", "label_policy_hash": "p"}]
        method = [{"method_name": "stage1_frozen", "adapter_path": "run_stage1_frozen_feature_inference.py", "enabled": "true", "method_status": "inference_adapter_available", "method_version": "v1", "config_hash": "c"}]
        with self.assertRaisesRegex(ValueError, "CONFLICT"):
            batch.build_plan(records, method, Path("out"), "s", True, True, [])
        with self.assertRaisesRegex(ValueError, "PRIOR_RUN"):
            batch.build_plan(records, method, Path("out"), "s", True, False, None)
        invalid = batch.build_plan(records, method, Path("out"), "s", False, True, [{"run_id": "wrong"}])
        self.assertEqual(invalid[0]["plan_status"], "invalid_existing_output")
        with self.assertRaisesRegex(ValueError, "RESUME_IDENTITY"):
            batch.build_plan(records, method, Path("out"), "s", True, False, [{"run_id": "wrong"}])
        forbidden = [dict(method[0], adapter_path="run_tfstep_db_fold_safe_transition_decode.py")]
        with self.assertRaisesRegex(ValueError, "forbidden training runner"):
            batch.build_plan(records, forbidden, Path("out"), "s")
        execute = subprocess.run([sys.executable, "experiments_paper/scripts/run_role_evidence_chain_batch.py", "--batch-manifest", "missing", "--experiment-matrix", "missing", "--output-root", "missing", "--execute"], text=True, capture_output=True, check=False)
        self.assertNotEqual(execute.returncode, 0); self.assertIn("BATCH_MODEL_EXECUTION_NOT_AUTHORIZED", execute.stderr + execute.stdout)

    def test_valid_existing_requires_identity_markers_and_hashes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); files = []
            for name in ("done", "artifact", "prediction"):
                path = root / name; path.write_text(name, encoding="utf-8"); files.append(path)
            task = {"run_id": "r", "split_hash": "s", "config_hash": "c", "input_hash": "i", "method_status": "m", "method_version": "v1"}
            prior = dict(task, result_status="formal_valid", completion_marker=str(files[0]), completion_marker_hash=batch.sha256_file(files[0]), artifact_manifest=str(files[1]), artifact_manifest_hash=batch.sha256_file(files[1]), prediction_path=str(files[2]), prediction_hash=batch.sha256_file(files[2]))
            self.assertTrue(batch.valid_existing(prior, task))
            prior["prediction_hash"] = "bad"; self.assertFalse(batch.valid_existing(prior, task))

    def test_aggregator_rejects_invalid_numeric_status_and_protocol(self):
        for field, value in [("D_f1", "bad"), ("D_f1", "nan"), ("D_f1", "inf"), ("D_f1", "1.1"), ("evaluated_duration_sec", "-1")]:
            row = self._result_row(); row[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError): aggregator.aggregate([row])
        for status in ("diagnostic", "schema_only", "toy", "stale", "invalid", "blocked", "oracle_upper_bound", "missing"):
            with self.subTest(status=status), self.assertRaises(ValueError): aggregator.aggregate([self._result_row(status=status)])
        mixed = [self._result_row("r1"), self._result_row("r2")]; mixed[1]["split_hash"] = "other"
        with self.assertRaisesRegex(ValueError, "split_hash"): aggregator.aggregate(mixed)
        for field in ("label_policy_hash", "evaluation_protocol_version"):
            changed = [self._result_row("r1"), self._result_row("r2")]; changed[1][field] = "other"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field): aggregator.aggregate(changed)
        missing = self._result_row(); missing.pop("D_f1")
        with self.assertRaisesRegex(ValueError, "missing fields"): aggregator.aggregate([missing])

    def test_aggregator_duplicate_grouping_macro_weighted_and_toy(self):
        duplicate = [self._result_row("r1"), self._result_row("r1")]
        with self.assertRaisesRegex(ValueError, "duplicate"): aggregator.aggregate(duplicate)
        rows = [self._result_row("r1", "1"), self._result_row("r2", "3")]
        rows[0]["D_f1"] = "0"; rows[1]["D_f1"] = "1"
        out = aggregator.aggregate(rows)[0]
        self.assertEqual(out["macro_D_f1"], .5); self.assertEqual(out["duration_weighted_D_f1"], .75)
        self.assertEqual(out["recording_count"], 2); self.assertEqual(out["total_evaluated_duration_sec"], 4)
        toy = aggregator.aggregate([self._result_row(status="toy")], "toy")[0]
        self.assertEqual(toy["aggregation_status"], "toy_contract_only")
        oracle = [self._result_row("r3")]; oracle[0]["mapping_mode"] = "oracle_upper_bound"
        separated = aggregator.aggregate(rows + oracle)
        self.assertEqual({item["mapping_mode"] for item in separated}, {"non_oracle", "oracle_upper_bound"})

    def test_static_isolation_no_training_model_subprocess_or_later_dependencies(self):
        names = ["prepare_new_gt_batch.py", "freeze_session_splits.py", "run_role_evidence_chain_batch.py", "aggregate_batch_results.py"]
        forbidden = []
        for name in names:
            source = (Path("experiments_paper/scripts") / name).read_text(encoding="utf-8-sig")
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call): continue
                call = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id if isinstance(node.func, ast.Name) else ""
                if call in {"fit", "partial_fit", "train", "train_reproduce", "train_emission_model", "Popen", "system"}:
                    forbidden.append((name, call))
            self.assertNotIn("reviewed_eaf", source.lower())
            self.assertNotIn("subprocess", source.lower())
        self.assertEqual(forbidden, [])


if __name__ == "__main__": unittest.main()
