#!/usr/bin/env python
"""Fail-closed manifest batch dispatcher for approved inference adapters only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


FORBIDDEN = {
    "run_frozen_stage1_reproduction_training_20260710.py",
    "run_tfstep_db_fold_safe_transition_decode.py",
}
APPROVED = {
    "stage1_frozen": "run_stage1_frozen_feature_inference.py",
}
RUNNER_STATUS = "safe_plan_validator_only"
PLAN_FIELDS = [
    "run_id", "experiment_id", "method_name", "recording_id", "split", "input_hash",
    "split_hash", "label_policy_hash", "config_hash", "expected_output_dir",
    "expected_prediction_path", "expected_artifact_manifest", "method_status", "method_version",
    "plan_status", "resume_status", "skip_status", "blocker", "notes",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def valid_existing(prior: dict, task: dict) -> bool:
    required_equal = ["run_id", "split_hash", "config_hash", "input_hash", "method_status", "method_version"]
    if any(prior.get(field) != task.get(field) for field in required_equal): return False
    if prior.get("result_status") != "formal_valid": return False
    for path_field, hash_field in (("completion_marker", "completion_marker_hash"), ("artifact_manifest", "artifact_manifest_hash"), ("prediction_path", "prediction_hash")):
        path = Path(prior.get(path_field, ""))
        if not path.is_file() or sha256_file(path) != prior.get(hash_field): return False
    return True


def build_plan(batch: list[dict], matrix: list[dict], output_root: Path, split_hash: str,
               resume: bool = False, skip_existing: bool = False, prior_rows: list[dict] | None = None):
    if resume and skip_existing: raise ValueError("RESUME_SKIP_EXISTING_CONFLICT")
    if (resume or skip_existing) and not prior_rows: raise ValueError("PRIOR_RUN_MANIFEST_REQUIRED")
    if not batch or not matrix: raise ValueError("batch manifest and experiment matrix must both be non-empty")
    recordings = [row.get("recording_id", "") for row in batch]
    if not all(recordings) or len(recordings) != len(set(recordings)):
        raise ValueError("batch manifest must contain unique recording rows")
    policy_hashes = {row.get("label_policy_hash", "") for row in batch}
    if len(policy_hashes) != 1 or "" in policy_hashes: raise ValueError("split policy hash mismatch")
    prior_by_id = {row.get("run_id", ""): row for row in (prior_rows or [])}
    ledger = []
    for method in matrix:
        name = method.get("method_name", ""); adapter = Path(method.get("adapter_path", "")).name
        if adapter in FORBIDDEN: raise ValueError(f"forbidden training runner in experiment matrix: {adapter}")
        config_hash = method.get("config_hash", "")
        if not name or not config_hash or not method.get("method_status") or not method.get("method_version"):
            raise ValueError("experiment matrix lacks method/config/status")
        if Path(name).name != name or any(token in name for token in ("/", "\\", "..")):
            raise ValueError("unsafe method name")
        for sample in batch:
            recording_id = sample["recording_id"]
            if Path(recording_id).name != recording_id or any(token in recording_id for token in ("/", "\\", "..")):
                raise ValueError("unsafe recording_id")
            run_id = hashlib.sha256(f"{split_hash}|{name}|{recording_id}|{config_hash}".encode()).hexdigest()[:20]
            task_dir = output_root / name / recording_id
            task = {
                "run_id": run_id, "experiment_id": method.get("experiment_id") or name,
                "method_name": name, "recording_id": recording_id, "split": sample.get("split", ""),
                "input_hash": sample.get("audio_sha256", ""), "split_hash": split_hash,
                "label_policy_hash": next(iter(policy_hashes)), "config_hash": config_hash,
                "expected_output_dir": str(task_dir), "expected_prediction_path": str(task_dir / "predictions.csv"),
                "expected_artifact_manifest": str(task_dir / "artifact_manifest.json"),
                "method_status": method["method_status"], "method_version": method["method_version"], "plan_status": "blocked",
                "resume_status": "not_requested", "skip_status": "not_requested", "blocker": "",
                "notes": f"{RUNNER_STATUS}; no model process is started",
            }
            if str(method.get("enabled", "")).lower() != "true":
                task["blocker"] = "method_disabled"
            elif method["method_status"] == "schema_only":
                task["plan_status"] = "schema_only"; task["blocker"] = "no_model_execution"
            elif method["method_status"] == "placeholder":
                task["plan_status"] = "placeholder"; task["blocker"] = "method_not_implemented"
            elif name not in APPROVED or adapter != APPROVED[name]:
                task["blocker"] = "blocked_missing_approved_inference_adapter"
            else:
                task["plan_status"] = "planned"
            if resume or skip_existing:
                valid = valid_existing(prior_by_id.get(run_id, {}), task)
                if valid:
                    task["plan_status"] = "skipped_valid_existing"
                    task["resume_status"] = "validated" if resume else "not_requested"
                    task["skip_status"] = "validated" if skip_existing else "not_requested"
                else:
                    if resume:
                        raise ValueError(f"RESUME_IDENTITY_OR_ARTIFACT_HASH_MISMATCH: {run_id}")
                    task["plan_status"] = "invalid_existing_output"
                    task["blocker"] = "prior_identity_or_artifact_hash_mismatch"
                    task["resume_status"] = "invalid" if resume else "not_requested"
                    task["skip_status"] = "invalid" if skip_existing else "not_requested"
            ledger.append(task)
    return ledger


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Validate a batch plan ({RUNNER_STATUS}); model execution is not authorized.")
    parser.add_argument("--batch-manifest", required=True)
    parser.add_argument("--experiment-matrix", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--previous-run-manifest")
    parser.add_argument("--execute", action="store_true", help="Rejected: model execution is not authorized.")
    args = parser.parse_args()
    if args.execute: raise SystemExit("BATCH_MODEL_EXECUTION_NOT_AUTHORIZED")
    batch_path = Path(args.batch_manifest); split_sidecar = batch_path.with_suffix(batch_path.suffix + ".sha256")
    if not split_sidecar.is_file() or split_sidecar.read_text(encoding="ascii").strip() != sha256_file(batch_path):
        raise SystemExit("split manifest hash validation failed")
    batch = read_csv(batch_path); matrix = read_csv(Path(args.experiment_matrix))
    prior = read_csv(Path(args.previous_run_manifest)) if args.previous_run_manifest else None
    try:
        ledger = build_plan(batch, matrix, Path(args.output_root), sha256_file(batch_path), args.resume, args.skip_existing, prior)
    except ValueError as exc: raise SystemExit(str(exc)) from exc
    out = Path(args.output_root); out.mkdir(parents=True, exist_ok=True)
    path = out / "BATCH_PLAN_LEDGER.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PLAN_FIELDS); writer.writeheader(); writer.writerows(ledger)
    (out / "BATCH_PLAN.json").write_text(json.dumps({"recordings": len(batch), "methods": len(matrix), "runner_status": RUNNER_STATUS, "execution": False}, indent=2), encoding="utf-8")
    print(f"validated plan only; wrote {path}; no model process was started")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
