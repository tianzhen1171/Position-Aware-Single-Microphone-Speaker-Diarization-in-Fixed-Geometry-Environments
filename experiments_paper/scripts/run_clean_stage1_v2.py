#!/usr/bin/env python
"""Clean Stage-1 v2 mode-separated interface skeleton.

No model fitting or real inference is implemented in this release.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

try:
    from build_clean_stage1_v2_features import (
        FEATURE_DTYPES, FEATURE_SETS, METHOD_STATUS, MISSING_VALUE_POLICY,
        MISSING_VALUE_POLICY_VERSION, TAIL_COLUMNS, META_COLUMNS, VERSION,
        reject_forbidden_columns, schema_for, validate_exact_columns,
    )
except ImportError:
    from experiments_paper.scripts.build_clean_stage1_v2_features import (
        FEATURE_DTYPES, FEATURE_SETS, METHOD_STATUS, MISSING_VALUE_POLICY,
        MISSING_VALUE_POLICY_VERSION, TAIL_COLUMNS, META_COLUMNS, VERSION,
        reject_forbidden_columns, schema_for, validate_exact_columns,
    )

STATUS = {
    "method_status": METHOD_STATUS,
    "training_status": "not_authorized",
    "inference_status": "blocked_by_missing_frozen_artifact",
}
REQUIRED_ARTIFACT_FIELDS = {
    "artifact_type", "artifact_origin", "method_status", "feature_set_name",
    "feature_schema_version", "ordered_feature_names", "feature_schema_hash",
    "feature_dtypes", "missing_value_policy", "missing_value_policy_version",
    "label_mapping", "model_config", "split_manifest_hash",
    "training_code_hash", "extractor_hashes", "model_artifact_file",
    "model_artifact_hash",
}


def validate_feature_file(path: Path, manifest: dict) -> int:
    feature_set = manifest["feature_set_name"]
    expected_columns, expected_schema_hash = schema_for(feature_set)
    expected_features = FEATURE_SETS[feature_set]
    if manifest["feature_schema_version"] != VERSION:
        raise ValueError("FEATURE_SCHEMA_VERSION_MISMATCH")
    if manifest["ordered_feature_names"] != expected_features:
        raise ValueError("FEATURE_COLUMN_ORDER_MISMATCH: artifact ordered_feature_names")
    if manifest["feature_schema_hash"] != expected_schema_hash:
        raise ValueError("FEATURE_SCHEMA_HASH_MISMATCH")
    if manifest["feature_dtypes"] != {name: FEATURE_DTYPES[name] for name in expected_features}:
        raise ValueError("FEATURE_DTYPE_MISMATCH")
    if manifest["missing_value_policy"] != MISSING_VALUE_POLICY or manifest["missing_value_policy_version"] != MISSING_VALUE_POLICY_VERSION:
        raise ValueError("MISSING_VALUE_POLICY_UNDECLARED")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        reject_forbidden_columns(fields)
        validate_exact_columns(fields, expected_columns, "clean_v2_features")
        rows = list(reader)
    if not rows:
        raise ValueError("feature file contains no rows")
    for row_index, row in enumerate(rows, start=2):
        if row.get("feature_schema_version") != VERSION:
            raise ValueError(f"FEATURE_SCHEMA_VERSION_MISMATCH: row={row_index}")
        if row.get("feature_schema_hash") != expected_schema_hash:
            raise ValueError(f"FEATURE_SCHEMA_HASH_MISMATCH: row={row_index}")
        if row.get("method_status") != METHOD_STATUS or row.get("status") != "materialized":
            raise ValueError("feature materialization/status is incomplete")
        if json.loads(row.get("ordered_feature_names", "null")) != expected_features:
            raise ValueError("FEATURE_COLUMN_ORDER_MISMATCH: row ordered_feature_names")
        if json.loads(row.get("feature_dtypes", "null")) != manifest["feature_dtypes"]:
            raise ValueError("FEATURE_DTYPE_MISMATCH: row metadata")
        if json.loads(row.get("missing_value_policy", "null")) != manifest["missing_value_policy"]:
            raise ValueError("MISSING_VALUE_POLICY_UNDECLARED")
        if row.get("missing_value_policy_version") != MISSING_VALUE_POLICY_VERSION:
            raise ValueError("MISSING_VALUE_POLICY_UNDECLARED")
        for feature in expected_features:
            if row.get(feature) in {None, ""}:
                raise ValueError(f"MISSING_REQUIRED_VALUE: row={row_index}; feature={feature}")
            try:
                float(row[feature])
            except ValueError as exc:
                raise ValueError(f"FEATURE_DTYPE_MISMATCH: {feature}") from exc
    return len(rows)


def validate_frozen_artifact(path: Path) -> dict:
    if not path.exists():
        raise SystemExit("CLEAN_STAGE1_V2_FROZEN_ARTIFACT_NOT_AVAILABLE")
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    missing = REQUIRED_ARTIFACT_FIELDS - set(manifest)
    if missing:
        raise ValueError(f"frozen artifact manifest missing: {sorted(missing)}")
    if manifest["artifact_type"] != "clean_stage1_v2":
        raise ValueError("clean Stage-1 v2 artifact_type mismatch")
    if manifest["artifact_origin"] != "real_training":
        raise ValueError("toy_test artifact cannot be used for formal clean Stage-1 v2 inference")
    if manifest["method_status"] != "frozen_trained_model":
        raise ValueError("clean Stage-1 v2 artifact method_status mismatch")
    if manifest["label_mapping"] != ["A", "B", "D", "NON_ABD"]:
        raise ValueError("frozen artifact label mapping mismatch")
    for field in ("model_config", "split_manifest_hash", "training_code_hash", "extractor_hashes"):
        if not manifest[field]:
            raise ValueError(f"frozen artifact provenance is empty: {field}")
    validate_model_artifact(path.parent / manifest["model_artifact_file"], manifest["model_artifact_hash"])
    return manifest


def validate_model_artifact(model_path: Path, expected_hash: str) -> None:
    if not model_path.is_file():
        raise SystemExit("CLEAN_STAGE1_V2_FROZEN_ARTIFACT_NOT_AVAILABLE")
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if model_hash != expected_hash:
        raise ValueError("clean Stage-1 v2 model artifact hash mismatch")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=f"Clean Stage-1 v2 contract skeleton ({METHOD_STATUS}). Training is intentionally disabled in this design-and-schema-only release."
    )
    parser.add_argument("--mode", required=True, choices=["train", "inference"])
    parser.add_argument("--features")
    parser.add_argument("--artifact-manifest")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    if args.mode == "train":
        raise SystemExit("CLEAN_STAGE1_V2_TRAINING_NOT_AUTHORIZED")
    if not args.features or not args.artifact_manifest:
        if not args.artifact_manifest:
            raise SystemExit("CLEAN_STAGE1_V2_FROZEN_ARTIFACT_NOT_AVAILABLE")
        raise SystemExit("inference mode requires --features")
    manifest = validate_frozen_artifact(Path(args.artifact_manifest))
    count = validate_feature_file(Path(args.features), manifest)
    if args.validate_only:
        print(json.dumps({**STATUS, "status": "schema_checked", "rows": count}))
        return 0
    raise SystemExit("INFERENCE_MODEL_NOT_IMPLEMENTED: contract validation passed but no frozen v2 model exists")


if __name__ == "__main__":
    raise SystemExit(main())
