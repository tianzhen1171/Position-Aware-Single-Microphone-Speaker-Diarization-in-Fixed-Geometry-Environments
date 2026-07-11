#!/usr/bin/env python
"""Build label-independent Stage-1 v2 feature rows.

Only ``structural_only`` is materialized in this release. Feature sets requiring
real frozen extractors fail closed until their artifact adapters exist.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


METHOD_STATUS = "clean_stage1_v2_design_and_schema_only"
VERSION = "clean_stage1_v2_feature_schema_v1"
MISSING_VALUE_POLICY_VERSION = "clean_stage1_v2_missing_fatal_v1"
FEATURE_SETS = {
    "structural_only": [
        "f_normalized_char_position", "f_parent_segment_char_count_norm",
        "f_parent_segment_duration_sec", "f_char_duration_sec",
    ],
    "structural_plus_ssl": None,
    "structural_plus_8d": None,
    "ssl_plus_8d": None,
    "full_label_independent": None,
}
META_COLUMNS = ["recording_id", "char_index", "char", "start_sec", "end_sec"]
TAIL_COLUMNS = [
    "method_status", "feature_set_name", "feature_schema_version", "feature_schema_hash",
    "ordered_feature_names", "feature_dtypes", "missing_value_policy",
    "missing_value_policy_version", "missing_value_count_by_feature", "rows_dropped",
    "extractor_config_hash", "source_audio_hash_or_id", "char_axis_hash",
    "provenance_status", "status",
]
REQUIRED_AXIS_COLUMNS = [
    "recording_id", "char_index", "char", "start_sec", "end_sec",
    "parent_segment_char_count", "parent_segment_duration_sec",
]
FEATURE_DTYPES = {name: "float32" for name in FEATURE_SETS["structural_only"]}
MISSING_VALUE_POLICY = {
    name: "fatal" for name in REQUIRED_AXIS_COLUMNS + FEATURE_SETS["structural_only"]
}


def normalize_identifier(value: str) -> str:
    return value.strip().lower().replace("-", "_")


FORBIDDEN_FEATURE_IDENTIFIERS = {
    normalize_identifier(value) for value in {
        "activity_probability_A", "activity_probability_B", "activity_probability_D",
        "activity_probability_NON_ABD", "role_activity_probability", "activity_role_probability",
        "fallback_role_A", "fallback_role_B", "fallback_role_D", "fallback_role_OTHER",
        "fallback_role_onehot", "parent_fallback_onehot", "pred_label_frame_conservative",
        "gold_role", "role_gold", "assignment_role", "human_assignment_role",
        "gold_prototype", "role_target", "target_label", "gold", "gold_label",
        "speaker_id", "eaf_role_label", "target", "pred_label",
        "prediction_role_label", "train_role_manifest",
    }
}

BLOCKED_FEATURE_SET_STATUS = {
    "structural_plus_ssl": "blocked_by_missing_frozen_ssl_extractor",
    "structural_plus_8d": "blocked_by_missing_frozen_8d_adapter",
    "ssl_plus_8d": "blocked_by_missing_frozen_extractors",
    "full_label_independent": "blocked_by_missing_frozen_extractors",
}


def stable_hash(payload) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schema_for(feature_set: str) -> tuple[list[str], str]:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"UNKNOWN_FEATURE_SET: {feature_set}")
    features = FEATURE_SETS[feature_set]
    if features is None:
        raise RuntimeError(f"BLOCKED_EXTRACTOR_UNAVAILABLE: {BLOCKED_FEATURE_SET_STATUS[feature_set]}")
    columns = META_COLUMNS + features + TAIL_COLUMNS
    schema_hash = stable_hash({
        "method_status": METHOD_STATUS, "version": VERSION, "feature_set": feature_set,
        "columns": columns, "ordered_feature_names": features,
        "feature_dtypes": {name: FEATURE_DTYPES[name] for name in features},
        "missing_value_policy": MISSING_VALUE_POLICY,
        "missing_value_policy_version": MISSING_VALUE_POLICY_VERSION,
    })
    return columns, schema_hash


def find_forbidden_identifiers(values) -> list[str]:
    """Find exact normalized identifiers in columns or nested config/schema data."""
    found: set[str] = set()

    def visit(value) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                visit(str(key)); visit(item)
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                visit(item)
        elif isinstance(value, str) and normalize_identifier(value) in FORBIDDEN_FEATURE_IDENTIFIERS:
            found.add(value)

    visit(values)
    return sorted(found, key=normalize_identifier)


def reject_forbidden_identifiers(values) -> None:
    bad = find_forbidden_identifiers(values)
    if bad:
        raise ValueError(f"FORBIDDEN_SUPERVISED_FEATURE_DETECTED: {bad}")


def reject_forbidden_columns(fieldnames: list[str]) -> None:
    reject_forbidden_identifiers(fieldnames)


def validate_exact_columns(actual: list[str], expected: list[str], context: str) -> None:
    duplicates = sorted({name for name in actual if actual.count(name) > 1})
    if duplicates:
        raise ValueError(f"DUPLICATE_FEATURE_COLUMNS: {context}: {duplicates}")
    if actual != expected:
        raise ValueError(f"FEATURE_COLUMN_ORDER_MISMATCH: {context}: expected={expected}; actual={actual}")


def validate_identifier_sources(
    feature_config: Path | None,
    requested_features: list[str],
    extractor_artifact: Path | None,
) -> None:
    reject_forbidden_identifiers(requested_features)
    for path in (feature_config, extractor_artifact):
        if path is None:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"feature config/artifact is not valid JSON: {path}") from exc
        reject_forbidden_identifiers(payload)


def read_axis(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        reject_forbidden_columns(fields)
        validate_exact_columns(fields, REQUIRED_AXIS_COLUMNS, "char_axis")
        rows = list(reader)
    if not rows:
        raise ValueError("char axis contains no rows")
    for row_index, row in enumerate(rows, start=2):
        missing = [name for name in REQUIRED_AXIS_COLUMNS if row.get(name) in {None, ""}]
        if missing:
            raise ValueError(f"MISSING_REQUIRED_VALUE: row={row_index}; fields={missing}")
    return rows, fields


def build_structural_rows(
    rows: list[dict[str, str]], recording_id: str, schema_hash: str,
    extractor_config_hash: str, source_audio_hash_or_id: str, char_axis_hash: str,
) -> list[dict[str, object]]:
    reject_forbidden_identifiers([key for row in rows for key in row])
    selected = [row for row in rows if row["recording_id"].strip() == recording_id]
    if not selected:
        raise ValueError(f"recording_id {recording_id!r} is absent from char axis")
    selected.sort(key=lambda row: int(row["char_index"]))
    n = len(selected)
    output = []
    missing_counts = {name: 0 for name in FEATURE_SETS["structural_only"]}
    for expected, row in enumerate(selected):
        missing = [name for name in REQUIRED_AXIS_COLUMNS if row.get(name) in {None, ""}]
        if missing:
            raise ValueError(f"MISSING_REQUIRED_VALUE: char_index={expected}; fields={missing}")
        index = int(row["char_index"])
        if index != expected:
            raise ValueError(f"char_index must be contiguous from zero; expected {expected}, got {index}")
        start, end = float(row["start_sec"]), float(row["end_sec"])
        parent_count = int(row["parent_segment_char_count"])
        parent_duration = float(row["parent_segment_duration_sec"])
        if not row["char"] or end <= start or parent_count <= 0 or parent_duration <= 0:
            raise ValueError(f"invalid structural input at char_index={index}")
        output.append({
            "recording_id": recording_id, "char_index": index, "char": row["char"],
            "start_sec": f"{start:.6f}", "end_sec": f"{end:.6f}",
            "f_normalized_char_position": f"{(index / max(n - 1, 1)):.8f}",
            "f_parent_segment_char_count_norm": f"{min(parent_count, 512) / 512.0:.8f}",
            "f_parent_segment_duration_sec": f"{parent_duration:.8f}",
            "f_char_duration_sec": f"{(end - start):.8f}",
            "method_status": METHOD_STATUS,
            "feature_set_name": "structural_only", "feature_schema_version": VERSION,
            "feature_schema_hash": schema_hash,
            "ordered_feature_names": json.dumps(FEATURE_SETS["structural_only"], separators=(",", ":")),
            "feature_dtypes": json.dumps(FEATURE_DTYPES, sort_keys=True, separators=(",", ":")),
            "missing_value_policy": json.dumps(MISSING_VALUE_POLICY, sort_keys=True, separators=(",", ":")),
            "missing_value_policy_version": MISSING_VALUE_POLICY_VERSION,
            "missing_value_count_by_feature": json.dumps(missing_counts, sort_keys=True, separators=(",", ":")),
            "rows_dropped": 0,
            "extractor_config_hash": extractor_config_hash,
            "source_audio_hash_or_id": source_audio_hash_or_id,
            "char_axis_hash": char_axis_hash,
            "provenance_status": "label_independent_structural_only",
            "status": "materialized",
        })
    return output


def validate_materialized_rows(rows: list[dict[str, object]], columns: list[str], schema_hash: str) -> None:
    for index, row in enumerate(rows):
        validate_exact_columns(list(row), columns, f"materialized_row_{index}")
        if row["feature_schema_version"] != VERSION:
            raise ValueError("FEATURE_SCHEMA_VERSION_MISMATCH")
        if row["feature_schema_hash"] != schema_hash:
            raise ValueError("FEATURE_SCHEMA_HASH_MISMATCH")
        if row["missing_value_policy_version"] != MISSING_VALUE_POLICY_VERSION:
            raise ValueError("MISSING_VALUE_POLICY_UNDECLARED")
        for feature in FEATURE_SETS["structural_only"]:
            try:
                float(row[feature])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"FEATURE_DTYPE_MISMATCH: {feature}") from exc


def write_rows(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Build clean Stage-1 v2 contracts ({METHOD_STATUS}).")
    parser.add_argument("--feature-set", required=True, choices=sorted(FEATURE_SETS))
    parser.add_argument("--recording-id", required=True)
    parser.add_argument("--char-axis", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--audio-path")
    parser.add_argument("--feature-config")
    parser.add_argument("--extractor-artifact")
    parser.add_argument("--requested-feature", action="append", default=[])
    args = parser.parse_args()

    columns, schema_hash = schema_for(args.feature_set)
    validate_identifier_sources(
        Path(args.feature_config) if args.feature_config else None,
        args.requested_feature,
        Path(args.extractor_artifact) if args.extractor_artifact else None,
    )
    axis_path = Path(args.char_axis)
    rows, _ = read_axis(axis_path)
    config_hash = file_hash(Path(args.feature_config)) if args.feature_config else stable_hash({
        "method_status": METHOD_STATUS, "version": VERSION, "feature_set": args.feature_set,
    })
    source_id = file_hash(Path(args.audio_path)) if args.audio_path else f"recording:{args.recording_id}"
    built = build_structural_rows(rows, args.recording_id, schema_hash, config_hash, source_id, file_hash(axis_path))
    validate_materialized_rows(built, columns, schema_hash)
    write_rows(Path(args.output), built, columns)
    print(json.dumps({
        "method_status": METHOD_STATUS,
        "feature_set_status": "toy_or_frozen_char_axis_schema_materialization_available",
        "rows": len(built), "rows_dropped": 0, "schema_hash": schema_hash,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
