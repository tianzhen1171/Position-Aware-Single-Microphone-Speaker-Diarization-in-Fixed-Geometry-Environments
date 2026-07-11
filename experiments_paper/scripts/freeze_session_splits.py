#!/usr/bin/env python
"""Freeze non-overwriting, session-level train/validation/test splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

MANIFEST_SCHEMA_VERSION = "new_gt_inventory_v2"
SPLIT_ALGORITHM_VERSION = "recording_group_shuffle_v1"


def canonical_hash(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def validate_manifest_rows(rows: list[dict], allow_pending: bool = False) -> str:
    if not rows:
        raise ValueError("manifest is empty")
    required = {
        "manifest_schema_version", "recording_id", "session_id", "source_recording_id",
        "derivation_group_id", "audio_sha256", "duration_sec", "duration_status",
        "label_policy_hash", "label_policy_status", "ready_for_split", "fatal_blocker_count",
    }
    missing = required - set(rows[0])
    if missing: raise ValueError(f"manifest schema missing: {sorted(missing)}")
    if any(row["manifest_schema_version"] != MANIFEST_SCHEMA_VERSION for row in rows):
        raise ValueError("manifest schema version mismatch")
    for field in ("recording_id", "session_id"):
        values = [row[field].strip() for row in rows]
        if not all(values) or len(values) != len(set(values)):
            raise ValueError(f"duplicate or empty {field}")
    policy_hashes = {row["label_policy_hash"] for row in rows}
    if len(policy_hashes) != 1 or "" in policy_hashes or any(row["label_policy_status"] != "confirmed_current_policy" for row in rows):
        raise ValueError("label policy hash/status mismatch")
    for row in rows:
        if not row["source_recording_id"] or not row["derivation_group_id"] or row["audio_sha256"] in {"", "unverified"}:
            raise ValueError(f"source lineage is unresolved: {row['recording_id']}")
        if not allow_pending and (row["ready_for_split"].lower() != "true" or int(row["fatal_blocker_count"]) != 0 or row["duration_status"] != "verified"):
            raise ValueError(f"QC/readiness failed: {row['recording_id']}")
    return next(iter(policy_hashes))


def grouped_recordings(rows: list[dict]) -> list[list[dict]]:
    remaining = list(rows); groups = []
    while remaining:
        group = [remaining.pop(0)]; changed = True
        while changed:
            changed = False
            keys = {(r["source_recording_id"], r["derivation_group_id"], r["audio_sha256"]) for r in group}
            sources = {x for key in keys for x in key}
            for row in list(remaining):
                if {row["source_recording_id"], row["derivation_group_id"], row["audio_sha256"]} & sources:
                    group.append(row); remaining.remove(row); changed = True
                    sources.update({row["source_recording_id"], row["derivation_group_id"], row["audio_sha256"]})
        groups.append(sorted(group, key=lambda r: r["recording_id"]))
    return groups


def build_split(rows: list[dict], seed: int, train_ratio: float, validation_ratio: float, allow_pending: bool = False):
    if train_ratio < 0 or validation_ratio < 0 or train_ratio + validation_ratio >= 1:
        raise ValueError("invalid split ratios")
    policy_hash = validate_manifest_rows(rows, allow_pending)
    groups = grouped_recordings(rows)
    rng = random.Random(seed); rng.shuffle(groups)
    n = len(groups); n_train = int(n * train_ratio); n_val = int(n * validation_ratio)
    if n >= 3:
        n_train = max(1, min(n - 2, n_train)); n_val = max(1, min(n - n_train - 1, n_val))
    assignments = {}
    for index, group in enumerate(groups):
        split = "train" if index < n_train else "validation" if index < n_train + n_val else "test"
        for row in group: assignments[row["recording_id"]] = split
    split_rows = [{
        "recording_id": row["recording_id"], "session_id": row["session_id"],
        "source_recording_id": row["source_recording_id"], "derivation_group_id": row["derivation_group_id"],
        "audio_sha256": row["audio_sha256"], "split": assignments[row["recording_id"]],
        "seed": seed, "split_algorithm_version": SPLIT_ALGORITHM_VERSION,
        "label_policy_hash": policy_hash,
    } for row in sorted(rows, key=lambda r: r["recording_id"])]
    stats = {}
    for split in ("train", "validation", "test"):
        members = [row for row in rows if assignments[row["recording_id"]] == split]
        duration = sum(float(row["duration_sec"]) for row in members if row["duration_sec"] != "unverified")
        item = {
            "recording_count": len(members), "session_count": len({r["session_id"] for r in members}),
            "duration_sec": duration, "segment_count": sum(int(r.get("total_segment_count", 0)) for r in members),
            "fatal_count": sum(int(r.get("fatal_blocker_count", 0)) for r in members),
            "warning_count": sum(int(r.get("warning_count", 0)) for r in members),
        }
        for label in ("A", "B", "D", "NON_ABD", "MULTI_OVERLAP"):
            item[f"{label}_count"] = sum(int(r.get(f"{label}_count", 0)) for r in members)
            item[f"{label}_duration_sec"] = sum(float(r.get(f"{label}_duration_sec", 0)) for r in members)
        item["D_segments_per_min"] = item["D_count"] / (duration / 60) if duration else 0.0
        item["D_duration_ratio"] = item["D_duration_sec"] / duration if duration else 0.0
        item["MULTI_segments_per_min"] = item["MULTI_OVERLAP_count"] / (duration / 60) if duration else 0.0
        item["MULTI_duration_ratio"] = item["MULTI_OVERLAP_duration_sec"] / duration if duration else 0.0
        stats[split] = item
    summary = {
        "seed": seed, "split_algorithm_version": SPLIT_ALGORITHM_VERSION,
        "label_policy_hash": policy_hash, "recording_group_hash": canonical_hash(grouped_recordings(rows)),
        "split_status": "audit_only_not_frozen" if allow_pending else "frozen",
        "statistics": stats,
    }
    return split_rows, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze session-only splits; output must not already exist.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--train-ratio", type=float, default=0.6)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--toy-allow-qc-pending", action="store_true",
                        help="Toy dry-run only; resulting split is not eligible for formal experiments.")
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists() or out.with_suffix(out.suffix + ".sha256").exists():
        raise SystemExit("refusing to overwrite a frozen split; choose a new versioned output path")
    manifest_path = Path(args.manifest)
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    try:
        split_rows, summary = build_split(rows, args.seed, args.train_ratio, args.validation_ratio, args.toy_allow_qc_pending)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    summary["input_manifest_hash"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(split_rows[0])
    with out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(split_rows)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(out.suffix + ".sha256").write_text(digest + "\n", encoding="ascii")
    summary["output_split_hash"] = digest
    out.with_suffix(out.suffix + ".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"froze {len(split_rows)} sessions at {out}; sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
