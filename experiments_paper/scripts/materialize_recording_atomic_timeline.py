#!/usr/bin/env python
"""Materialize gold/prediction segments on a per-recording atomic timeline.

Every output interval is half-open [start_sec, end_sec) and is built from the
union of boundaries inside one recording. Unresolved, overlapping, multi-label,
empty, and uncovered states are retained explicitly; none is coerced to
NON_ABD.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path


VERSION = "recording_atomic_v1"
VALID_SINGLE = {"A", "B", "D", "NON_ABD"}
OUTPUT_FIELDS = [
    "materialization_version", "time_axis_validated", "sample_id", "session_id",
    "start_sec", "end_sec", "duration_sec", "gold_active_labels",
    "pred_active_labels", "gold_coverage_count", "pred_coverage_count",
    "gold_status", "pred_status", "evaluation_status", "is_evaluable",
    "gold_label", "pred_label",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def normalize_label(raw: str) -> str:
    value = str(raw or "").strip().upper().replace("-", "_")
    if value in VALID_SINGLE:
        return value
    if value == "C":
        return "INVALID_UNKNOWN_LABEL"
    if value in {"OTH", "OTHER"}:
        return "NON_ABD"
    if value in {"MULTI", "MULTI_OVERLAP"}:
        return "MULTI_OVERLAP"
    if not value:
        return "INVALID_UNSCORED"
    return f"INVALID_UNKNOWN_{value}"


def labels_from_row(row: dict[str, str], label_column: str) -> set[str]:
    raw = row.get(label_column, "")
    pieces = re.split(r"[|+,;/]", str(raw)) if raw else [""]
    return {normalize_label(piece) for piece in pieces}


def recording_id(row: dict[str, str]) -> str:
    return (row.get("session_id") or row.get("sample_id") or "").strip()


def validate_source(rows: list[dict[str, str]], label_column: str, name: str) -> None:
    if not rows:
        raise ValueError(f"{name} input contains no rows")
    required = {"start_sec", "end_sec", label_column}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"{name} missing columns: {sorted(missing)}")
    for line, row in enumerate(rows, start=2):
        if not recording_id(row):
            raise ValueError(f"{name} row {line} has no session_id/sample_id")
        try:
            start, end = float(row["start_sec"]), float(row["end_sec"])
        except Exception as exc:
            raise ValueError(f"{name} row {line} has invalid time") from exc
        if start < 0 or end <= start:
            raise ValueError(f"{name} row {line} has invalid interval [{start}, {end})")
        raw_parts = re.split(r"[|+,;/]", str(row.get(label_column, "")))
        if any(part.strip().upper() == "C" for part in raw_parts):
            raise ValueError(
                f"{name} row {line} contains C; C is not a legal project label "
                "and materialization must fail closed"
            )


def active_state(rows: list[dict[str, str]], start: float, end: float, label_column: str):
    active = [r for r in rows if float(r["start_sec"]) < end and float(r["end_sec"]) > start]
    if not active:
        return set(), 0, "uncovered", ""
    labels: set[str] = set()
    for row in active:
        labels.update(labels_from_row(row, label_column))
    if any(label.startswith("INVALID_") for label in labels):
        status = "invalid"
    elif "MULTI_OVERLAP" in labels:
        status = "multi"
    elif len(active) > 1:
        status = "overlap"
    elif len(labels) > 1:
        status = "ambiguous"
    elif len(labels) == 1 and next(iter(labels)) in VALID_SINGLE:
        status = "single_valid"
    else:
        status = "ambiguous"
    single = next(iter(labels)) if status == "single_valid" else ""
    return labels, len(active), status, single


def exclusion_status(gold_status: str, pred_status: str) -> str:
    states = {gold_status, pred_status}
    if "multi" in states:
        return "excluded_multi"
    if "ambiguous" in states or "overlap" in states:
        return "excluded_ambiguous"
    if "invalid" in states:
        return "excluded_invalid"
    if "uncovered" in states:
        return "excluded_uncovered"
    return "evaluable" if states == {"single_valid"} else "excluded_ambiguous"


def materialize(gold_rows, pred_rows, gold_label_column="gold_label", pred_label_column="pred_label"):
    validate_source(gold_rows, gold_label_column, "gold")
    validate_source(pred_rows, pred_label_column, "prediction")
    gold_by = defaultdict(list)
    pred_by = defaultdict(list)
    for row in gold_rows:
        gold_by[recording_id(row)].append(row)
    for row in pred_rows:
        pred_by[recording_id(row)].append(row)
    if set(gold_by) != set(pred_by):
        raise ValueError(
            f"recording mismatch gold_only={sorted(set(gold_by)-set(pred_by))} "
            f"pred_only={sorted(set(pred_by)-set(gold_by))}"
        )

    output = []
    for rid in sorted(gold_by):
        gold = gold_by[rid]
        pred = pred_by[rid]
        boundaries = sorted({float(r[k]) for r in gold + pred for k in ("start_sec", "end_sec")})
        for start, end in zip(boundaries, boundaries[1:]):
            if end <= start:
                continue
            gl, gc, gs, gsingle = active_state(gold, start, end, gold_label_column)
            pl, pc, ps, psingle = active_state(pred, start, end, pred_label_column)
            status = exclusion_status(gs, ps)
            output.append({
                "materialization_version": VERSION,
                "time_axis_validated": "true",
                "sample_id": rid,
                "session_id": rid,
                "start_sec": f"{start:.6f}",
                "end_sec": f"{end:.6f}",
                "duration_sec": f"{end-start:.6f}",
                "gold_active_labels": "|".join(sorted(gl)),
                "pred_active_labels": "|".join(sorted(pl)),
                "gold_coverage_count": str(gc),
                "pred_coverage_count": str(pc),
                "gold_status": gs,
                "pred_status": ps,
                "evaluation_status": status,
                "is_evaluable": str(status == "evaluable").lower(),
                "gold_label": gsingle,
                "pred_label": psingle,
            })
    if not output:
        raise ValueError("no atomic intervals were materialized")
    return output


def write_atomic(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a per-recording half-open atomic evaluation timeline.")
    parser.add_argument("--gold", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gold-label-column", default="gold_label")
    parser.add_argument("--pred-label-column", default="pred_label")
    args = parser.parse_args()
    rows = materialize(read_csv(Path(args.gold)), read_csv(Path(args.pred)),
                       args.gold_label_column, args.pred_label_column)
    write_atomic(Path(args.output), rows)
    print(f"materialized {len(rows)} atomic intervals across {len({r['session_id'] for r in rows})} recordings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
