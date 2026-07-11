#!/usr/bin/env python
"""Aggregate already-produced per-session metric rows without mixing timelines."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


METRICS = ["time_weighted_role_accuracy", "macro_role_f1", "ABD_only_accuracy", "D_precision", "D_recall", "D_f1", "D_IoU", "evaluation_coverage"]
REQUIRED = {
    "recording_id", "method_name", "result_status", "evaluation_protocol_version",
    "label_policy_hash", "split_hash", "config_hash", "evaluated_duration_sec",
    "mapping_mode", "diarization_mode", "label_set", *METRICS,
}


def number(row, key, ratio: bool = False) -> float:
    raw = row.get(key)
    try: value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"recording_id={row.get('recording_id')};method_name={row.get('method_name')};field={key};raw_value={raw!r};reason=non_numeric") from exc
    if not math.isfinite(value):
        raise ValueError(f"recording_id={row.get('recording_id')};method_name={row.get('method_name')};field={key};raw_value={raw!r};reason=non_finite")
    if value < 0 or (ratio and value > 1):
        raise ValueError(f"recording_id={row.get('recording_id')};method_name={row.get('method_name')};field={key};raw_value={raw!r};reason=out_of_range")
    return value


def aggregate(rows: list[dict[str, str]], mode: str = "formal") -> list[dict]:
    if not rows: raise ValueError("aggregation input is empty")
    missing = REQUIRED - set(rows[0])
    if missing: raise ValueError(f"aggregation input missing fields: {sorted(missing)}")
    keys = [(r["recording_id"], r["method_name"]) for r in rows]
    if len(keys) != len(set(keys)): raise ValueError("duplicate recording_id + method_name")
    expected_status = "formal_valid" if mode == "formal" else "toy"
    bad_status = sorted({r["result_status"] for r in rows if r["result_status"] != expected_status})
    if bad_status: raise ValueError(f"result statuses are not valid for {mode} aggregation: {bad_status}")
    for field in ("evaluation_protocol_version", "label_policy_hash", "split_hash", "label_set"):
        values = {r[field] for r in rows}
        if len(values) != 1 or "" in values: raise ValueError(f"mixed or empty {field}: {sorted(values)}")
    grouped = defaultdict(list)
    for row in rows:
        if row["mapping_mode"] not in {"non_oracle", "oracle_upper_bound"}: raise ValueError("invalid mapping_mode")
        if row["diarization_mode"] not in {"regular", "exclusive"}: raise ValueError("invalid diarization_mode")
        number(row, "evaluated_duration_sec")
        for metric in METRICS: number(row, metric, ratio=True)
        grouped[(row["method_name"], row["config_hash"], row["mapping_mode"], row["diarization_mode"])].append(row)
    output = []
    for (method, config_hash, mapping_mode, diarization_mode), items in sorted(grouped.items()):
        total = sum(number(r, "evaluated_duration_sec") for r in items)
        if total <= 0: raise ValueError(f"method_name={method}; reason=zero_evaluated_duration")
        row = {
            "method_name": method, "method_config_hash": config_hash, "mapping_mode": mapping_mode,
            "diarization_mode": diarization_mode, "recording_count": len(items),
            "valid_recording_count": len(items), "excluded_recording_count": 0,
            "total_evaluated_duration_sec": total,
            "aggregation_status": "formal_valid" if mode == "formal" else "toy_contract_only",
            "input_result_statuses": expected_status,
            "evaluation_protocol_version": items[0]["evaluation_protocol_version"],
            "label_policy_hash": items[0]["label_policy_hash"], "split_hash": items[0]["split_hash"],
            "macro_definition": "equal_weight_per_recording",
            "weighting_definition": "evaluated_duration_sec",
        }
        for metric in METRICS:
            row[f"macro_{metric}"] = sum(number(r, metric, True) for r in items) / len(items)
            row[f"duration_weighted_{metric}"] = sum(number(r, metric, True) * number(r, "evaluated_duration_sec") for r in items) / total
        output.append(row)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Fail-closed macro and evaluated-duration aggregation of per-recording rows.")
    parser.add_argument("--input", required=True); parser.add_argument("--output", required=True)
    parser.add_argument("--aggregation-mode", choices=["formal", "toy"], default="formal")
    args = parser.parse_args()
    with Path(args.input).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    try: output = aggregate(rows, args.aggregation_mode)
    except ValueError as exc: raise SystemExit(str(exc)) from exc
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0])); writer.writeheader(); writer.writerows(output)
    print(f"aggregated {len(rows)} per-session rows into {len(output)} method rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
