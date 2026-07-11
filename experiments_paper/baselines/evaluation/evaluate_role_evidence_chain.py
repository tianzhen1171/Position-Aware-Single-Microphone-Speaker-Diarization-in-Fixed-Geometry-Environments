#!/usr/bin/env python
"""Unified role evidence-chain evaluator.

Input must be produced by ``materialize_recording_atomic_timeline.py``. Raw
gold/prediction segments are rejected.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


LABELS = ["A", "B", "D", "NON_ABD"]
MATERIALIZATION_VERSION = "recording_atomic_v1"
REQUIRED_COLUMNS = {
    "materialization_version", "time_axis_validated", "sample_id", "session_id",
    "start_sec", "end_sec", "duration_sec", "gold_active_labels",
    "pred_active_labels", "evaluation_status", "is_evaluable", "gold_label", "pred_label",
}


def read_rows(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def safe_float(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def duration(row):
    return max(0.0, safe_float(row.get("end_sec")) - safe_float(row.get("start_sec")))


def normalize_label(value):
    value = str(value or "").strip().upper()
    return "NON_ABD" if value in {"OTHER", "NON-ABD", "NON_ABD"} else value


def validate_rows(rows):
    if not rows:
        raise ValueError("input contains no evaluation rows")
    missing = REQUIRED_COLUMNS - set(rows[0])
    if missing:
        raise ValueError(f"input is not validated {MATERIALIZATION_VERSION}; missing columns: {sorted(missing)}")
    by_session = defaultdict(list)
    for index, row in enumerate(rows, start=2):
        if row.get("materialization_version") != MATERIALIZATION_VERSION:
            raise ValueError(f"row {index} has unsupported materialization version")
        if str(row.get("time_axis_validated", "")).lower() != "true":
            raise ValueError(f"row {index} has not passed time-axis validation")
        if not row.get("session_id") or row.get("sample_id") != row.get("session_id"):
            raise ValueError(f"row {index} has inconsistent recording identifiers")
        if duration(row) <= 0:
            raise ValueError(f"row {index} has a non-positive evaluation interval")
        if abs(safe_float(row.get("duration_sec")) - duration(row)) > 1e-6:
            raise ValueError(f"row {index} duration_sec does not match its atomic interval")
        evaluable = str(row.get("is_evaluable", "")).lower() == "true"
        active_tokens = {
            token
            for column in ("gold_active_labels", "pred_active_labels")
            for token in str(row.get(column, "")).split("|")
        }
        if "C" in active_tokens or "INVALID_UNKNOWN_LABEL" in active_tokens:
            raise ValueError(f"row {index} contains illegal C/unknown label; evaluation must fail closed")
        if evaluable:
            if row.get("evaluation_status") != "evaluable":
                raise ValueError(f"row {index} has inconsistent evaluable status")
            g = normalize_label(row.get("gold_label"))
            p = normalize_label(row.get("pred_label"))
            if g not in LABELS or p not in LABELS:
                raise ValueError(f"row {index} has invalid scored label gold={g!r}, pred={p!r}")
            if row.get("gold_active_labels") != g or row.get("pred_active_labels") != p:
                raise ValueError(f"row {index} scored labels do not match active-label sets")
        elif row.get("evaluation_status") == "evaluable":
            raise ValueError(f"row {index} marks an evaluable interval as excluded")
        by_session[row["session_id"]].append(row)
    tolerance = 1e-7
    for session_id, session_rows in by_session.items():
        ordered = sorted(session_rows, key=lambda r: (safe_float(r["start_sec"]), safe_float(r["end_sec"])))
        for left, right in zip(ordered, ordered[1:]):
            if abs(safe_float(left["end_sec"]) - safe_float(right["start_sec"])) > tolerance:
                raise ValueError(f"recording {session_id!r} is not a contiguous atomic timeline")


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate(rows):
    confusion_dur = defaultdict(float)
    confusion_seg = defaultdict(int)
    total = 0.0
    correct = 0.0
    abd_total = 0.0
    abd_correct = 0.0
    seg_correct = 0
    abd_seg_total = 0
    abd_seg_correct = 0
    pred_d = 0.0
    gold_d = 0.0
    d_intersection = 0.0

    total_timeline = sum(duration(row) for row in rows)
    excluded = defaultdict(float)
    scored_rows = []
    for row in rows:
        if str(row.get("is_evaluable", "")).lower() != "true":
            excluded[row.get("evaluation_status", "excluded_ambiguous")] += duration(row)
            continue
        scored_rows.append(row)
        g = normalize_label(row.get("gold_label"))
        p = normalize_label(row.get("pred_label"))
        dur = duration(row)
        total += dur
        confusion_dur[(g, p)] += dur
        confusion_seg[(g, p)] += 1
        if g == p:
            correct += dur
            seg_correct += 1
        if g in {"A", "B", "D"}:
            abd_total += dur
            abd_seg_total += 1
            if g == p:
                abd_correct += dur
                abd_seg_correct += 1
        if p == "D":
            pred_d += dur
        if g == "D":
            gold_d += dur
        if g == "D" and p == "D":
            d_intersection += dur

    metrics = {
        "total_duration_sec": total_timeline,
        "evaluated_single_label_duration_sec": total,
        "excluded_multi_overlap_duration_sec": excluded["excluded_multi"],
        "excluded_ambiguous_duration_sec": excluded["excluded_ambiguous"],
        "excluded_invalid_duration_sec": excluded["excluded_invalid"],
        "uncovered_duration_sec": excluded["excluded_uncovered"],
        "evaluation_coverage": total / total_timeline if total_timeline else 0.0,
        "time_weighted_role_accuracy": correct / total if total else 0.0,
        "time_weighted_accuracy": correct / total if total else 0.0,
        "ABD_only_accuracy": abd_correct / abd_total if abd_total else 0.0,
        "segment_majority_accuracy": seg_correct / len(scored_rows) if scored_rows else 0.0,
        "ABD_segment_majority_accuracy": abd_seg_correct / abd_seg_total if abd_seg_total else 0.0,
        "predicted_D_ratio": pred_d / total if total else 0.0,
        "A_pred_as_D_sec": confusion_dur[("A", "D")],
        "B_pred_as_D_sec": confusion_dur[("B", "D")],
        "NON_ABD_pred_as_D_sec": confusion_dur[("NON_ABD", "D")],
        "gold_D_missed_sec": sum(v for (g, p), v in confusion_dur.items() if g == "D" and p != "D"),
        "D_IoU": d_intersection / (gold_d + pred_d - d_intersection) if (gold_d + pred_d - d_intersection) else 0.0,
    }

    for lab in LABELS:
        tp = confusion_dur[(lab, lab)]
        fp = sum(v for (g, p), v in confusion_dur.items() if p == lab and g != lab)
        fn = sum(v for (g, p), v in confusion_dur.items() if g == lab and p != lab)
        precision, recall, f1 = prf(tp, fp, fn)
        metrics[f"{lab}_precision"] = precision
        metrics[f"{lab}_recall"] = recall
        metrics[f"{lab}_f1"] = f1
    metrics["macro_role_f1"] = sum(metrics[f"{lab}_f1"] for lab in LABELS) / len(LABELS)
    return metrics, confusion_dur, confusion_seg


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate role evidence-chain predictions.")
    ap.add_argument("--input", required=True, help="Validated recording_atomic_v1 CSV.")
    ap.add_argument("--metrics-output", required=True)
    ap.add_argument("--confusion-duration-output", required=True)
    ap.add_argument("--confusion-segment-output", required=True)
    args = ap.parse_args()

    rows = read_rows(Path(args.input))
    validate_rows(rows)
    metrics, conf_dur, conf_seg = evaluate(rows)

    mout = Path(args.metrics_output)
    mout.parent.mkdir(parents=True, exist_ok=True)
    with mout.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
        writer.writeheader()
        writer.writerow(metrics)

    for path, data, value_name in [
        (Path(args.confusion_duration_output), conf_dur, "duration_sec"),
        (Path(args.confusion_segment_output), conf_seg, "segment_count"),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["gold_label", "pred_label", value_name])
            writer.writeheader()
            for (g, p), v in sorted(data.items()):
                writer.writerow({"gold_label": g, "pred_label": p, value_name: v})
    print(f"evaluated {len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
