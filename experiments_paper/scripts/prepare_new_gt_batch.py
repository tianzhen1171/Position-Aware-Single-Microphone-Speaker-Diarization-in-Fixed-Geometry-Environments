#!/usr/bin/env python
"""Inventory a new-GT batch without assigning unresolved cockpit labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import wave
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


MANIFEST_SCHEMA_VERSION = "new_gt_inventory_v2"
LABEL_POLICY_VERSION = "confirmed_current_policy"
DEFAULT_POLICY = Path(__file__).resolve().parents[1] / "docs" / "LABEL_POLICY_CURRENT.csv"
FIELDS = [
    "manifest_schema_version", "recording_id", "session_id", "source_recording_id",
    "derivation_group_id", "audio_path", "annotation_path", "asr_path", "metadata_path",
    "audio_sha256", "annotation_sha256", "asr_sha256", "duration_sec", "duration_status",
    "annotation_status", "label_policy_path", "label_policy_version", "label_policy_hash",
    "label_policy_status", "text_qc_status", "time_qc_status", "overlap_qc_status",
    "asr_axis_status", "char_axis_status", "ready_for_split", "ready_for_experiment",
    "fatal_blocker_count", "warning_count", "total_segment_count",
    "total_annotated_duration_sec", "A_count", "A_duration_sec", "B_count", "B_duration_sec",
    "D_count", "D_duration_sec", "NON_ABD_count", "NON_ABD_duration_sec",
    "MULTI_OVERLAP_count", "MULTI_OVERLAP_duration_sec", "INVALID_UNSCORED_count",
    "INVALID_UNSCORED_duration_sec", "unknown_label_count", "overlap_count",
    "overlap_duration_sec", "coverage_gap_duration_sec", "D_segments_per_min",
    "D_duration_ratio", "MULTI_segments_per_min", "MULTI_duration_ratio", "notes",
    "blockers",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_label_policy(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"LABEL_POLICY_NOT_AVAILABLE: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "A": ("A", "no"), "B": ("B", "no"), "D": ("D", "no"),
        "NON_ABD": ("NON_ABD", "no"), "OTH": ("NON_ABD", "no"),
        "MULTI": ("MULTI_OVERLAP", "no"), "empty": ("INVALID_UNSCORED", "no"),
        "C": ("INVALID_UNKNOWN_LABEL", "yes"),
    }
    policy = {row.get("source_label", ""): row for row in rows}
    for source, (normalized, fatal) in required.items():
        row = policy.get(source)
        if not row or row.get("normalized_label") != normalized or row.get("fail_closed", "").lower() != fatal:
            raise ValueError(f"LABEL_POLICY_INCONSISTENT: {source}")
    policy["OTHER"] = dict(policy["OTH"], source_label="OTHER")
    policy["MIX"] = dict(policy["MULTI"], source_label="MIX")
    return policy


def normalize_label(raw: str | None, policy: dict[str, dict[str, str]]) -> tuple[str, bool]:
    source = (raw or "").strip().upper() or "empty"
    if source == "EMPTY": source = "empty"
    row = policy.get(source)
    if row is None:
        return "INVALID_UNKNOWN_LABEL", True
    return row["normalized_label"], row.get("fail_closed", "").lower() == "yes"


def files(root: Path, pattern: str):
    if not pattern: return []
    resolved_root = root.resolve(); output = []
    for path in root.glob(pattern):
        if not path.is_file(): continue
        resolved = path.resolve()
        try: resolved.relative_to(resolved_root)
        except ValueError as exc: raise ValueError(f"UNSAFE_PATH_ESCAPE: {path}") from exc
        output.append(resolved)
    return sorted(output)


def by_stem(paths):
    result = {}
    for path in paths:
        if path.stem in result:
            raise ValueError(f"duplicate stem {path.stem!r}: {result[path.stem]} and {path}")
        result[path.stem] = path.resolve()
    return result


def wav_duration(path: Path):
    if path.suffix.lower() != ".wav":
        return "", "duration_probe_required"
    try:
        with wave.open(str(path), "rb") as handle:
            return f"{handle.getnframes()/handle.getframerate():.6f}", ""
    except Exception as exc:
        return "", f"wav_metadata_error:{type(exc).__name__}"


def audit_segments(segments: list[dict], policy: dict[str, dict[str, str]], audio_duration: float | None) -> dict:
    counts = Counter(); durations = Counter(); blockers: list[str] = []; warnings: list[str] = []
    valid_intervals: list[tuple[float, float, str, str]] = []
    text_fail = time_fail = False
    for index, segment in enumerate(segments):
        segment_id = str(segment.get("segment_id") or f"segment_{index}")
        text = segment.get("text")
        if text is None or not str(text).strip():
            text_fail = True; blockers.append(f"empty_text:{segment_id}")
        try:
            start, end = float(segment.get("start_sec")), float(segment.get("end_sec"))
            if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
                raise ValueError
            if audio_duration is not None and end > audio_duration + 1e-6:
                raise ValueError
        except (TypeError, ValueError):
            time_fail = True; blockers.append(f"invalid_time:{segment_id}"); continue
        label, fatal = normalize_label(segment.get("label"), policy)
        duration = end - start; counts[label] += 1; durations[label] += duration
        if fatal:
            blockers.append(f"fatal_label:{segment_id}:{segment.get('label', '')}")
        valid_intervals.append((start, end, label, segment_id))

    overlap_ids: list[str] = []
    for i, left in enumerate(valid_intervals):
        for right in valid_intervals[i + 1:]:
            if min(left[1], right[1]) > max(left[0], right[0]):
                overlap_ids.append(f"{left[3]}|{right[3]}")
    boundaries = sorted({value for start, end, _, _ in valid_intervals for value in (start, end)})
    overlap_duration = covered_duration = 0.0
    for start, end in zip(boundaries, boundaries[1:]):
        active = [row for row in valid_intervals if row[0] <= start and row[1] >= end]
        if active: covered_duration += end - start
        if len(active) >= 2: overlap_duration += end - start
    if overlap_ids:
        blockers.append("unexpected_overlap:" + ",".join(overlap_ids))
    coverage_gap = max(0.0, audio_duration - covered_duration) if audio_duration is not None else 0.0
    if coverage_gap > 1e-6: warnings.append(f"coverage_gap_sec:{coverage_gap:.6f}")
    total_duration = sum(durations.values())
    denominator_min = audio_duration / 60.0 if audio_duration and audio_duration > 0 else None
    return {
        "counts": counts, "durations": durations, "total_segment_count": len(segments),
        "total_annotated_duration_sec": total_duration,
        "unknown_label_count": counts["INVALID_UNKNOWN_LABEL"],
        "overlap_count": len(overlap_ids), "overlap_duration_sec": overlap_duration,
        "coverage_gap_duration_sec": coverage_gap,
        "text_qc_status": "blocked" if text_fail else "pass",
        "time_qc_status": "blocked" if time_fail else "pass",
        "overlap_qc_status": "blocked" if overlap_ids else "pass",
        "fatal_blockers": blockers, "warnings": warnings,
        "D_segments_per_min": counts["D"] / denominator_min if denominator_min else None,
        "D_duration_ratio": durations["D"] / total_duration if total_duration else None,
        "MULTI_segments_per_min": counts["MULTI_OVERLAP"] / denominator_min if denominator_min else None,
        "MULTI_duration_ratio": durations["MULTI_OVERLAP"] / total_duration if total_duration else None,
    }


def audit_eaf(path: Path, policy: dict[str, dict[str, str]], audio_duration: float | None):
    root = ET.parse(path).getroot()
    slots = {node.attrib["TIME_SLOT_ID"]: int(node.attrib.get("TIME_VALUE", "0"))
             for node in root.findall(".//TIME_SLOT")}
    segments = []
    for tier in root.findall("TIER"):
        if (tier.attrib.get("TIER_ID") or "").strip().lower() not in {"speaker", "role"}:
            continue
        for ann in tier.findall(".//ALIGNABLE_ANNOTATION"):
            start = slots.get(ann.attrib.get("TIME_SLOT_REF1"))
            end = slots.get(ann.attrib.get("TIME_SLOT_REF2"))
            segments.append({
                "segment_id": ann.attrib.get("ANNOTATION_ID", ""),
                "start_sec": None if start is None else start / 1000.0,
                "end_sec": None if end is None else end / 1000.0,
                "label": ann.findtext("ANNOTATION_VALUE"),
                "text": ann.attrib.get("TEXT") or ann.attrib.get("ANNOTATION_TEXT"),
            })
    return audit_segments(segments, policy, audio_duration)


def _metadata_identity(path: Path | None, sid: str) -> tuple[str, str]:
    if path is None:
        return sid, sid
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return sid, sid
    return str(payload.get("source_recording_id") or sid), str(payload.get("derivation_group_id") or payload.get("source_recording_id") or sid)


def build_manifest(
    root: Path, audio_pattern: str, eaf_pattern: str, asr_pattern: str,
    metadata_pattern: str, label_policy_path: Path | None = None,
):
    policy_path = (label_policy_path or DEFAULT_POLICY).resolve()
    policy = load_label_policy(policy_path); policy_hash = sha256_file(policy_path)
    audio, eaf = by_stem(files(root, audio_pattern)), by_stem(files(root, eaf_pattern))
    asr, metadata = by_stem(files(root, asr_pattern)), by_stem(files(root, metadata_pattern))
    session_ids = sorted(set(audio) | set(eaf) | set(asr) | set(metadata))
    rows = []
    for sid in session_ids:
        notes: list[str] = []; blockers: list[str] = []
        duration, duration_note = wav_duration(audio[sid]) if sid in audio else ("", "missing_audio")
        if duration_note:
            blockers.append(duration_note)
        duration_status = "verified" if duration else ("blocked_by_missing_ffprobe" if duration_note == "duration_probe_required" else "blocked")
        audit = None
        if sid in eaf:
            try:
                audit = audit_eaf(eaf[sid], policy, float(duration) if duration else None)
            except Exception as exc:
                blockers.append(f"annotation_parse_error:{type(exc).__name__}")
        else:
            blockers.append("missing_annotation")
        if audit:
            blockers.extend(audit["fatal_blockers"]); notes.extend(audit["warnings"])
        counts = audit["counts"] if audit else Counter(); durations = audit["durations"] if audit else Counter()
        source_id, derivation_id = _metadata_identity(metadata.get(sid), sid)
        asr_status = "present_unverified" if sid in asr and asr[sid].stat().st_size else "missing"
        ready_split = not blockers and duration_status == "verified"
        ready_experiment = ready_split and asr_status == "ready"
        row = {
            "manifest_schema_version": MANIFEST_SCHEMA_VERSION, "recording_id": sid, "session_id": sid,
            "source_recording_id": source_id, "derivation_group_id": derivation_id,
            "audio_path": str(audio.get(sid, "missing")), "annotation_path": str(eaf.get(sid, "missing")),
            "asr_path": str(asr.get(sid, "missing")), "metadata_path": str(metadata.get(sid, "missing")),
            "audio_sha256": sha256_file(audio[sid]) if sid in audio and audio[sid].stat().st_size else "unverified",
            "annotation_sha256": sha256_file(eaf[sid]) if sid in eaf and eaf[sid].stat().st_size else "unverified",
            "asr_sha256": sha256_file(asr[sid]) if sid in asr and asr[sid].stat().st_size else "unverified",
            "duration_sec": duration or "unverified", "duration_status": duration_status,
            "annotation_status": "pass" if audit and not audit["fatal_blockers"] else "blocked",
            "label_policy_path": str(policy_path), "label_policy_version": LABEL_POLICY_VERSION,
            "label_policy_hash": policy_hash, "label_policy_status": "confirmed_current_policy",
            "text_qc_status": audit["text_qc_status"] if audit else "blocked",
            "time_qc_status": audit["time_qc_status"] if audit else "blocked",
            "overlap_qc_status": audit["overlap_qc_status"] if audit else "blocked",
            "asr_axis_status": asr_status, "char_axis_status": "unverified",
            "ready_for_split": str(ready_split).lower(), "ready_for_experiment": str(ready_experiment).lower(),
            "fatal_blocker_count": len(blockers), "warning_count": len(notes),
            "total_segment_count": audit["total_segment_count"] if audit else 0,
            "total_annotated_duration_sec": f"{audit['total_annotated_duration_sec']:.6f}" if audit else "unverified",
            "unknown_label_count": audit["unknown_label_count"] if audit else 0,
            "overlap_count": audit["overlap_count"] if audit else 0,
            "overlap_duration_sec": f"{audit['overlap_duration_sec']:.6f}" if audit else "unverified",
            "coverage_gap_duration_sec": f"{audit['coverage_gap_duration_sec']:.6f}" if audit else "unverified",
            "D_segments_per_min": f"{audit['D_segments_per_min']:.6f}" if audit and audit["D_segments_per_min"] is not None else "unverified",
            "D_duration_ratio": f"{audit['D_duration_ratio']:.6f}" if audit and audit["D_duration_ratio"] is not None else "unverified",
            "MULTI_segments_per_min": f"{audit['MULTI_segments_per_min']:.6f}" if audit and audit["MULTI_segments_per_min"] is not None else "unverified",
            "MULTI_duration_ratio": f"{audit['MULTI_duration_ratio']:.6f}" if audit and audit["MULTI_duration_ratio"] is not None else "unverified",
            "notes": ";".join(notes), "blockers": ";".join(blockers),
        }
        for label in ("A", "B", "D", "NON_ABD", "MULTI_OVERLAP", "INVALID_UNSCORED"):
            row[f"{label}_count"] = counts[label]; row[f"{label}_duration_sec"] = f"{durations[label]:.6f}"
        rows.append(row)

    for hash_field in ("audio_sha256", "annotation_sha256", "asr_sha256"):
        grouped = Counter(row[hash_field] for row in rows if row[hash_field] != "unverified")
        duplicate_hashes = {value for value, count in grouped.items() if count > 1}
        for row in rows:
            if row[hash_field] in duplicate_hashes:
                row["blockers"] += (";" if row["blockers"] else "") + f"duplicate_{hash_field}"
                row["fatal_blocker_count"] = int(row["fatal_blocker_count"]) + 1
                row["ready_for_split"] = row["ready_for_experiment"] = "false"
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Inventory and QC a new-GT batch using the confirmed Commit 1 label policy.")
    parser.add_argument("--batch-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--audio-pattern", required=True)
    parser.add_argument("--eaf-pattern", required=True)
    parser.add_argument("--asr-text-pattern", required=True)
    parser.add_argument("--metadata-pattern", required=True)
    parser.add_argument("--label-policy", default=str(DEFAULT_POLICY))
    args = parser.parse_args()
    rows = build_manifest(Path(args.batch_root), args.audio_pattern, args.eaf_pattern,
                          args.asr_text_pattern, args.metadata_pattern, Path(args.label_policy))
    if not rows:
        raise SystemExit("no batch files matched; no manifest written")
    out = Path(args.output_root)
    try:
        out.resolve().relative_to(Path(args.batch_root).resolve())
    except ValueError:
        pass
    else:
        raise SystemExit("OUTPUT_INPUT_PATH_CONFLICT")
    input_paths = {Path(row[name]).resolve() for row in rows for name in ("audio_path", "annotation_path", "asr_path", "metadata_path") if row[name] not in {"missing", "unverified"}}
    if out.resolve() in input_paths or any(out.resolve() == path.parent for path in input_paths):
        raise SystemExit("OUTPUT_INPUT_PATH_CONFLICT")
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "NEW_GT_BATCH_MANIFEST.csv"
    with manifest.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(rows)
    (out / "NEW_GT_BATCH_QC.json").write_text(json.dumps({"recordings": len(rows), "fatal_recordings": sum(int(r["fatal_blocker_count"]) > 0 for r in rows)}, indent=2), encoding="utf-8")
    print(f"wrote audit manifest {manifest} with {len(rows)} recordings")
    return 2 if any(int(row["fatal_blocker_count"]) > 0 for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
