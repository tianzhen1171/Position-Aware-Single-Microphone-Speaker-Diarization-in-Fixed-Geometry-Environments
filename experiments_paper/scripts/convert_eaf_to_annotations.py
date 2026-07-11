"""
Convert ELAN EAF annotations to the experiment annotation CSV schema.

The converter expects tier names used in the corrected cockpit annotation
workflow:
  - Speaker: A/B/D/OTH/MULTI/blank
    A/B/D are independent project roles, OTH is equivalent to NON_ABD,
    MULTI is inseparable mixed speech, and blank is invalid/unscored.
  - Transcript: utterance text
  - Role and Phase may be empty; they are filled with unknown/unclear.

Example:
  python experiments_paper/scripts/convert_eaf_to_annotations.py ^
    --eaf "aviation_test/已订正文件夹/5-12/5-12_校准.eaf" ^
    --audio "aviation_test/已订正文件夹/5-12/5-12.MP3" ^
    --output "experiments_paper/annotations/csv/5-12.csv"
"""

import argparse
import csv
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


FIELDNAMES = [
    "session_id",
    "audio_file",
    "start_sec",
    "end_sec",
    "speaker_id",
    "role",
    "phase",
    "overlap",
    "confidence",
    "transcript",
    "source_label",
]

PILOT_SPEAKERS = {"A", "B"}
VALID_SINGLE_SPEAKERS = PILOT_SPEAKERS | {"D"}


def normalize_tier_id(tier_id):
    return (tier_id or "").replace("\ufeff", "").strip().lower()


def read_eaf(path):
    root = ET.parse(path).getroot()
    time_slots = {
        slot.attrib["TIME_SLOT_ID"]: int(slot.attrib.get("TIME_VALUE", "0"))
        for slot in root.findall(".//TIME_SLOT")
    }

    tiers = {}
    for tier in root.findall("TIER"):
        tier_name = normalize_tier_id(tier.attrib.get("TIER_ID"))
        entries = []
        for ann in tier.findall(".//ALIGNABLE_ANNOTATION"):
            start_ms = time_slots.get(ann.attrib.get("TIME_SLOT_REF1"))
            end_ms = time_slots.get(ann.attrib.get("TIME_SLOT_REF2"))
            if start_ms is None or end_ms is None or end_ms <= start_ms:
                continue
            value = (ann.findtext("ANNOTATION_VALUE") or "").strip()
            entries.append(
                {
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "value": value,
                }
            )
        tiers[tier_name] = entries
    return tiers


def index_by_time(entries):
    return {(item["start_ms"], item["end_ms"]): item["value"] for item in entries}


def normalize_label(raw_speaker):
    label = (raw_speaker or "").strip().upper()
    if label in PILOT_SPEAKERS:
        return label, "pilot", "none", "high"
    if label == "D":
        return label, "independent_role_D", "none", "high"
    if label in {"OTH", "OTHER"}:
        return "NON_ABD", "other", "none", "medium"
    if label == "MULTI":
        return "MULTI_OVERLAP", "mixed_inseparable", "full_unclear", "medium"
    if not label:
        return "INVALID_UNSCORED", "invalid", "full_unclear", "low"
    if label == "C":
        return "INVALID_UNKNOWN_LABEL", "invalid", "full_unclear", "low"
    if "+" in label:
        return label, "unknown", "partial", "medium"
    return "INVALID_UNKNOWN_LABEL", "invalid", "full_unclear", "low"


def infer_overlap(rows):
    rows = sorted(rows, key=lambda r: (float(r["start_sec"]), float(r["end_sec"])))
    for i, row in enumerate(rows):
        if row["overlap"] != "none":
            continue
        start = float(row["start_sec"])
        end = float(row["end_sec"])
        for j in (i - 1, i + 1):
            if j < 0 or j >= len(rows):
                continue
            other = rows[j]
            other_start = float(other["start_sec"])
            other_end = float(other["end_sec"])
            if min(end, other_end) - max(start, other_start) > 0.05:
                row["overlap"] = "partial"
                break
    return rows


def build_rows(eaf_path, audio_path, session_id):
    tiers = read_eaf(eaf_path)
    speaker_entries = tiers.get("speaker", [])
    transcript_by_time = index_by_time(tiers.get("transcript", []))
    role_by_time = index_by_time(tiers.get("role", []))
    phase_by_time = index_by_time(tiers.get("phase", []))

    rows = []
    for item in speaker_entries:
        key = (item["start_ms"], item["end_ms"])
        speaker_id, inferred_role, overlap, confidence = normalize_label(item["value"])
        role = (role_by_time.get(key) or "").strip() or inferred_role
        phase = (phase_by_time.get(key) or "").strip() or "unclear"
        transcript = (transcript_by_time.get(key) or "").strip()
        rows.append(
            {
                "session_id": session_id,
                "audio_file": str(Path(audio_path)),
                "start_sec": f"{item['start_ms'] / 1000:.3f}",
                "end_sec": f"{item['end_ms'] / 1000:.3f}",
                "speaker_id": speaker_id,
                "role": role,
                "phase": phase,
                "overlap": overlap,
                "confidence": confidence,
                "transcript": transcript,
                "source_label": (item["value"] or "").strip(),
            }
        )
    return infer_overlap(rows)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Convert ELAN EAF to annotation CSV.")
    parser.add_argument("--eaf", required=True, help="Input .eaf file.")
    parser.add_argument("--audio", required=True, help="Audio file path to store in CSV.")
    parser.add_argument("--output", required=True, help="Output annotation CSV.")
    parser.add_argument("--session_id", help="Session id. Defaults to EAF stem before first underscore.")
    args = parser.parse_args()

    eaf_path = Path(args.eaf)
    session_id = args.session_id or eaf_path.stem.split("_")[0]
    rows = build_rows(eaf_path, args.audio, session_id)
    write_csv(args.output, rows)

    print(f"Wrote: {args.output}")
    print(f"Rows: {len(rows)}")
    print(f"Speaker distribution: {dict(Counter(r['speaker_id'] for r in rows))}")
    print(f"Role distribution: {dict(Counter(r['role'] for r in rows))}")
    print(f"Overlap distribution: {dict(Counter(r['overlap'] for r in rows))}")
    print(f"Confidence distribution: {dict(Counter(r['confidence'] for r in rows))}")


if __name__ == "__main__":
    main()
