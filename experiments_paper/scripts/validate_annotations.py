"""
Annotation CSV Validator
========================
Checks every annotation file for format errors BEFORE experiments run.
Run this on each session's CSV immediately after annotation is exported.

Usage:
    python validate_annotations.py path/to/session_01.csv
    python validate_annotations.py path/to/annotations/csv/  # batch mode
"""
import sys, os, csv
from pathlib import Path
from collections import Counter

VALID_SPEAKER_IDS = {'A', 'B', 'C', 'UNKNOWN', 'OTHER', 'A+B', 'A+UNKNOWN', 'B+UNKNOWN'}
VALID_ROLES = {'captain', 'first_officer', 'supervisor', 'atc', 'other', 'unknown'}
VALID_PHASES = {'chat', 'operation', 'checklist', 'instruction', 'atc', 'unclear'}
VALID_OVERLAP = {'none', 'partial', 'full', 'full_unclear'}
VALID_CONFIDENCE = {'high', 'medium', 'low', 'unknown'}

MIN_SEGMENT_SEC = 0.0     # warn if shorter than this
MAX_SEGMENT_SEC = 60.0    # warn if longer than this
MAX_GAP_SEC = 300.0       # warn if gap between consecutive segments exceeds this


def validate_file(csv_path):
    errors = []
    warnings = []
    rows = []

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        required_cols = {'session_id', 'audio_file', 'start_sec', 'end_sec',
                         'speaker_id', 'role', 'phase', 'overlap', 'confidence',
                         'transcript'}
        actual_cols = set(reader.fieldnames) if reader.fieldnames else set()
        missing = required_cols - actual_cols
        if missing:
            errors.append(f"Missing columns: {missing}")
            return errors, warnings, rows

        for i, row in enumerate(reader, start=2):  # row 1 is header
            line_num = i
            rows.append(row)

            # --- Required fields present ---
            for col in ['start_sec', 'end_sec', 'speaker_id', 'role', 'phase',
                        'overlap', 'confidence']:
                if not row.get(col, '').strip():
                    errors.append(f"Line {line_num}: empty '{col}'")
                    continue

            # --- start_sec / end_sec ---
            try:
                start = float(row['start_sec'])
                end = float(row['end_sec'])
            except ValueError:
                errors.append(f"Line {line_num}: non-numeric start_sec or end_sec")
                continue

            if start >= end:
                errors.append(f"Line {line_num}: start_sec >= end_sec ({start} >= {end})")

            dur = end - start
            if dur < MIN_SEGMENT_SEC:
                warnings.append(f"Line {line_num}: duration {dur:.2f}s < {MIN_SEGMENT_SEC}s")
            if dur > MAX_SEGMENT_SEC:
                errors.append(f"Line {line_num}: duration {dur:.1f}s > {MAX_SEGMENT_SEC}s")

            # --- Enumerated fields ---
            spk = row['speaker_id'].strip()
            if spk not in VALID_SPEAKER_IDS:
                errors.append(f"Line {line_num}: invalid speaker_id '{spk}'")

            role = row['role'].strip()
            if role not in VALID_ROLES:
                errors.append(f"Line {line_num}: invalid role '{role}'")

            phase = row['phase'].strip()
            if phase not in VALID_PHASES:
                errors.append(f"Line {line_num}: invalid phase '{phase}'")

            overlap = row['overlap'].strip()
            if overlap not in VALID_OVERLAP:
                errors.append(f"Line {line_num}: invalid overlap '{overlap}'")

            conf = row['confidence'].strip()
            if conf not in VALID_CONFIDENCE:
                errors.append(f"Line {line_num}: invalid confidence '{conf}'")

            # --- transcript ---
            if not row.get('transcript', '').strip():
                warnings.append(f"Line {line_num}: empty transcript")

        # --- Cross-row checks ---
        if rows:
            # Check chronological order
            for j in range(len(rows) - 1):
                try:
                    e1 = float(rows[j]['end_sec'])
                    s2 = float(rows[j+1]['start_sec'])
                    gap = s2 - e1
                    if gap > MAX_GAP_SEC:
                        warnings.append(
                            f"Large gap ({gap:.0f}s) between line {j+2} and {j+3}: "
                            f"end={e1:.1f} -> start={s2:.1f}"
                        )
                    if gap < 0 and gap < -0.05:  # allow 50ms tolerance
                        # Check if this is legitimate overlap
                        ov1 = rows[j]['overlap'].strip()
                        ov2 = rows[j+1]['overlap'].strip()
                        if ov1 == 'none' and ov2 == 'none':
                            errors.append(
                                f"Overlapping segments ({abs(gap):.2f}s) but overlap=none: "
                                f"line {j+2} end={e1:.2f} / line {j+3} start={s2:.2f}"
                            )
                except (ValueError, KeyError):
                    pass

    return errors, warnings, rows


def print_statistics(rows):
    if not rows:
        return
    stats = {
        'total_segments': len(rows),
        'speaker_ids': Counter(r['speaker_id'].strip() for r in rows),
        'roles': Counter(r['role'].strip() for r in rows),
        'phases': Counter(r['phase'].strip() for r in rows),
        'overlaps': Counter(r['overlap'].strip() for r in rows),
        'confidences': Counter(r['confidence'].strip() for r in rows),
    }
    durations = []
    for r in rows:
        try:
            durations.append(float(r['end_sec']) - float(r['start_sec']))
        except (ValueError, KeyError):
            pass
    if durations:
        stats['total_duration'] = sum(durations)
        stats['mean_duration'] = sum(durations) / len(durations)
        stats['min_duration'] = min(durations)
        stats['max_duration'] = max(durations)

    print("\n--- Session Statistics ---")
    for k, v in stats.items():
        if isinstance(v, Counter):
            print(f"  {k}:")
            for item, count in v.most_common():
                print(f"    {item}: {count}")
        else:
            print(f"  {k}: {v:.1f}" if isinstance(v, float) else f"  {k}: {v}")


def main():
    paths = sys.argv[1:]
    if not paths:
        print("Usage: python validate_annotations.py <csv_file_or_directory> [...]")
        sys.exit(1)

    all_ok = True
    for path_str in paths:
        p = Path(path_str)
        files = list(p.glob('*.csv')) if p.is_dir() else [p]
        if not files:
            print(f"WARNING: No CSV files found in {path_str}")
            continue

        for f in sorted(files):
            print(f"\n{'='*60}")
            print(f"Validating: {f.name}")
            print('='*60)
            errors, warnings, rows = validate_file(str(f))

            if errors:
                all_ok = False
                print(f"\n  ERRORS ({len(errors)}):")
                for e in errors:
                    print(f"    ❌ {e}")

            if warnings:
                print(f"\n  WARNINGS ({len(warnings)}):")
                for w in warnings:
                    print(f"    ⚠️  {w}")

            if not errors and not warnings:
                print("  ✅ All checks passed.")

            print_statistics(rows)

    if not all_ok:
        print("\n❌ Some files have ERRORS. Fix before running experiments.")
        sys.exit(1)
    else:
        print("\n✅ All files validated successfully.")


if __name__ == '__main__':
    main()
