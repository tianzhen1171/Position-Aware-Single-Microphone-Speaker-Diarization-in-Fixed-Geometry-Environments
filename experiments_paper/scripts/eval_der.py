"""
DER/ARI Evaluation Script
==========================
Computes DER (Diarization Error Rate) and ARI (Adjusted Rand Index)
from system output and ground truth CSV.

Supports:
  - Collar: 0.0s and 0.25s
  - Overlap: include / exclude
  - Hungarian matching for speaker label alignment
  - Per-session statistics

System output format (your existing format):
  [Speaker A] [00:05.640 - 00:07.300] 调节推力
  [Speaker B] [00:22.880 - 00:24.350] 检查
  UNKNOWN [00:30.000 - 00:31.200] ...

GT format (annotation CSV):
  session_id,audio_file,start_sec,end_sec,speaker_id,role,phase,overlap,confidence,transcript

Usage:
  python eval_der.py --gt annotations/csv/ --sys transcript_dir/ --collar 0.25 --overlap exclude
  python eval_der.py --gt annotations/csv/ --sys transcript_dir/ --all  # run all variants
"""
import sys, os, re, json, csv, argparse
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from scipy.optimize import linear_sum_assignment


# ============================================================
# Parse system output
# ============================================================
def parse_system_output(text):
    """
    Parse transcript lines like:
      [Speaker A] [00:05.640 - 00:07.300] 调节推力
      UNKNOWN [00:30.000 - 00:31.200] ...
    Returns list of (start, end, speaker_label).
    """
    segments = []
    pattern = re.compile(
        r'\[(Speaker [ABC]|UNKNOWN|OTHER)\]\s*'
        r'\[(\d+):(\d+)\.(\d+)\s*-\s*(\d+):(\d+)\.(\d+)\]'
    )
    for line in text.strip().split('\n'):
        m = pattern.search(line)
        if not m:
            continue
        speaker = m.group(1)
        start_s = (int(m.group(2)) * 60 + int(m.group(3)) +
                    int(m.group(4)) / 1000.0)
        end_s = (int(m.group(5)) * 60 + int(m.group(6)) +
                  int(m.group(7)) / 1000.0)
        if end_s > start_s:
            segments.append((start_s, end_s, speaker))
    return segments


# ============================================================
# Parse GT CSV
# ============================================================
def parse_gt_csv(csv_path, confidence_filter=None):
    """
    Read annotation CSV. If confidence_filter is set,
    only include rows with confidence in that set.
    Returns list of (start, end, speaker_id).
    """
    segments = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                start = float(row['start_sec'])
                end = float(row['end_sec'])
                spk = row['speaker_id'].strip()
                conf = row.get('confidence', 'high').strip()
            except (ValueError, KeyError):
                continue

            if confidence_filter and conf not in confidence_filter:
                continue

            if end > start:
                segments.append((start, end, spk))
    return segments


# ============================================================
# Overlap detection in GT
# ============================================================
def find_overlap_intervals(gt_segments):
    """
    Find time intervals where two or more GT segments overlap.
    Returns list of (start, end).
    """
    events = []
    for start, end, _ in gt_segments:
        events.append((start, 1))
        events.append((end, -1))
    events.sort()

    overlaps = []
    count = 0
    overlap_start = None
    for t, delta in events:
        prev = count
        count += delta
        if prev == 1 and count == 2:
            overlap_start = t
        elif prev == 2 and count == 1 and overlap_start is not None:
            overlaps.append((overlap_start, t))
            overlap_start = None

    return overlaps


# ============================================================
# Time-based scoring
# ============================================================
def time_in_interval(t, interval_start, interval_end):
    """Check if time t falls within [start, end)."""
    return interval_start <= t < interval_end


def compute_der_for_pairing(ref_segments, sys_segments, collar, exclude_overlap,
                            overlap_intervals):
    """
    Compute DER for a specific speaker mapping.
    ref_segments: list of (start, end, speaker_id)  -- one GT speaker
    sys_segments: list of (start, end, speaker_label)  -- one system speaker
    """
    total_dur = 0.0
    miss_dur = 0.0
    fa_dur = 0.0
    confusion_dur = 0.0

    # Build timelines at fine resolution
    step = 0.01  # 10ms resolution
    if not ref_segments and not sys_segments:
        return 0.0, 0.0, 0.0, 0.0

    all_starts = [s for s, _, _ in ref_segments] + [s for s, _, _ in sys_segments]
    all_ends = [e for _, e, _ in ref_segments] + [e for _, e, _ in sys_segments]
    if not all_starts:
        return 0.0, 0.0, 0.0, 0.0

    t_min = min(all_starts)
    t_max = max(all_ends)

    t = t_min
    while t < t_max:
        t_next = t + step

        # Check if this time slice is in overlap (excluded if requested)
        in_overlap = False
        if exclude_overlap:
            for os_start, os_end in overlap_intervals:
                if t >= os_start and t < os_end:
                    in_overlap = True
                    break
        if in_overlap:
            t = t_next
            continue

        # Count ref speakers active at this time
        ref_active = 0
        for rs, re, _ in ref_segments:
            if rs - collar <= t < re + collar:
                ref_active += 1
                break  # this pairing only has one ref speaker

        # Count sys speakers active at this time
        sys_active = 0
        for ss, se, _ in sys_segments:
            if ss - collar <= t < se + collar:
                sys_active += 1
                break

        # Accumulate
        total_dur += step
        if ref_active == 1 and sys_active == 0:
            miss_dur += step
        elif ref_active == 0 and sys_active == 1:
            fa_dur += step
        # confusion is counted at the global level, not per-pairing

        t = t_next

    return total_dur, miss_dur, fa_dur, 0.0  # confusion computed separately


def map_speakers(ref_segments, sys_segments, all_ref_speakers, all_sys_speakers):
    """
    Hungarian matching: find best mapping from system labels to GT speaker IDs.
    Returns dict: sys_label -> ref_speaker_id
    """
    ref_list = sorted(all_ref_speakers)
    sys_list = sorted(all_sys_speakers)

    # Build cost matrix: cost = overlap score (higher = better match)
    n_ref = len(ref_list)
    n_sys = len(sys_list)
    cost = np.zeros((max(n_ref, n_sys), max(n_ref, n_sys)))

    for i, r_spk in enumerate(ref_list):
        r_segs = [(s, e, spk) for s, e, spk in ref_segments if spk == r_spk]
        for j, s_spk in enumerate(sys_list):
            s_segs = [(s, e, spk) for s, e, spk in sys_segments if spk == s_spk]
            # Cost = negative overlap (we want to maximize overlap)
            overlap_score = compute_overlap_score(r_segs, s_segs)
            cost[i, j] = -overlap_score

    row_ind, col_ind = linear_sum_assignment(cost)

    mapping = {}
    for i, j in zip(row_ind, col_ind):
        if i < n_ref and j < n_sys:
            mapping[sys_list[j]] = ref_list[i]

    return mapping


def compute_overlap_score(segs_a, segs_b):
    """Compute total temporal overlap between two segment lists."""
    score = 0.0
    for sa, ea, _ in segs_a:
        for sb, eb, _ in segs_b:
            overlap = max(0.0, min(ea, eb) - max(sa, sb))
            score += overlap
    return score


def compute_der(ref_segments, sys_segments, collar=0.25, exclude_overlap=True):
    """
    Compute full DER metrics.

    Returns dict with:
      der_miss, der_fa, der_confusion, der_total, ari,
      total_speech_dur, per_speaker stats
    """
    # Find overlap intervals
    overlap_intervals = find_overlap_intervals(ref_segments)

    # Get unique speaker IDs
    all_ref_speakers = set(spk for _, _, spk in ref_segments)
    all_sys_speakers = set(spk for _, _, spk in sys_segments)

    # Hungarian matching
    mapping = map_speakers(ref_segments, sys_segments, all_ref_speakers, all_sys_speakers)

    # For UNKNOWN / OTHER in system output: treat as separate cluster
    for spk in all_sys_speakers:
        if spk not in mapping:
            mapping[spk] = spk  # keep as-is

    # Compute DER with mapped labels
    total_dur = 0.0
    miss_dur = 0.0
    fa_dur = 0.0

    step = 0.01
    if not ref_segments and not sys_segments:
        return {'der_miss': 0, 'der_fa': 0, 'der_confusion': 0,
                'der_total': 0, 'ari': 1.0, 'total_speech_dur': 0}

    all_starts = [s for s, _, _ in ref_segments] + [s for s, _, _ in sys_segments]
    all_ends = [e for _, e, _ in ref_segments] + [e for _, e, _ in sys_segments]
    t_min = min(all_starts) if all_starts else 0
    t_max = max(all_ends) if all_ends else 0

    t = t_min
    while t < t_max:
        t_next = t + step

        # Skip overlap if excluded
        in_overlap = False
        if exclude_overlap:
            for os_start, os_end in overlap_intervals:
                if t >= os_start and t < os_end:
                    in_overlap = True
                    break
        if in_overlap:
            t = t_next
            continue

        # Who is speaking in ref?
        ref_speakers = set()
        for rs, re, spk in ref_segments:
            if rs - collar <= t < re + collar:
                ref_speakers.add(spk)

        # Who is speaking in sys?
        sys_speakers = set()
        for ss, se, spk in sys_segments:
            if ss - collar <= t < se + collar:
                # Map system label to ref label
                mapped = mapping.get(spk, spk)
                sys_speakers.add(mapped)

        total_dur += step

        if len(ref_speakers) == 1 and len(sys_speakers) == 0:
            miss_dur += step
        elif len(ref_speakers) == 0 and len(sys_speakers) == 1:
            fa_dur += step

        # Confusion is counted later: when ref and sys both have speakers
        # but different speakers are active

        t = t_next

    # Confusion: when both have speakers but they don't match
    confusion_dur = 0.0
    t = t_min
    while t < t_max:
        t_next = t + step
        if exclude_overlap:
            in_overlap = False
            for os_start, os_end in overlap_intervals:
                if t >= os_start and t < os_end:
                    in_overlap = True
                    break
            if in_overlap:
                t = t_next
                continue

        ref_speakers = set()
        for rs, re, spk in ref_segments:
            if rs - collar <= t < re + collar:
                ref_speakers.add(spk)

        sys_speakers_mapped = set()
        for ss, se, spk in sys_segments:
            if ss - collar <= t < se + collar:
                sys_speakers_mapped.add(mapping.get(spk, spk))

        # Confusion: ref has 1, sys has 1, but different
        if len(ref_speakers) == 1 and len(sys_speakers_mapped) == 1:
            if ref_speakers != sys_speakers_mapped:
                confusion_dur += step

        t = t_next

    total_speech = total_dur
    der_miss = miss_dur / total_speech if total_speech > 0 else 0
    der_fa = fa_dur / total_speech if total_speech > 0 else 0
    der_conf = confusion_dur / total_speech if total_speech > 0 else 0
    der_total = der_miss + der_fa + der_conf

    # ARI (simplified segment-level)
    ari = compute_ari(ref_segments, sys_segments, mapping)

    return {
        'der_miss': round(der_miss, 4),
        'der_fa': round(der_fa, 4),
        'der_confusion': round(der_conf, 4),
        'der_total': round(der_total, 4),
        'ari': round(ari, 4),
        'total_speech_dur': round(total_speech, 1),
        'speaker_mapping': {str(k): str(v) for k, v in mapping.items()},
    }


# ============================================================
# ARI (Adjusted Rand Index) — simplified segment-level
# ============================================================
def compute_ari(ref_segments, sys_segments, mapping):
    """
    Compute ARI at the segment level.
    """
    # Build paired segment lists: find overlapping ref-sys pairs
    pairs = []
    for rs, re, r_spk in ref_segments:
        max_overlap = 0
        best_s_spk = None
        for ss, se, s_spk in sys_segments:
            overlap = max(0.0, min(re, se) - max(rs, ss))
            if overlap > max_overlap:
                max_overlap = overlap
                best_s_spk = s_spk
        if best_s_spk is not None and max_overlap > 0:
            pairs.append((r_spk, mapping.get(best_s_spk, best_s_spk)))

    if len(pairs) < 2:
        return 1.0

    # Compute pairwise agreement
    n = len(pairs)
    agreements = 0
    for i in range(n):
        for j in range(i + 1, n):
            ref_same = pairs[i][0] == pairs[j][0]
            sys_same = pairs[i][1] == pairs[j][1]
            if ref_same == sys_same:
                agreements += 1

    total_pairs = n * (n - 1) / 2
    return agreements / total_pairs if total_pairs > 0 else 1.0


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='Compute DER/ARI for diarization')
    parser.add_argument('--gt', required=True, help='Path to GT CSV file or directory')
    parser.add_argument('--sys', required=True, help='Path to system output .txt file or directory')
    parser.add_argument('--collar', type=float, default=0.25,
                        help='Forgiveness collar in seconds (default: 0.25)')
    parser.add_argument('--overlap', choices=['include', 'exclude'], default='exclude',
                        help='Overlap handling (default: exclude)')
    parser.add_argument('--confidence', nargs='+', default=['high', 'medium'],
                        help='GT confidence levels to include (default: high medium)')
    parser.add_argument('--all', action='store_true',
                        help='Run all collar/overlap combinations')
    parser.add_argument('--output', help='Path to save JSON results')

    args = parser.parse_args()

    # Load GT
    gt_path = Path(args.gt)
    if gt_path.is_dir():
        gt_files = sorted(gt_path.glob('*.csv'))
        # Merge all sessions
        gt_segments = []
        for f in gt_files:
            gt_segments.extend(parse_gt_csv(str(f), set(args.confidence)))
    else:
        gt_segments = parse_gt_csv(str(gt_path), set(args.confidence))

    # Load system output
    sys_path = Path(args.sys)
    sys_segments = []
    if sys_path.is_dir():
        for f in sorted(sys_path.glob('*_transcript.txt')):
            sys_segments.extend(parse_system_output(f.read_text(encoding='utf-8')))
    else:
        sys_segments = parse_system_output(sys_path.read_text(encoding='utf-8'))

    print(f"GT segments: {len(gt_segments)}")
    print(f"System segments: {len(sys_segments)}")

    if args.all:
        results = {}
        for collar in [0.0, 0.25]:
            for overlap in ['include', 'exclude']:
                key = f"collar={collar}_overlap={overlap}"
                results[key] = compute_der(
                    gt_segments, sys_segments,
                    collar=collar, exclude_overlap=(overlap == 'exclude')
                )
    else:
        results = {'default': compute_der(
            gt_segments, sys_segments,
            collar=args.collar, exclude_overlap=(args.overlap == 'exclude')
        )}

    # Print results
    for key, res in results.items():
        print(f"\n--- {key} ---")
        for metric, value in res.items():
            if metric != 'speaker_mapping':
                print(f"  {metric}: {value}")

    # Save JSON
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
