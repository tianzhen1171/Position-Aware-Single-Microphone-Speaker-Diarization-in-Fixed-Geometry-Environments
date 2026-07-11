#!/usr/bin/env python
"""Pure inference for a future frozen TFSTEP_D+B artifact bundle.

The runner exits with ``FROZEN_TFSTEP_CHECKPOINT_NOT_AVAILABLE`` when no real
bundle exists and never falls back to fitting.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from run_stage1_frozen_feature_inference import FEATURE_SCHEMA_HASH, FEATURES
    from tfstep_frozen_artifacts import LABEL_TO_IDX, load_bundle
except ImportError:  # package import during tests
    from experiments_paper.scripts.run_stage1_frozen_feature_inference import FEATURE_SCHEMA_HASH, FEATURES
    from experiments_paper.scripts.tfstep_frozen_artifacts import LABEL_TO_IDX, load_bundle


LABELS = list(LABEL_TO_IDX)
META = ["sample_id", "session_id", "sequence_id", "char_index", "char", "start_sec", "end_sec"]
FORBIDDEN = {"gold_label", "gt_speaker", "review_label", "true_label"}


def viterbi_decode(log_probs, boundary_strengths, config):
    n, k = log_probs.shape
    dp = np.full((n, k), -1e9, dtype=np.float32)
    back = np.zeros((n, k), dtype=np.int32)
    dp[0] = log_probs[0]
    for t in range(1, n):
        boundary = boundary_strengths[t]
        for cur in range(k):
            candidates = []
            for prev in range(k):
                transition = 0.0
                if cur != prev:
                    transition += -float(config["switch_penalty"]) + float(config["boundary_gain"]) * boundary
                    if LABELS[cur] == "D" and boundary < float(config["d_enter_boundary_min"]):
                        transition -= float(config["d_weak_enter_penalty"])
                    if LABELS[prev] == "D" and LABELS[cur] == "OTHER" and boundary < float(config["d_exit_boundary_min"]):
                        transition -= float(config["d_exit_penalty"])
                else:
                    transition += float(config["stay_bonus"]) * (1.0 - boundary)
                candidates.append(dp[t - 1, prev] + transition + log_probs[t, cur])
            back[t, cur] = int(np.argmax(candidates))
            dp[t, cur] = candidates[back[t, cur]]
    current = int(np.argmax(dp[-1])); result = [current]
    for t in range(n - 1, 0, -1):
        current = int(back[t, current]); result.append(current)
    return [LABELS[index] for index in reversed(result)]


def read_features(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("TFSTEP feature input is empty")
    if set(rows[0]) & FORBIDDEN:
        raise ValueError("TFSTEP inference input contains forbidden gold/review labels")
    expected = META + FEATURES + ["feature_schema_hash", "boundary_strength", "fallback"]
    if list(rows[0]) != expected:
        raise ValueError("TFSTEP feature column order/schema mismatch")
    if any(row["feature_schema_hash"] != FEATURE_SCHEMA_HASH for row in rows):
        raise ValueError("TFSTEP feature schema hash mismatch")
    return rows


def infer(manifest, classifier, rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["session_id"], row["sequence_id"])].append(row)
    config = manifest["effective_config"]
    output = []
    for key in sorted(grouped):
        sequence = sorted(grouped[key], key=lambda row: int(row["char_index"]))
        values = np.asarray([[float(row[name]) for name in FEATURES] for row in sequence], dtype=np.float32)
        partial = classifier.predict_proba(values)
        full = np.full((len(sequence), len(LABELS)), 1e-6, dtype=np.float32)
        for index, label in enumerate(classifier.classes_):
            full[:, LABEL_TO_IDX[str(label)]] = partial[:, index]
        full[:, LABEL_TO_IDX["D"]] *= float(config["d_emission_boost"]) * float(config["d_prior_scale"])
        threshold = float(config.get("d_threshold", 0.0))
        if threshold > 0:
            full[full[:, LABEL_TO_IDX["D"]] < threshold, LABEL_TO_IDX["D"]] = 1e-8
        full /= full.sum(axis=1, keepdims=True)
        decoded = viterbi_decode(np.log(np.clip(full, 1e-8, 1.0)),
                                 np.asarray([float(row["boundary_strength"]) for row in sequence]), config)
        for row, label in zip(sequence, decoded):
            output.append({**{name: row[name] for name in META}, "pred_label": label,
                           "fallback": row["fallback"], "artifact_version": manifest["artifact_version"],
                           "feature_schema_hash": FEATURE_SCHEMA_HASH})
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Frozen TFSTEP inference; never fits a model.")
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--feature-csv")
    parser.add_argument("--output")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    try:
        manifest, classifier = load_bundle(Path(args.artifact_dir), allow_toy=False)
    except FileNotFoundError:
        raise SystemExit("FROZEN_TFSTEP_CHECKPOINT_NOT_AVAILABLE")
    if args.validate_only:
        print(f"validated {manifest['artifact_version']}")
        return 0
    if not args.feature_csv or not args.output:
        raise SystemExit("--feature-csv and --output are required")
    output = infer(manifest, classifier, read_features(Path(args.feature_csv)))
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    fields = META + ["pred_label", "fallback", "artifact_version", "feature_schema_hash"]
    with out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(output)
    print(f"wrote {len(output)} frozen TFSTEP character predictions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
