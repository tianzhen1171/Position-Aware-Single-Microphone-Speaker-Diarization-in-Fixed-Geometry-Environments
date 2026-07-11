#!/usr/bin/env python
"""Pure inference adapter for frozen Stage-1 checkpoints at the 15D feature boundary.

This adapter never constructs a training split and never reads gold labels or
EAF files. It requires deterministic character features prepared independently
of evaluation labels. Raw-audio-to-feature inference is outside this adapter.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


FEATURE_DEFINITIONS = [
    ("char_code_clipped_norm", "min(ord(char), 50000) / 50000"),
    ("is_cjk", "1 for U+4E00..U+9FFF else 0"),
    ("is_digit", "str.isdigit"),
    ("is_ascii_letter", "ASCII A-Z after uppercase"),
    ("char_position_in_parent", "char_index / max(parent_char_count, 1)"),
    ("parent_char_count_clipped_norm", "min(parent_char_count, 80) / 80"),
    ("parent_duration_clipped_norm", "min(parent_duration_sec, 20) / 20"),
    ("activity_A", "normalized activity probability A at character midpoint"),
    ("activity_B", "normalized activity probability B at character midpoint"),
    ("activity_D", "normalized activity probability D at character midpoint"),
    ("activity_NON_ABD", "normalized activity probability NON_ABD at character midpoint"),
    ("fallback_A", "parent fallback one-hot A"),
    ("fallback_B", "parent fallback one-hot B"),
    ("fallback_D", "parent fallback one-hot D"),
    ("fallback_OTHER", "parent fallback one-hot OTHER"),
]
FEATURES = [f"feature_{i:02d}" for i in range(len(FEATURE_DEFINITIONS))]
META = ["sample_id", "session_id", "sequence_id", "char_index", "char", "start_sec", "end_sec"]
FORBIDDEN_INPUT_COLUMNS = {"gold_label", "gt_speaker", "review_label", "true_label"}
EXPECTED_LABEL_TO_IDX = {"A": 0, "B": 1, "D": 2, "OTHER": 3}
EXPECTED_LABEL_ORDER = list(EXPECTED_LABEL_TO_IDX)
METHOD_STATUS = {
    "method_status": "historical_feature_boundary_baseline",
    "checkpoint_status": "complete_for_precomputed_feature_inference",
    "full_chain_status": "diagnostic_only_due_to_supervised_feature_dependency",
    "raw_feature_production_status": "blocked_by_supervised_feature_provenance",
}
EXPECTED_STATE_SHAPES = {
    "lstm.weight_ih_l0": (384, 15), "lstm.weight_hh_l0": (384, 96),
    "lstm.bias_ih_l0": (384,), "lstm.bias_hh_l0": (384,),
    "lstm.weight_ih_l0_reverse": (384, 15), "lstm.weight_hh_l0_reverse": (384, 96),
    "lstm.bias_ih_l0_reverse": (384,), "lstm.bias_hh_l0_reverse": (384,),
    "linear.weight": (4, 192), "linear.bias": (4,),
    "crf.start_transitions": (4,), "crf.end_transitions": (4,), "crf.transitions": (4, 4),
}


def feature_schema_hash() -> str:
    payload = json.dumps(FEATURE_DEFINITIONS, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


FEATURE_SCHEMA_HASH = feature_schema_hash()


def make_model(feat_dim: int, hidden_dim: int, n_labels: int = 4):
    import torch.nn as nn
    from torchcrf import CRF

    class FrozenBiLSTMCRF(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(feat_dim, hidden_dim, num_layers=1, bidirectional=True, batch_first=True)
            self.linear = nn.Linear(hidden_dim * 2, n_labels)
            self.crf = CRF(n_labels, batch_first=True)

        def forward(self, values, mask):
            encoded, _ = self.lstm(values)
            return self.linear(encoded)

    return FrozenBiLSTMCRF()


def load_artifacts(checkpoint_dir: Path, load_weights: bool = True):
    import torch

    paths = sorted(checkpoint_dir.glob("stage1_fold[0-9].pt"))
    if len(paths) != 5:
        raise ValueError(f"expected exactly 5 Stage-1 fold checkpoints, found {len(paths)}")
    artifacts = []
    reference_signature = None
    for path in paths:
        payload = torch.load(path, map_location="cpu")
        required = {"state_dict", "config", "label_to_idx", "idx_to_label"}
        if required - set(payload):
            raise ValueError(f"{path} is incomplete: missing {sorted(required-set(payload))}")
        cfg = payload["config"]
        if (int(cfg.get("feat_dim", -1)) != 15 or int(cfg.get("hidden_dim", -1)) != 96
                or list(cfg.get("label_set", [])) != EXPECTED_LABEL_ORDER):
            raise ValueError(f"{path} has unexpected frozen architecture")
        label_to_idx = {str(k): int(v) for k, v in payload["label_to_idx"].items()}
        idx_to_label = {int(k): str(v) for k, v in payload["idx_to_label"].items()}
        if label_to_idx != EXPECTED_LABEL_TO_IDX or idx_to_label != {v: k for k, v in EXPECTED_LABEL_TO_IDX.items()}:
            raise ValueError(f"{path} has incompatible fold label order")
        signature = {name: (tuple(value.shape), str(value.dtype)) for name, value in payload["state_dict"].items()}
        if set(signature) != set(EXPECTED_STATE_SHAPES) or any(
            signature[name] != (shape, "torch.float32") for name, shape in EXPECTED_STATE_SHAPES.items()
        ):
            raise ValueError(f"{path} has a corrupted/incompatible frozen state signature")
        if reference_signature is None:
            reference_signature = signature
        elif signature != reference_signature:
            raise ValueError(f"{path} has an incompatible state-dict signature")
        model = None
        if load_weights:
            model = make_model(15, 96, 4)
            model.load_state_dict(payload["state_dict"], strict=True)
            model.eval()
        artifacts.append((path, payload, model))
    return artifacts


def read_features(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("feature input is empty")
    fieldnames = list(rows[0])
    columns = set(fieldnames)
    forbidden = columns & FORBIDDEN_INPUT_COLUMNS
    if forbidden:
        raise ValueError(f"feature input contains forbidden evaluation labels: {sorted(forbidden)}")
    expected = META + FEATURES + ["feature_schema_hash"]
    if fieldnames != expected:
        raise ValueError(f"feature column order/schema mismatch: expected {expected}, got {fieldnames}")
    bad_hash_rows = [index for index, row in enumerate(rows, start=2) if row.get("feature_schema_hash") != FEATURE_SCHEMA_HASH]
    if bad_hash_rows:
        raise ValueError(f"feature schema hash mismatch at CSV rows {bad_hash_rows[:10]}")
    return rows


def infer(artifacts, rows):
    import numpy as np
    import torch

    grouped = {}
    for row in rows:
        key = (row["session_id"], row["sequence_id"])
        grouped.setdefault(key, []).append(row)
    output = []
    idx_to_label = {int(k): v for k, v in artifacts[0][1]["idx_to_label"].items()}
    for key in sorted(grouped):
        seq = sorted(grouped[key], key=lambda r: int(r["char_index"]))
        matrix = np.asarray([[float(r[name]) for name in FEATURES] for r in seq], dtype=np.float32)
        tensor = torch.from_numpy(matrix).unsqueeze(0)
        mask = torch.ones(1, len(seq), dtype=torch.bool)
        fold_labels = []
        with torch.no_grad():
            for _, _, model in artifacts:
                emissions = model(tensor, mask)
                decoded = model.crf.decode(emissions, mask=mask)[0]
                fold_labels.append([idx_to_label[int(value)] for value in decoded])
        for index, row in enumerate(seq):
            votes = [labels[index] for labels in fold_labels]
            winner = majority_vote(votes)
            output.append({**{name: row[name] for name in META}, "pred_label": winner,
                           "fold_votes": "|".join(votes), "model_version": "stage1_frozen_5fold_20260710",
                           "feature_schema_hash": FEATURE_SCHEMA_HASH})
    return output


def majority_vote(votes: list[str]) -> str:
    """Deterministic post-CRF five-fold aggregation in frozen label order."""
    if not votes or any(label not in EXPECTED_LABEL_TO_IDX for label in votes):
        raise ValueError("fold votes must be non-empty canonical frozen labels")
    return sorted(
        Counter(votes).items(), key=lambda item: (-item[1], EXPECTED_LABEL_ORDER.index(item[0]))
    )[0][0]


def main() -> int:
    parser = argparse.ArgumentParser(description="Frozen Stage-1 15D-feature inference only.")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--feature-csv")
    parser.add_argument("--output")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--print-feature-schema", action="store_true")
    args = parser.parse_args()
    if args.print_feature_schema:
        print(json.dumps({"feature_columns": FEATURES, "definitions": FEATURE_DEFINITIONS,
                          "feature_schema_hash": FEATURE_SCHEMA_HASH, **METHOD_STATUS}, ensure_ascii=False, indent=2))
        return 0
    artifacts = load_artifacts(Path(args.checkpoint_dir), load_weights=not args.validate_only)
    if args.validate_only:
        print(json.dumps({"status": "artifact_schema_valid", "folds": len(artifacts),
                          "inference_boundary": "precomputed_15d_character_features", **METHOD_STATUS}))
        return 0
    if not args.feature_csv or not args.output:
        raise SystemExit("--feature-csv and --output are required unless --validate-only is used")
    rows = read_features(Path(args.feature_csv))
    output = infer(artifacts, rows)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = META + ["pred_label", "fold_votes", "model_version", "feature_schema_hash"]
    with out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)
    print(f"wrote {len(output)} frozen Stage-1 character predictions to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
