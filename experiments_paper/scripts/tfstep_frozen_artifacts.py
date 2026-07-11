#!/usr/bin/env python
"""Versioned serialization for future TFSTEP fitted inference artifacts.

This module does not fit a model. It serializes an already-fitted emission
pipeline together with every state needed by a separate pure-inference runner.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    from run_stage1_frozen_feature_inference import FEATURE_DEFINITIONS, FEATURES, FEATURE_SCHEMA_HASH
except ImportError:  # package import during tests
    from experiments_paper.scripts.run_stage1_frozen_feature_inference import (
        FEATURE_DEFINITIONS, FEATURES, FEATURE_SCHEMA_HASH,
    )


ARTIFACT_VERSION = "tfstep_frozen_artifact_v1"
LABEL_TO_IDX = {"A": 0, "B": 1, "D": 2, "OTHER": 3}
ARTIFACT_ORIGINS = {"real_training", "toy_test"}
TRANSITION_KEYS = [
    "switch_penalty", "boundary_gain", "stay_bonus", "d_emission_boost",
    "d_prior_scale", "d_threshold", "d_mode", "d_enter_boundary_min",
    "d_weak_enter_penalty", "d_exit_boundary_min", "d_exit_penalty",
]


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_hash(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256_bytes(payload.encode("utf-8"))


class ToyProbabilityClassifier:
    """Non-fitted deterministic object used only for serialization regression."""

    def __init__(self):
        self.classes_ = np.asarray(["A", "B", "D", "OTHER"])

    def predict_proba(self, values):
        rows = len(values)
        return np.tile(np.asarray([[0.4, 0.3, 0.1, 0.2]], dtype=np.float64), (rows, 1))


def _is_serialized_tfstep_pipeline(classifier) -> bool:
    """Require the future real bundle to preserve scaler + LR, not any object."""
    steps = getattr(classifier, "named_steps", None)
    if not isinstance(steps, dict):
        return False
    names = {type(step).__name__ for step in steps.values()}
    return "StandardScaler" in names and "LogisticRegression" in names


def save_bundle(
    output_dir: Path,
    classifier,
    effective_config: dict,
    train_sessions: list[str],
    source_hashes: dict,
    code_hash: str,
    artifact_origin: str = "real_training",
) -> dict:
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"refusing to overwrite non-empty artifact directory: {output_dir}")
    if not hasattr(classifier, "predict_proba") or not hasattr(classifier, "classes_"):
        raise ValueError("classifier is not fitted/usable for probability inference")
    if artifact_origin not in ARTIFACT_ORIGINS:
        raise ValueError(f"unsupported TFSTEP artifact origin: {artifact_origin}")
    missing_config = [key for key in TRANSITION_KEYS if effective_config.get(key) is None]
    if missing_config:
        raise ValueError(f"effective config missing frozen decode parameters: {missing_config}")
    if artifact_origin == "real_training":
        if not train_sessions or not source_hashes or len(code_hash) != 64:
            raise ValueError("real TFSTEP artifacts require train sessions, source hashes, and a SHA256 code hash")
        if not _is_serialized_tfstep_pipeline(classifier):
            raise ValueError("real TFSTEP artifact requires serialized StandardScaler + LogisticRegression pipeline")
    classes = [str(value) for value in classifier.classes_]
    if not set(classes).issubset(LABEL_TO_IDX) or len(classes) < 2:
        raise ValueError(f"invalid classifier classes: {classes}")
    output_dir.mkdir(parents=True, exist_ok=True)
    classifier_bytes = pickle.dumps(classifier, protocol=pickle.HIGHEST_PROTOCOL)
    classifier_path = output_dir / "emission_pipeline.pkl"
    classifier_path.write_bytes(classifier_bytes)
    manifest = {
        "artifact_version": ARTIFACT_VERSION,
        "artifact_origin": artifact_origin,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "classifier_file": classifier_path.name,
        "classifier_sha256": sha256_bytes(classifier_bytes),
        "classifier_classes": classes,
        "feature_columns": FEATURES,
        "feature_definitions": FEATURE_DEFINITIONS,
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "label_to_idx": LABEL_TO_IDX,
        "effective_config": effective_config,
        "effective_config_hash": canonical_hash(effective_config),
        "transition_parameters": {key: effective_config.get(key) for key in TRANSITION_KEYS},
        "train_sessions": sorted(train_sessions),
        "train_session_manifest_hash": canonical_hash(sorted(train_sessions)),
        "source_hashes": source_hashes,
        "code_hash": code_hash,
        "preprocessing_state": "serialized_inside_emission_pipeline",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def load_bundle(input_dir: Path, allow_toy: bool = False):
    input_dir = Path(input_dir)
    manifest_path = input_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("FROZEN_TFSTEP_CHECKPOINT_NOT_AVAILABLE")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest.get("artifact_version") != ARTIFACT_VERSION:
        raise ValueError("unsupported TFSTEP artifact version")
    origin = manifest.get("artifact_origin")
    if origin not in ARTIFACT_ORIGINS:
        raise ValueError("unsupported TFSTEP artifact origin")
    if origin != "real_training" and not allow_toy:
        raise ValueError("toy artifact cannot be used as a real TFSTEP checkpoint")
    if manifest.get("feature_schema_hash") != FEATURE_SCHEMA_HASH:
        raise ValueError("TFSTEP feature schema hash mismatch")
    if manifest.get("feature_columns") != FEATURES:
        raise ValueError("TFSTEP feature order mismatch")
    if manifest.get("label_to_idx") != LABEL_TO_IDX:
        raise ValueError("TFSTEP label order mismatch")
    classifier_path = input_dir / manifest.get("classifier_file", "")
    if not classifier_path.exists():
        raise FileNotFoundError("FROZEN_TFSTEP_CHECKPOINT_NOT_AVAILABLE")
    classifier_bytes = classifier_path.read_bytes()
    if sha256_bytes(classifier_bytes) != manifest.get("classifier_sha256"):
        raise ValueError("TFSTEP classifier artifact hash mismatch")
    classifier = pickle.loads(classifier_bytes)
    if [str(value) for value in classifier.classes_] != manifest.get("classifier_classes"):
        raise ValueError("TFSTEP classifier classes mismatch")
    return manifest, classifier
