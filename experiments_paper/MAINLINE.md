# Project Mainline

The research mainline is **Text-Faithful Transition-Aware Role Labeling for
Cockpit ASR Evidence Chains**.

## Scope and main flow

This project is not ordinary speaker diarization, recording-local cluster
renaming, keyword-based role classification, or a hard-segment-then-classify
cascade. Its intended flow is:

`audio → Qwen3-ASR text/character axis → role-independent acoustic/channel/transition evidence → character-level A/B/D/NON_ABD role sequence → text-faithful evidence segments`.

Text supplies the ASR character axis, character/sentence alignment, continuity,
merge/split readability, and support for recognizing domain terminology. Text
keywords, role dictionaries, and semantic rules must not directly decide A, B,
or D identity. Character order and content remain text-faithful.

SCD, presence, boundary, and acoustic-change signals are soft transition
evidence, never hard segmentation truth. The current 8D representation is
`current_8d_v1_relative_acoustic_channel_fingerprint`: a relative acoustic and
channel fingerprint, not spatial coordinates, geometric localization, or
speaker location.

## Canonical label policy

The sole operational source is
`experiments_paper/docs/LABEL_POLICY_CURRENT.md` (Commit 1): A→A, B→B, D→D,
NON_ABD→NON_ABD, OTH/OTHER→NON_ABD, MULTI/MIX→MULTI_OVERLAP, empty→
INVALID_UNSCORED, and C→INVALID_UNKNOWN_LABEL with fatal fail-closed handling.
MULTI_OVERLAP remains on the timeline but is excluded from primary single-label
evaluation with explicit duration and coverage accounting.

## Current method capabilities

- Historical Stage-1: `checkpoint_status=complete_for_precomputed_feature_inference`;
  `method_position=historical_feature_boundary_baseline`;
  `full_chain_status=diagnostic_only_due_to_supervised_feature_dependency`;
  `raw_feature_production=blocked_by_supervised_feature_provenance`.
- Clean Stage-1 v2: `method_status=clean_stage1_v2_design_and_schema_only`;
  `training_status=not_authorized`;
  `inference_status=blocked_by_missing_frozen_artifact`.
- TFSTEP: `artifact_contract=implemented_and_toy_contract_tested`;
  `frozen_inference=blocked_by_missing_real_checkpoint`;
  `training_runner_serialization_integration=pending_separate_runner_integration_review`.
- Role-evidence-chain batch runner: `safe_plan_validator_only`; it does not
  execute a model.
- External diarization baselines remain schema-checked, blocked, or placeholder
  capabilities. No real external-baseline inference is claimed.

Historical 0.6856 and 0.6763 values are within-recording/precomputed-feature
diagnostics; 0.3111 is a historical external diagnostic only. None is a clean
baseline, externally validated formal result, cross-session claim, or deployable result.

## Formal sequence after corrected GT

`corrected GT completed → ingestion/QC → recording/session inventory → label/time/text/overlap readiness → frozen session-level split → frozen feature/checkpoint inference → per-recording materialization → unified evaluation → aggregation → method comparison and decision`.

No method, parameter, window, epoch, or checkpoint may be selected from test
results before or after split freezing. Old reviewed EAF is historical D-dense
stress-test and diagnostic evidence only—not a tuning set, final test set,
formal multi-session evidence, or clean external validation.

## Reporting invariants

Every result records session/split identity, configuration and code/model
provenance, text-fidelity audit, oracle/teacher use, total and evaluated
duration, all excluded-duration categories, and evaluation coverage. Recordings
are materialized and evaluated independently; timelines are never concatenated.
