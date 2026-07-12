# Pre-GT Experiment Release Candidate 20260710

- `release_id`: `pre_gt_experiment_rc_20260710`
- `release_status`: `pre_gt_code_and_contract_freeze`
- `release_code_base_commit`: `3c8e37696a36a9db46451f74a97706c4af9bb3ed`
- `label_policy_status`: `confirmed_current_policy`
- `label_policy_reference`: `experiments_paper/docs/LABEL_POLICY_CURRENT.md`
- `mainline_status`: `text_faithful_transition_aware_role_labeling`
- `batch_runner_status`: `safe_plan_validator_only`
- `external_baseline_status`: `schema_checked_blocked_or_placeholder_no_real_inference_claim`
- `evaluation_protocol_status`: `recording_atomic_fail_closed_contract_implemented`
- `formal_training_status`: `not_performed`
- `formal_inference_status`: `not_performed`
- `formal_split_status`: `not_created`
- `formal_result_status`: `not_available`
- `required_for_release_interpretation`: `true`

The code base is the completed Commit 1–5 chain; this manifest never predicts or
self-references the Commit 6 hash:

- `commit_01`: `377a082ca479e936947cdcf2c116755b0d6b6e40`
- `commit_02`: `6da4406af1e2ad2f621718ea7b1bb76178614817`
- `commit_03`: `88321e856d45852b309e4fc0f54bc6dbb47ba841`
- `commit_04`: `48e012b2bd75b0405e68aea05b0b539c69290bb6`
- `commit_05`: `3c8e37696a36a9db46451f74a97706c4af9bb3ed`

## Method status

Historical Stage-1:

- `checkpoint_status`: `complete_for_precomputed_feature_inference`
- `method_position`: `historical_feature_boundary_baseline`
- `full_chain_status`: `diagnostic_only_due_to_supervised_feature_dependency`
- `raw_feature_production`: `blocked_by_supervised_feature_provenance`

Clean Stage-1 v2:

- `method_status`: `clean_stage1_v2_design_and_schema_only`
- `training_status`: `not_authorized`
- `inference_status`: `blocked_by_missing_frozen_artifact`

TFSTEP:

- `artifact_contract`: `implemented_and_toy_contract_tested`
- `frozen_inference`: `blocked_by_missing_real_checkpoint`
- `training_runner_serialization_integration`: `pending_separate_runner_integration_review`

## Active blockers

The active blocker IDs are:

`historical_stage1_raw_feature_production_blocked`,
`clean_stage1_v2_real_feature_adapters_missing`,
`clean_stage1_v2_training_not_authorized`,
`clean_stage1_v2_frozen_artifact_missing`,
`tfstep_real_fitted_checkpoint_missing`,
`tfstep_training_runner_integration_pending_review`,
`real_gpu_audio_smoke_tests_not_completed`,
`pyannote_runtime_or_token_blocked`,
`diarizen_dependency_or_checkpoint_blocked`,
`nemo_wrapper_placeholder_or_incomplete`,
`ecapa_ahc_wrapper_incomplete`,
`corrected_new_gt_not_yet_ingested`,
`formal_session_split_not_created`,
`formal_multi_session_experiments_not_run`, and
`formal_cross_session_evidence_not_available`.

Machine snapshots and local inventories have status
`optional_local_audit_artifact` and
`required_for_release_interpretation=false`. This release has no dependency on
them, local checkpoints, diagnostics directories, or machine-specific paths.
