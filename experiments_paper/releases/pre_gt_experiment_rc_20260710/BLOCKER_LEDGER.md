# Pre-GT Blocker Ledger

The authoritative active set contains these 15 blocker IDs:

1. `historical_stage1_raw_feature_production_blocked`
2. `clean_stage1_v2_real_feature_adapters_missing`
3. `clean_stage1_v2_training_not_authorized`
4. `clean_stage1_v2_frozen_artifact_missing`
5. `tfstep_real_fitted_checkpoint_missing`
6. `tfstep_training_runner_integration_pending_review`
7. `real_gpu_audio_smoke_tests_not_completed`
8. `pyannote_runtime_or_token_blocked`
9. `diarizen_dependency_or_checkpoint_blocked`
10. `nemo_wrapper_placeholder_or_incomplete`
11. `ecapa_ahc_wrapper_incomplete`
12. `corrected_new_gt_not_yet_ingested`
13. `formal_session_split_not_created`
14. `formal_multi_session_experiments_not_run`
15. `formal_cross_session_evidence_not_available`

The machine-readable descriptions, resolution gates, evidence commits, and
severity are in `BLOCKER_LEDGER.csv`. Historical Stage-1 remains usable only at
its precomputed 15D checkpoint boundary. Clean Stage-1 v2 and TFSTEP do not have
real frozen fitted artifacts. External baselines have no completed real audio
inference. Corrected GT, formal split, multi-session experiments, and
cross-session evidence are not yet available.

Resolved contracts are not active blockers: canonical C/OTH/MULTI/empty policy,
recording-atomic timeline, fail-closed evaluator, frozen inference adapter
contract, clean-v2 design/schema contract, ingestion tool, split tool, batch
plan validator, aggregation contract, and cross-module reliability contract.
No blocker may be closed through unauthorized training, test-driven selection,
or reviewed-EAF tuning.
