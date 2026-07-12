# Experiment Output Schema

Each `method_name × recording_id` run owns an independent output directory.
Recording timelines are never concatenated. A complete run preserves:

1. prediction artifact plus SHA-256;
2. validated `recording_atomic_v1` half-open materialized timeline plus SHA-256;
3. unified evaluation artifact plus SHA-256;
4. run manifest with code, method, configuration, input, split, label-policy,
   and evaluation-protocol provenance;
5. completion/status marker plus SHA-256; and
6. one per-recording row conforming to `BATCH_RESULT_TEMPLATE.csv`.

The batch aggregate consumes per-recording rows; it never consumes raw
predictions or concatenated timelines. Required Commit-4 aggregation fields are
`recording_id`, `method_name`, `result_status`,
`evaluation_protocol_version`, `label_policy_hash`, `split_hash`,
`config_hash`, `evaluated_duration_sec`, `mapping_mode`, `diarization_mode`,
`label_set`, `time_weighted_role_accuracy`, `macro_role_f1`,
`ABD_only_accuracy`, `D_precision`, `D_recall`, `D_f1`, `D_IoU`, and
`evaluation_coverage`.

Controlled statuses are `planned`, `blocked`, `schema_only`, `placeholder`,
`skipped_valid_existing`, `invalid_existing_output`, `formal_valid`,
`toy_contract_only`, `diagnostic`, and `oracle_upper_bound`. Only a
per-recording unified-evaluator output with `result_status=formal_valid` may
enter formal aggregation. Schema-only, toy, diagnostic, blocked, placeholder,
invalid, and oracle-upper-bound evidence cannot be silently pooled into formal
non-oracle results.

`mapping_mode` is `non_oracle` or `oracle_upper_bound`;
`diarization_mode` is `regular` or `exclusive`. These modes form separate
aggregation groups. C/INVALID_UNKNOWN_LABEL fails closed before a formal
result or success marker is written. MULTI_OVERLAP, invalid, ambiguous, and
uncovered durations are retained as explicit coverage accounting.
