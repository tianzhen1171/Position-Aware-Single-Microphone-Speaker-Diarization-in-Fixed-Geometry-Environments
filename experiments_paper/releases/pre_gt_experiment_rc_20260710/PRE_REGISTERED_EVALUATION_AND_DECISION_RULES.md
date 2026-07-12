# Pre-registered Evaluation and Decision Rules

## Split and information boundaries

Formal evaluation uses a frozen session-level split. Recordings sharing a
source recording, session, derivation group, or audio identity cannot cross
splits. Test is used once for final frozen evaluation and never for threshold,
window, epoch, checkpoint, method, or subgroup selection. Old reviewed EAF is
historical diagnostic evidence and cannot tune or select a method.

## Evaluation population and accounting

The primary single-label set is A/B/D/NON_ABD. MULTI_OVERLAP remains on the
atomic timeline but is excluded from primary single-label scoring. C or an
unknown illegal label fails the recording evaluation closed. Invalid,
ambiguous, uncovered, MULTI-overlap, evaluated, and total durations are reported
separately with evaluation coverage.

Every recording is materialized and evaluated independently. Report equal-
recording macro and evaluated-duration-weighted summaries separately. Oracle
and non-oracle mapping are separate; regular and exclusive diarization
timelines are separate; diagnostic/toy/schema evidence is separate from formal
evidence.

## Frozen metric and detection rules

Primary role metrics are time-weighted accuracy, macro role F1, and D F1,
interpreted with per-class contamination metrics. D segment detection uses two
pre-registered overlap criteria: B10 counts a gold-D segment detected when a
predicted-D interval overlaps at least 10% of its gold duration; B20 uses 20%.
These definitions and any minimum-duration handling must be frozen before
formal result inspection. No result-dependent subgroup threshold is allowed.

## Model decision and failure rules

A method can advance only if improvement is stable across unseen sessions,
does not collapse A/B/NON_ABD behavior, maintains acceptable coverage, and has
no unresolved leakage or oracle dependency. A single aggregate scalar, a
D-dense clip, improved D recall with severe A/B contamination, or DER alone is
insufficient. Missing artifacts, invalid provenance/hash, illegal labels,
mixed protocol versions, incomplete recordings, or non-formal statuses fail
closed; they are not silently dropped or converted to success.

If the available evidence is not multi-session and cross-session, the maximum
claim is **within-session feasibility; cross-session validation is ongoing**.
Historical 0.6856, 0.6763, and 0.3111 values do not set thresholds, select a
method, or alter these rules.
