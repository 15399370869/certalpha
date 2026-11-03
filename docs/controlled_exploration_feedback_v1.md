# Controlled exploration decision feedback v1

Approved by user on 2026-11-03. Implementation and verification only; no paid
model calls, new factor campaign, sealed evaluation or service restart.

The existing contribution_loop now builds ResearchFeedback from verified paired
journals through decision_feedback.paired_feedback, sends that same object to
HypothesisAgent and binds the pre-outcome contract hash in its evidence list.
The fixed-ridge path exposes decision_feedback_from_increment; its caller must
provide explicit pool definitions and permitted feedback scope. FunctionLibrary
preserves supplied structured feedback; legacy prescreen records lacking paired
execution evidence remain IC feedback and do not acquire synthetic trade metrics.

Fields: delta_net_utility is augmented minus baseline mean daily net return.
delta_turnover is the difference in cumulative buy+sell notional divided by
initial capital. delta_cost includes explicit commission and stamp tax only;
spread, slippage and impact are already in fills, not separately measured here.
delta_risk is max-drawdown difference only when selected beforehand; otherwise
missing. Positive risk difference means worse. confidence_interval currently
estimates net utility with paired moving-block bootstrap, 95%, 2000 draws,
recorded block, seed and sample count. Other intervals are not fabricated.
Adaptive-search uncertainty is descriptive, not independent confirmation.

Pool identity hashes ordered factor IDs, formulas, params, weights, versions and
any other supplied metadata. Missing/invalid definitions fail explicitly.
Source intervals, universe, rebalance days, protocol/code/data versions and
execution cost policy accompany each observation. Journals must independently
validate, have complete matching dates, starting capital and matching execution
identities except factor hash. Declared protocol must equal actual execution.

failure_category distinguishes technical_error, data_insufficient,
statistical_insufficient, economic_increment_insufficient. A CI crossing zero
or an unestimated interval is statistical insufficiency, not a mechanism failure.
The system suggests smoothing/buffering only as untested hypotheses; it does
not assert that cost caused all performance loss or alter frozen parameters.

Partition gates reject holdout, confirmation, final, forward, mixed and unknown
sources, including nested metadata and pool context. Numeric and interval
allowlists remove unsupported fields; malformed feedback is quarantined per
record so other permitted feedback still renders. Provenance declarations must
be supplied honestly by upstream; these gates do not reconstruct missing logs.

Tests include actual model-request interception (no real call), real production
synthetic journals, full frozen evaluation->feedback->next proposal flow,
fixed-ridge adapter, malformed batch tolerance, small samples, missing risk,
failure categories, different cost identity, journal tampering and nested
sealed metadata. Example JSON is explicitly a synthetic fixture, not HS300
performance evidence. See delivery.json and test XMLs for exact counts.

Shared tree contains other tasks; task-only patch and before snapshots retained.
No shared branch switch, mixed commit, push or PR. Rollback only the reviewed
task patch; do not overwrite subsequent concurrent edits with whole snapshots.
