# Cost provenance and generation-time trading design v1

Approved and implemented 2026-11-03. No paid model calls or formal evaluations.

Cost input states are estimated / ledger_verified / unknown. A scalar named
total_cost_bps is not ledger evidence. Only explicitly named early exploration
modes may estimate turnover proxy times round-trip rate (18.8 bps inherited
registered default when not specified); source, window, rate and units persist.
Refine/select/confirm/formal paths cannot fall back. An invalid/tampered journal
never falls back even in early mode. Ledger validation checks cash, inventory,
fees, orders, reference price and slip+impact attribution. Costs are commission
+ stamp tax + signed fill-price effect, divided by starting capital over the
whole window. They are already in net returns and must not be deducted again.
Unfilled/cancelled quantity is an execution diagnostic; opportunity cost unknown.

New source-bound reward v2 carries cost_contract_sha256 separately from the
existing reward-weight contract. profiles/pku_certalpha/cost_provenance_v1.json
is a new contract; unified_candidate_search_protocol_v1.json is unchanged.
unified_reward remains a pure arithmetic/legacy function: audited evaluator
paths use reward_from_evaluation, which enforces provenance and marks unknown
cost ineligible. Old frozen archives are not retroactively re-scored.

Every new HypothesisAgent proposal must provide params.trading_design:
schema, label_horizon_days, expected_holding_days, rebalance_days,
signal_update_days, smoothing {method:none|sma, window}, buffer {method:none},
cost_assumption_ref. Prompts include the current registered cost model and hash.
The contract distinguishes prediction horizon from expected holding; v1 requires
holding=rebalance. It does not promise liquidation on a suspended/blocked day.
SMA and periodic signal refresh run on historical prefixes; missing scheduled
signals remain missing. Other buffer/exit rules fail explicitly, not silently.

Orchestrator forwards the design into the portfolio executor. The executor
rejects contradictory rebalance overrides and binds design hash to the journal
and execution-input hash. Cost verification checks this binding when the caller
provides its trading design. Legacy specs without design remain readable; the
new generation path cannot silently omit it.

Configuration identity includes canonical formula plus the full trading design;
formula_family_hash groups variants. Main process and configured v2 search
register before evaluation, append completion/failure records and retain global
trial IDs. The main process reuses its existing global trial count (no double
count); v2 configured runs consume one count per attempted configuration.
Evaluator output must acknowledge the frozen configuration or becomes an
engineering failure. No automatic horizon sweep or best-only export is added.

ResearchFeedback now includes paired ledger cost provenance alongside the prior
explicit-fee delta definition; it does not rename explicit fees as total cost.
Tests cover three source states, invented scalar, tamper, fee/price-effect
reconciliation, no double deduction, generation parsing/revision, period conflict,
prefix transforms, 5/10-day registration including failures, execution binding,
and the full model-feedback path using synthetic data.

See delivery.json and XMLs for actual counts. Cost examples are synthetic fixture
results, not evidence of a live strategy. Shared source changes are delivered
with task-only patch and before snapshots. No shared branch switch, mixed Git
commit, push, PR, service restart or frozen-account migration was performed.
Rollback by reviewed task patch only; do not overwrite later concurrent work.
