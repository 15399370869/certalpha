# P0-2 unified corporate-action settlement — v1

Approval: user explicitly approved P0-2 implementation plan v1 on 2026-11-03.

Implemented: SettlementBook delegates RIGHTS_ISSUE events to RightsSettlement;
portfolio execution and paper accounts share that same book and run_day matcher.
RIGHTS_DEBIT removes actual available account cash before orders; RIGHTS_CREDIT
releases subscribed shares and their subscription cost basis on the availability
date. Pending subscriptions are valued at cost before ex date and raw close after
ex date. They are not cash and cannot be sold. Journal replay reconciles payment,
release, pending balance and value; daily sell fills cannot exceed settled inventory.

Input contract: kind=RIGHTS_ISSUE; unique event_id, instrument, source_ref,
source_sha256, record_date, payment_date, ex_date, share_available_date,
known_at and decision_at (timezone-aware), subscription_decision (subscribe_all
or decline), rights_ratio and subscription_price. Decision and known timestamp
must precede payment opening. Unknown dates, fractional allocation without
evidence, missing payment session and insufficient cash fail explicitly.
Simulation valuation/availability assumptions must be frozen before evaluation.

Backtest entry: run_portfolio_execution(..., corporate_actions=[...]).
Paper API create input accepts rights_events; these are frozen in the account
contract, then included by query on every advance. Paper selection admits rights
from record date, allowing payment before ex date. Account restart replays the
same deterministic ledger; repeated advance does not duplicate entries.
This does not add an automatic all-market rights-announcement crawler or a new
UI subscription control. New future events/decisions require an explicit new
account configuration, not silent mutation of an existing frozen contract.

Verification: 73 pytest cases passed; expanded rights suite 11 passed (8 overlap
the 73, for 76 distinct pytest cases). Standalone accounting regression 11/11.
The initial pytest collection error from a self-executing legacy script is retained
in tests_collection_attempt.xml; the script was rerun separately successfully.
002884 uses archived source hashes, actual close window and 13 execution days
through production SettlementBook + run_day, matching the old independently
computed ledger including cash, sellable shares, pending assets and NAV.
Its payment choice and decision timestamp are historical scenario assumptions,
not reconstructed broker receipts; the mechanical event replay generates no
orders. Order/paper integration is independently covered by production-path tests.

Boundaries: production integration is true for this explicit supported rights
contract. Existing corporate-action feeds are not thereby complete or certified.
No original research protocol, isolated frozen runtime, prior delivery or formal
forward result has been overwritten. No service restart or old-account migration.
Existing accounts remain protected by code drift checks.

Delivery: local source changes, new evidence, before snapshots and task-only patch.
The shared working tree already contains extensive unrelated edits on another
task branch; no branch switch, bulk staging, commit, remote push or PR performed.
For rollback apply the task-only inverse patch after checking concurrent changes;
do not restore whole files over subsequent unrelated work.
