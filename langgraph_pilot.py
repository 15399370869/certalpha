# -*- coding: utf-8 -*-
"""LangGraph pilot for hypothesis-first, auditable exploratory research.

Specialist agents may propose text and formulae.  Deterministic nodes retain
exclusive control over identity, static checks, diversity gates, trial budget,
tri-state verdicts and the transition to a confirmation *draft*.  The graph
never opens a sealed holdout or publishes a confirmed factor.
"""
from __future__ import annotations

import hashlib
import json
import operator
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Protocol, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .evaluation_protocol import content_hash
from .factor_diversity import expression_similarity
from .factor_search.static_checks import static_check
from .unified_precheck import precheck

PILOT_SCHEMA = "certalpha-langgraph-pilot/1.0.0"
HYPOTHESIS_REQUIRED = (
    "mechanism", "prediction", "observables", "failure_conditions", "scope",
)
VERDICTS = {"passed", "rejected", "insufficient"}


class HypothesisSpecialist(Protocol):
    def propose(self, request: Mapping[str, Any]) -> Mapping[str, Any]: ...


class CandidateSpecialist(Protocol):
    def propose(self, hypothesis: Mapping[str, Any], *, feedback: Mapping[str, Any],
                attempt: int) -> Mapping[str, Any]: ...


class ReviewSpecialist(Protocol):
    def review(self, packet: Mapping[str, Any]) -> Mapping[str, Any]: ...


class PilotState(TypedDict, total=False):
    request: dict[str, Any]
    hypothesis: dict[str, Any]
    candidate: dict[str, Any]
    static_report: dict[str, Any]
    evaluation_report: dict[str, Any]
    diversity_report: dict[str, Any]
    review_report: dict[str, Any]
    fixed_verdict: str
    fixed_reasons: list[str]
    feedback: dict[str, Any]
    candidate_attempt: int
    max_candidate_attempts: int
    budget_remaining: int
    outcome: str
    promotion_approval: dict[str, Any]
    events: Annotated[list[dict[str, Any]], operator.add]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str).encode("utf-8")


def _hash(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _event(node: str, status: str, payload: Mapping[str, Any] | None = None) -> list[dict]:
    safe = dict(payload or {})
    return [{"node": node, "status": status, "at": _now(),
             "payload_sha256": _hash(safe), "payload": safe}]


def _validate_hypothesis(card: Mapping[str, Any]) -> list[str]:
    missing = []
    for key in HYPOTHESIS_REQUIRED:
        value = card.get(key)
        if value is None or value == "" or value == [] or value == {}:
            missing.append(key)
    if not isinstance(card.get("failure_conditions"), list) \
            or len(card.get("failure_conditions", [])) < 2:
        missing.append("failure_conditions(min=2)")
    return sorted(set(missing))


def _combine_verdicts(*verdicts: str) -> str:
    if "rejected" in verdicts:
        return "rejected"
    if any(x not in VERDICTS for x in verdicts) or "insufficient" in verdicts:
        return "insufficient"
    return "passed"


def build_pilot_graph(
    *,
    hypothesis_agent: HypothesisSpecialist,
    candidate_agent: CandidateSpecialist,
    review_agent: ReviewSpecialist,
    evaluator: Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]],
    checkpointer: SqliteSaver | None = None,
):
    """Compile the pilot graph with injected specialists and fixed tools."""

    def hypothesis_node(state: PilotState) -> dict:
        proposed = dict(hypothesis_agent.propose(dict(state.get("request") or {})))
        missing = _validate_hypothesis(proposed)
        if missing:
            report = {"status": "insufficient", "missing": missing}
            return {
                "hypothesis": proposed, "fixed_verdict": "insufficient",
                "fixed_reasons": ["incomplete_hypothesis"],
                "outcome": "stopped_before_formula",
                "events": _event("hypothesis_agent", "insufficient", report),
            }
        body = {k: v for k, v in proposed.items()
                if k not in {"sha256", "registered_at_utc"}}
        proposed["sha256"] = content_hash(body)
        proposed["registered_at_utc"] = _now()
        return {"hypothesis": proposed,
                "events": _event("hypothesis_agent", "registered", {
                    "hypothesis_sha256": proposed["sha256"],
                    "required_fields": list(HYPOTHESIS_REQUIRED)})}

    def after_hypothesis(state: PilotState) -> str:
        return "end" if state.get("outcome") else "candidate"

    def candidate_node(state: PilotState) -> dict:
        attempt = int(state.get("candidate_attempt", 0)) + 1
        proposed = dict(candidate_agent.propose(
            dict(state["hypothesis"]), feedback=dict(state.get("feedback") or {}),
            attempt=attempt))
        proposed["hypothesis_sha256"] = state["hypothesis"]["sha256"]
        proposed["compiled_at_utc"] = _now()
        proposed.setdefault("candidate_id", f"pilot-candidate-{attempt}")
        return {"candidate": proposed, "candidate_attempt": attempt,
                "feedback": {},
                "events": _event("candidate_agent", "proposed", {
                    "candidate_id": proposed["candidate_id"],
                    "hypothesis_sha256": proposed["hypothesis_sha256"],
                    "attempt": attempt,
                    "expression_sha256": _hash(proposed.get("expression", ""))})}

    def static_node(state: PilotState) -> dict:
        candidate = dict(state["candidate"])
        expression = str(candidate.get("expression") or "").strip()
        hypothesis = dict(state["hypothesis"])
        checks: dict[str, Any] = {
            "hypothesis_binding": (
                candidate.get("hypothesis_sha256") == hypothesis.get("sha256")),
            "hypothesis_precedes_formula": (
                str(hypothesis.get("registered_at_utc", ""))
                < str(candidate.get("compiled_at_utc", ""))),
        }
        checks["static"] = static_check(expression) if expression else {
            "ok": False, "reason": "empty_expression"}
        entry = {
            "expression": expression,
            "hypothesis": hypothesis.get("prediction", ""),
            "mechanism": hypothesis.get("mechanism", ""),
            "expected_sign": candidate.get("direction"),
            "family": candidate.get("family", ""),
        }
        checks["precheck"] = precheck(
            entry, "prescreen", budget_remaining=state.get("budget_remaining", 0),
            run_direction_check=True)
        accepted = dict((state.get("request") or {}).get("accepted_expressions") or {})
        symbolic = []
        for factor_id in sorted(accepted):
            try:
                symbolic.append({"factor_id": factor_id,
                                 **expression_similarity(expression, accepted[factor_id])})
            except (SyntaxError, ValueError) as exc:
                symbolic.append({"factor_id": factor_id, "error": type(exc).__name__})
        checks["expression_diversity"] = symbolic
        duplicate = next((x for x in symbolic if x.get("exact_duplicate")
                          or x.get("algebraic_duplicate")
                          or x.get("rank_order_duplicate")), None)
        reasons = []
        if not checks["hypothesis_binding"]:
            reasons.append("hypothesis_binding_mismatch")
        if not checks["hypothesis_precedes_formula"]:
            reasons.append("hypothesis_not_persisted_first")
        if not checks["static"].get("ok"):
            reasons.append("formula_static_rejection")
        if not checks["precheck"].get("allowed"):
            reasons.append("precheck:" + str(checks["precheck"].get("status")))
        if duplicate:
            reasons.append("symbolic_duplicate:" + str(duplicate["factor_id"]))
        verdict = "passed" if not reasons else "rejected"
        return {"static_report": checks, "fixed_verdict": verdict,
                "fixed_reasons": reasons,
                "events": _event("fixed_static_gate", verdict, {
                    "reasons": reasons, "candidate_id": candidate["candidate_id"]})}

    def after_static(state: PilotState) -> str:
        return "explore" if state.get("fixed_verdict") == "passed" else "review"

    def explore_node(state: PilotState) -> dict:
        remaining = int(state.get("budget_remaining", 0))
        if remaining <= 0:
            report = {"execution_status": "not_run",
                      "research_verdict": "insufficient",
                      "reason_codes": ["exploration_budget_exhausted"]}
        else:
            try:
                report = dict(evaluator(state["candidate"], state["hypothesis"]))
            except Exception as exc:  # evaluator failure cannot reject a factor
                report = {"execution_status": "infra_error",
                          "research_verdict": "insufficient",
                          "reason_codes": ["evaluator_exception:" + type(exc).__name__]}
            remaining -= 1
        verdict = str(report.get("research_verdict") or "insufficient")
        if verdict not in VERDICTS:
            report["research_verdict"] = "insufficient"
            report.setdefault("reason_codes", []).append("invalid_evaluator_verdict")
        return {"evaluation_report": report, "budget_remaining": remaining,
                "events": _event("fixed_exploration_evaluator",
                                 report["research_verdict"], {
                    "execution_status": report.get("execution_status"),
                    "research_verdict": report["research_verdict"],
                    "reason_codes": report.get("reason_codes", []),
                    "budget_remaining": remaining})}

    def diversity_node(state: PilotState) -> dict:
        raw = dict((state.get("evaluation_report") or {}).get("diversity") or {})
        output = dict(raw.get("output") or {})
        behavior = dict(raw.get("behavior") or {})
        minimum = float((state.get("request") or {}).get("min_output_novelty", 0.15))
        reasons = []
        if output.get("status") != "computed" or output.get("novelty") is None:
            verdict = "insufficient"
            reasons.append("output_diversity_insufficient")
        elif float(output["novelty"]) < minimum:
            verdict = "rejected"
            reasons.append("output_novelty_below_threshold")
        else:
            verdict = "passed"
        report = {
            "schema_version": "pilot-diversity-gate/1.0.0",
            "verdict": verdict, "reason_codes": reasons,
            "minimum_output_novelty": minimum,
            "expression": state.get("static_report", {}).get(
                "expression_diversity", []),
            "output": output,
            "predictive_behavior": behavior,
            "behavior_gate": "descriptive_only",
            "claim_boundary": (
                "Diversity does not establish incremental predictive value; "
                "that requires a frozen independent comparison."),
        }
        evaluation_verdict = str(state["evaluation_report"]["research_verdict"])
        combined = _combine_verdicts(evaluation_verdict, verdict)
        combined_reasons = list(state["evaluation_report"].get("reason_codes") or []) + reasons
        return {"diversity_report": report, "fixed_verdict": combined,
                "fixed_reasons": combined_reasons,
                "events": _event("fixed_diversity_gate", verdict, {
                    "reason_codes": reasons, "novelty": output.get("novelty"),
                    "threshold": minimum, "behavior_gate": "descriptive_only"})}

    def review_node(state: PilotState) -> dict:
        packet = {
            "candidate_id": state.get("candidate", {}).get("candidate_id"),
            "fixed_verdict": state.get("fixed_verdict", "insufficient"),
            "fixed_reason_codes": list(state.get("fixed_reasons") or []),
            "static": state.get("static_report", {}),
            "evaluation_summary": {
                "execution_status": state.get("evaluation_report", {}).get("execution_status"),
                "research_verdict": state.get("evaluation_report", {}).get("research_verdict"),
                "reason_codes": state.get("evaluation_report", {}).get("reason_codes", []),
            },
            "diversity": state.get("diversity_report", {}),
        }
        review = dict(review_agent.review(packet))
        review["cannot_override_fixed_verdict"] = True
        attempts = int(state.get("candidate_attempt", 0))
        maximum = int(state.get("max_candidate_attempts", 1))
        reasons = list(state.get("fixed_reasons") or [])
        structural = any(x.startswith(("formula_static_rejection", "precheck:",
                                       "symbolic_duplicate:",
                                       "output_novelty_below_threshold")) for x in reasons)
        may_revise = (state.get("fixed_verdict") == "rejected" and structural
                      and attempts < maximum and int(state.get("budget_remaining", 0)) > 0)
        update: dict[str, Any] = {"review_report": review}
        if may_revise:
            update["feedback"] = {
                "reason_codes": reasons,
                "allowed_scope": "structure_or_diversity_only",
                "raw_return_metrics_withheld": True,
            }
            update["outcome"] = ""
        elif state.get("fixed_verdict") == "passed":
            update["outcome"] = "awaiting_confirmation_decision"
        else:
            update["outcome"] = "exploration_" + str(
                state.get("fixed_verdict", "insufficient"))
        update["events"] = _event("review_agent", "recorded", {
            "recommendation": review.get("recommendation"),
            "fixed_verdict": state.get("fixed_verdict"),
            "revision_allowed": may_revise,
            "agent_override_ignored": (
                review.get("recommended_verdict") not in {None, state.get("fixed_verdict")})})
        return update

    def after_review(state: PilotState) -> str:
        if state.get("outcome") == "awaiting_confirmation_decision":
            return "approval"
        if not state.get("outcome") and state.get("feedback"):
            return "candidate"
        return "end"

    def approval_node(state: PilotState) -> dict:
        response = interrupt({
            "kind": "confirmation_draft_decision",
            "candidate_id": state["candidate"]["candidate_id"],
            "fixed_verdict": state["fixed_verdict"],
            "warning": "Approval creates eligibility for a confirmation draft only; no holdout is opened.",
        })
        answer = dict(response) if isinstance(response, Mapping) else {"approve": False}
        approved = answer.get("approve") is True and bool(str(answer.get("reason") or "").strip())
        outcome = ("eligible_for_confirmation_draft" if approved
                   else "confirmation_draft_declined")
        safe = {"approve": approved, "reason": str(answer.get("reason") or "")[:500],
                "actor": str(answer.get("actor") or "human")[:100]}
        return {"promotion_approval": safe, "outcome": outcome,
                "events": _event("human_confirmation_boundary", outcome, safe)}

    builder = StateGraph(PilotState)
    builder.add_node("hypothesis", hypothesis_node)
    builder.add_node("candidate", candidate_node)
    builder.add_node("static_gate", static_node)
    builder.add_node("explore", explore_node)
    builder.add_node("diversity_gate", diversity_node)
    builder.add_node("review", review_node)
    builder.add_node("approval", approval_node)
    builder.add_edge(START, "hypothesis")
    builder.add_conditional_edges("hypothesis", after_hypothesis,
                                  {"candidate": "candidate", "end": END})
    builder.add_edge("candidate", "static_gate")
    builder.add_conditional_edges("static_gate", after_static,
                                  {"explore": "explore", "review": "review"})
    builder.add_edge("explore", "diversity_gate")
    builder.add_edge("diversity_gate", "review")
    builder.add_conditional_edges("review", after_review,
                                  {"candidate": "candidate", "approval": "approval",
                                   "end": END})
    builder.add_edge("approval", END)
    return builder.compile(checkpointer=checkpointer)


class PilotRuntime:
    """Own a SQLite checkpointer and expose start/resume/snapshot operations."""

    def __init__(self, database: str | Path, *, hypothesis_agent: HypothesisSpecialist,
                 candidate_agent: CandidateSpecialist,
                 review_agent: ReviewSpecialist,
                 evaluator: Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]]):
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.database), check_same_thread=False)
        self._saver = SqliteSaver(self._conn)
        self.graph = build_pilot_graph(
            hypothesis_agent=hypothesis_agent, candidate_agent=candidate_agent,
            review_agent=review_agent, evaluator=evaluator,
            checkpointer=self._saver)

    @staticmethod
    def _config(thread_id: str) -> dict:
        if not str(thread_id).strip():
            raise ValueError("thread_id is required")
        return {"configurable": {"thread_id": str(thread_id)}}

    def start(self, thread_id: str, request: Mapping[str, Any], *,
              budget: int = 2, max_candidate_attempts: int = 2) -> dict:
        initial: PilotState = {
            "request": dict(request), "candidate_attempt": 0,
            "max_candidate_attempts": int(max_candidate_attempts),
            "budget_remaining": int(budget), "events": [],
        }
        return self.graph.invoke(initial, config=self._config(thread_id))

    def resume(self, thread_id: str, *, approve: bool, reason: str,
               actor: str = "human") -> dict:
        return self.graph.invoke(Command(resume={
            "approve": bool(approve), "reason": str(reason), "actor": str(actor)}),
            config=self._config(thread_id))

    def snapshot(self, thread_id: str) -> dict:
        snap = self.graph.get_state(self._config(thread_id))
        return {"values": dict(snap.values), "next": list(snap.next),
                "config": dict(snap.config)}

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "PilotRuntime":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class ScriptedHypothesisAgent:
    def __init__(self, card: Mapping[str, Any]):
        self.card = dict(card)

    def propose(self, request: Mapping[str, Any]) -> Mapping[str, Any]:
        return dict(self.card)


class ScriptedCandidateAgent:
    def __init__(self, candidates: Sequence[Mapping[str, Any]]):
        if not candidates:
            raise ValueError("at least one scripted candidate is required")
        self.candidates = [dict(x) for x in candidates]

    def propose(self, hypothesis: Mapping[str, Any], *, feedback: Mapping[str, Any],
                attempt: int) -> Mapping[str, Any]:
        return dict(self.candidates[min(attempt - 1, len(self.candidates) - 1)])


class ScriptedReviewAgent:
    def __init__(self, *, recommended_verdict: str | None = None):
        self.recommended_verdict = recommended_verdict

    def review(self, packet: Mapping[str, Any]) -> Mapping[str, Any]:
        return {
            "recommendation": "retain audit trail and obey fixed gates",
            "recommended_verdict": self.recommended_verdict,
            "observed_reason_codes": list(packet.get("fixed_reason_codes") or []),
        }


__all__ = [
    "PILOT_SCHEMA", "PilotRuntime", "PilotState", "ScriptedCandidateAgent",
    "ScriptedHypothesisAgent", "ScriptedReviewAgent", "build_pilot_graph",
]
