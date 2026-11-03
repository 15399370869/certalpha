# -*- coding: utf-8 -*-
"""LangGraph pilot: hypothesis first, fixed gates, auditable recovery.

Agents propose structured artifacts.  Only deterministic nodes decide identity,
budget, diversity, the tri-state verdict and entry to a confirmation draft.
"""
from __future__ import annotations

import hashlib
import json
import operator
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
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
HYPOTHESIS_REQUIRED = ("mechanism", "prediction", "observables",
                       "failure_conditions", "scope")
VERDICTS = {"passed", "rejected", "insufficient"}
_NOVELTY_GATE = (Path(__file__).resolve().parent.parent / "profiles" /
                 "pku_certalpha" / "novelty_gate_v2.json")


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


def _hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _event(node: str, status: str, payload: Mapping[str, Any] | None = None) -> list[dict]:
    safe = dict(payload or {})
    return [{"node": node, "status": status, "at": _now(),
             "payload_sha256": _hash(safe), "payload": safe}]


def _missing_hypothesis(card: Mapping[str, Any]) -> list[str]:
    missing = [key for key in HYPOTHESIS_REQUIRED
               if card.get(key) in (None, "", [], {})]
    if not isinstance(card.get("failure_conditions"), list) \
            or len(card.get("failure_conditions", [])) < 2:
        missing.append("failure_conditions(min=2)")
    return sorted(set(missing))


def _combine(*states: str) -> str:
    if "rejected" in states:
        return "rejected"
    if "insufficient" in states or any(x not in VERDICTS for x in states):
        return "insufficient"
    return "passed"


def build_pilot_graph(*, hypothesis_agent: HypothesisSpecialist,
                      candidate_agent: CandidateSpecialist,
                      review_agent: ReviewSpecialist,
                      evaluator: Callable[[Mapping[str, Any], Mapping[str, Any]],
                                          Mapping[str, Any]],
                      checkpointer: SqliteSaver | None = None):
    """Compile a small-agent workflow around fixed programmatic gates."""

    def hypothesis_node(state: PilotState) -> dict:
        card = dict(hypothesis_agent.propose(dict(state.get("request") or {})))
        missing = _missing_hypothesis(card)
        if missing:
            return {"hypothesis": card, "fixed_verdict": "insufficient",
                    "fixed_reasons": ["incomplete_hypothesis"],
                    "outcome": "stopped_before_formula",
                    "events": _event("hypothesis_agent", "insufficient",
                                     {"missing": missing})}
        body = {k: v for k, v in card.items()
                if k not in {"sha256", "registered_at_utc"}}
        card["sha256"] = content_hash(body)
        card["registered_at_utc"] = _now()
        return {"hypothesis": card,
                "events": _event("hypothesis_agent", "registered",
                                 {"hypothesis_sha256": card["sha256"]})}

    def candidate_node(state: PilotState) -> dict:
        attempt = int(state.get("candidate_attempt", 0)) + 1
        candidate = dict(candidate_agent.propose(
            state["hypothesis"], feedback=dict(state.get("feedback") or {}),
            attempt=attempt))
        candidate.setdefault("candidate_id", f"pilot-candidate-{attempt}")
        candidate["hypothesis_sha256"] = state["hypothesis"]["sha256"]
        compiled = _now()
        registered = str(state["hypothesis"].get("registered_at_utc") or "")
        if registered and compiled <= registered:
            compiled = (datetime.fromisoformat(registered)
                        + timedelta(microseconds=1)).isoformat(timespec="microseconds")
        candidate["compiled_at_utc"] = compiled
        return {"candidate": candidate, "candidate_attempt": attempt, "feedback": {},
                "events": _event("candidate_agent", "proposed", {
                    "candidate_id": candidate["candidate_id"], "attempt": attempt,
                    "hypothesis_sha256": candidate["hypothesis_sha256"],
                    "expression_sha256": _hash(candidate.get("expression", ""))})}

    def static_node(state: PilotState) -> dict:
        candidate, hypothesis = dict(state["candidate"]), dict(state["hypothesis"])
        expression = str(candidate.get("expression") or "").strip()
        checks: dict[str, Any] = {
            "hypothesis_binding": candidate.get("hypothesis_sha256") == hypothesis.get("sha256"),
            "hypothesis_precedes_formula": (
                str(hypothesis.get("registered_at_utc", ""))
                < str(candidate.get("compiled_at_utc", ""))),
            "static": static_check(expression) if expression else {
                "ok": False, "reason": "empty_expression"},
        }
        checks["precheck"] = precheck({
            "expression": expression, "hypothesis": hypothesis.get("prediction", ""),
            "mechanism": hypothesis.get("mechanism", ""),
            "expected_sign": candidate.get("direction"),
            "family": candidate.get("family", "")}, "prescreen",
            budget_remaining=state.get("budget_remaining", 0),
            run_direction_check=True)
        symbolic = []
        accepted = dict((state.get("request") or {}).get("accepted_expressions") or {})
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
                "events": _event("fixed_static_gate", verdict,
                                 {"candidate_id": candidate["candidate_id"],
                                  "reason_codes": reasons})}

    def explore_node(state: PilotState) -> dict:
        remaining = int(state.get("budget_remaining", 0))
        if remaining <= 0:
            report = {"execution_status": "not_run",
                      "research_verdict": "insufficient",
                      "reason_codes": ["exploration_budget_exhausted"]}
        else:
            try:
                report = dict(evaluator(state["candidate"], state["hypothesis"]))
            except Exception as exc:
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
                    "reason_codes": report.get("reason_codes", []),
                    "budget_remaining": remaining})}

    def diversity_node(state: PilotState) -> dict:
        raw = dict((state.get("evaluation_report") or {}).get("diversity") or {})
        output, behavior = dict(raw.get("output") or {}), dict(raw.get("behavior") or {})
        gate_error = None
        try:
            gate = json.loads(_NOVELTY_GATE.read_text(encoding="utf-8"))
            gate_body = {k: v for k, v in gate.items() if k != "calibration_sha256"}
            if gate.get("calibration_sha256") != content_hash(gate_body):
                raise ValueError("calibration hash mismatch")
            minimum = float(gate["selected"]["threshold"])
            requested = (state.get("request") or {}).get("min_output_novelty")
            if requested is not None and abs(float(requested) - minimum) > 1e-12:
                gate_error = "novelty_threshold_not_registered"
        except Exception as exc:  # noqa: BLE001
            gate, minimum = {}, float("nan")
            gate_error = "novelty_gate_invalid:" + type(exc).__name__
        if gate_error:
            verdict, reasons = "insufficient", [gate_error]
        elif output.get("n_references") == 0:
            verdict, reasons = "insufficient", ["output_reference_library_empty"]
        elif output.get("status") != "computed" or output.get("novelty") is None:
            verdict, reasons = "insufficient", ["output_diversity_insufficient"]
        elif float(output["novelty"]) < minimum:
            verdict, reasons = "rejected", ["output_novelty_below_threshold"]
        else:
            verdict, reasons = "passed", []
        report = {"schema_version": "pilot-diversity-gate/1.0.0",
                  "verdict": verdict, "reason_codes": reasons,
                  "minimum_output_novelty": minimum,
                  "novelty_gate_version": gate.get("gate_version"),
                  "novelty_calibration_sha256": gate.get("calibration_sha256"),
                  "expression": state.get("static_report", {}).get(
                      "expression_diversity", []),
                  "output": output, "predictive_behavior": behavior,
                  "behavior_gate": "descriptive_only",
                  "claim_boundary": (
                      "Diversity does not establish incremental predictive value; "
                      "that requires a frozen independent comparison.")}
        combined = _combine(state["evaluation_report"]["research_verdict"], verdict)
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
                "reason_codes": state.get("evaluation_report", {}).get("reason_codes", [])},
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
            update["feedback"] = {"reason_codes": reasons,
                                  "allowed_scope": "structure_or_diversity_only",
                                  "raw_return_metrics_withheld": True}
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
                review.get("recommended_verdict") not in {
                    None, state.get("fixed_verdict")})})
        return update

    def approval_node(state: PilotState) -> dict:
        response = interrupt({
            "kind": "confirmation_draft_decision",
            "candidate_id": state["candidate"]["candidate_id"],
            "fixed_verdict": state["fixed_verdict"],
            "warning": (
                "Approval creates eligibility for a confirmation draft only; "
                "no holdout is opened.")})
        answer = dict(response) if isinstance(response, Mapping) else {"approve": False}
        approved = answer.get("approve") is True and bool(
            str(answer.get("reason") or "").strip())
        outcome = ("eligible_for_confirmation_draft" if approved
                   else "confirmation_draft_declined")
        safe = {"approve": approved,
                "reason": str(answer.get("reason") or "")[:500],
                "actor": str(answer.get("actor") or "human")[:100]}
        return {"promotion_approval": safe, "outcome": outcome,
                "events": _event("human_confirmation_boundary", outcome, safe)}

    def after_hypothesis(state: PilotState) -> str:
        return "end" if state.get("outcome") else "candidate"

    def after_static(state: PilotState) -> str:
        return "explore" if state.get("fixed_verdict") == "passed" else "review"

    def after_review(state: PilotState) -> str:
        if state.get("outcome") == "awaiting_confirmation_decision":
            return "approval"
        if not state.get("outcome") and state.get("feedback"):
            return "candidate"
        return "end"

    builder = StateGraph(PilotState)
    for name, node in (("hypothesis", hypothesis_node),
                       ("candidate", candidate_node),
                       ("static_gate", static_node),
                       ("explore", explore_node),
                       ("diversity_gate", diversity_node),
                       ("review", review_node), ("approval", approval_node)):
        builder.add_node(name, node)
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
                 evaluator: Callable[[Mapping[str, Any], Mapping[str, Any]],
                                     Mapping[str, Any]]):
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
        initial: PilotState = {"request": dict(request), "candidate_attempt": 0,
                              "max_candidate_attempts": int(max_candidate_attempts),
                              "budget_remaining": int(budget), "events": []}
        return self.graph.invoke(initial, config=self._config(thread_id))

    def resume(self, thread_id: str, *, approve: bool, reason: str,
               actor: str = "human") -> dict:
        return self.graph.invoke(Command(resume={"approve": bool(approve),
            "reason": str(reason), "actor": str(actor)}),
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
        return {"recommendation": "retain audit trail and obey fixed gates",
                "recommended_verdict": self.recommended_verdict,
                "observed_reason_codes": list(packet.get("fixed_reason_codes") or [])}


__all__ = ["PILOT_SCHEMA", "PilotRuntime", "PilotState",
           "ScriptedCandidateAgent", "ScriptedHypothesisAgent",
           "ScriptedReviewAgent", "build_pilot_graph"]

