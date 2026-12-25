"""Budgeted proposal -> executable child -> paired decision -> freeze -> audit."""
from dataclasses import asdict, dataclass
from contextlib import nullcontext
import random
from time import perf_counter, process_time

from .bounded_factor_research import compare
from .factor_repair import Formula
from .iteration_stop import stop_reason
from .hypothesis_engine import propose
from . import research_v28, research_v29, research_v211, research_v213, research_v215
from .search_evidence_journal import digest
from .research_contract import GATE, VERSION, Rejected, contract, options, verdict


@dataclass(frozen=True)
class Task:
    family: str
    seed: int
    arm: str = "E"

    @property
    def name(self):
        return f"{self.family}-{self.seed}-{self.arm}"


def judge(root, parent, child):
    # Keep V1 net and signed IC gates and require usable matched composite evidence as well.
    status, reason, stats = compare(GATE, root, parent, child)
    legs = [dict(x, ic=x["composite_ic"]) for x in (root, parent, child)]
    s, r, extra = compare(GATE, *legs)
    stats.update({"composite_" + k: v for k, v in extra.items() if "ic" in k})
    if s == "insufficient" or (status == "keep" and s != "keep"):
        status, reason = s, "composite_" + r
    if "parent_ic_delta" in stats:
        stats["ic_up_net_down"] = stats["parent_ic_delta"] > 0 > stats["parent_net_delta"]
    return dict(status=status, reason=reason, **stats)


def evidence(result):
    return dict(diagnostics=result["diagnostics"], net=result["net"].to_dict(),
                **({"single_schedule":result["single_schedule"]} if "single_schedule" in result else {}),
                daily_ic=[dict(fold_id="development", date=str(t.date()), value=float(x))
                          for t, x in result["ic"].items()])


class Search:
    def __init__(self, task, period, budget, journal, model=None, *, adaptive=False, efficient=False, shared=None, diversity=None):
        self.single = isinstance(period, research_v213.SinglePeriod)
        self.judge = research_v213.judge if self.single else judge
        self.adaptive = adaptive
        self.diversity = diversity
        self.falsify = isinstance(diversity, research_v215.Falsifier)
        self.repair_history = {}
        if type(budget) is not int or not 1 <= budget <= 30 or task.arm not in tuple("ABCDEF"):
            raise ValueError("invalid search policy")
        self.task, self.period, self.budget = task, period, budget
        self.log, self.model = journal.append, model
        # Simple two-argument journal adapters need no timing support.
        self.log_observed = lambda kind, payload, observation: self.log(kind, payload)
        self.history, self.calls, self.frozen = [], 0, False
        self.formula = Formula(task.family)
        self.seen = set() if shared is None else shared
        self.seen.add(self.formula)
        self.efficient = efficient
        self.preparation = self.trail = self.reference = self.iteration_policy = None
        self.parent_id = task.name + "/0"
        self.log("PROPOSAL", dict(candidate_id=self.parent_id, parent_candidates=[],
                                  formula=asdict(self.formula), code=self.formula.code()))
        try:
            self.root = self.parent = period.evaluate(self.formula)
            if self.judge(self.root, self.root, self.root)["status"] == "insufficient":
                raise ValueError("baseline has insufficient paired evidence")
        except Exception as exc:
            self.log("RESULT", dict(candidate_id=self.parent_id, status="FAILED", error=type(exc).__name__))
            raise
        extra = research_v29.extra_evidence(self.root) if efficient else {}
        if self.falsify:
            single = research_v215.single_targets(research_v215._score(period, self.formula))
            extra["single_targets"] = single
            diversity.register(self.parent_id, extra["schedule"], single, extra["targets"])
        self.log("RESULT", dict(candidate_id=self.parent_id, status="EVALUATED",
                                ast_hash=self.formula.identity, **evidence(self.root),
                                **extra))

    def feedback(self):
        last = self.history[-1] if self.history else {}
        return dict(self.parent["diagnostics"], last_test={
            k: v for k, v in last.items() if k not in ("parent", "expression")})

    def menu(self):
        return {k:f for k,f in self.formula.children(self.period.neutral) if f not in self.seen}

    def step(self, donor=None, *, evaluation_lock=None, version=VERSION, keys=None):
        if self.frozen or stop_reason(self.history, self.budget, self.adaptive):
            raise ValueError("closed or exhausted search")
        arm = self.task.arm
        if arm == "F" and (not donor or donor[0] == self.task.name):
            raise ValueError("shuffled diagnostics require a different task")
        source, diagnostics = donor if arm == "F" else (self.task.name, self.feedback())
        n = len(self.history) + 1
        cid = f"{self.task.name}/{n}"
        parent_id, formula, parent = self.parent_id, self.formula, self.parent
        quality = isinstance(self.diversity, research_v211.Quality)
        if quality:
            parent_id = self.diversity.anchor(self.task.name,n,self.seen,self.period.neutral)
            if parent_id != self.parent_id:
                formula, parent = self.repair_history[parent_id]
                diagnostics = dict(parent["diagnostics"], last_test=diagnostics["last_test"])
        if self.efficient:
            allocate=self.diversity.allocation if self.diversity else research_v29.allocation
            menu,plans,allocation=allocate(self.task.name,n,formula,self.seen,
                diagnostics,self.period.neutral,self.model is not None)
        else:
            menu = self.menu()
            plans = (research_v28.plans_for(arm, diagnostics, self.formula, menu, keys)
                     if keys is not None else options(arm, diagnostics, self.formula, menu))
            strategy=None
            if self.iteration_policy and self.iteration_policy["mode"]=="prefer_new":
                from .research_iteration import plan
                plans,strategy=plan(self.iteration_policy,formula,menu,diagnostics)
            allocation=dict(model_request=bool(plans) and arm in "CDEF" and self.model is not None,
                            plans_digest=digest(plans),available=len(plans))
            if strategy is not None:
                allocation["strategy"]=strategy
                if strategy["all_seen"]:
                    allocation["model_request"]=False
            if keys is not None:
                allocation["ordered_edits"]=keys
        uses_model=allocation["model_request"]
        if uses_model:
            from .proposal_review import edit_reviews
            reviews=edit_reviews(arm,plans,self.history)
            allocation=dict(allocation,proposal_reviews=reviews)
        self.log_observed("ATTEMPT", dict(candidate_id=cid, **allocation,
                                 diagnostic_source=source if arm in "EF" else None,
                                 diagnostic_digest=digest(diagnostics) if arm in "EF" else None),
                 dict(eligible_edits=list(plans)))
        self.calls += int(uses_model)
        proposal = dict(candidate_id=cid, parent_candidates=[parent_id])
        client=self.model
        if allocation.get("strategy",{}).get("all_seen"):
            client=None
            proposal["origin"]="history_rule"
        if self.preparation:
            family=self.task.family
            cards=self.preparation["families"][family]
            proposal["references"]=dict(profile=self.preparation["profile"],as_of=self.preparation["as_of"],
                                        ids=[x["number"] for x in cards],sent=bool(cards and uses_model))
            if cards and uses_model:
                from .research_preparation import ContextModel
                client=ContextModel(client,self.preparation,family)
        timing = {}
        def record_result(**result):
            self.log_observed("RESULT",result,timing)
            if self.diversity:
                self.diversity.observe(self.task.name,proposal,result)
        try:
            if self.efficient:
                proposal.update(research_v29.choose(formula,plans,allocation,self.history,client))
                edit,why=proposal["edit"],proposal["hypothesis"]
            elif keys is not None:
                edit, why = research_v28.choose(arm, self.formula, menu, plans, self.history,
                                                 self.model, diagnostics)
                proposal["option_id"] = keys.index(edit)+1
            else:
                edit, why = propose(arm, self.formula, menu, self.history, diagnostics,
                                    random.Random(f"{self.task.family}/{self.task.seed}/{n}"), client,
                                    candidates=plans, standalone=self.single)
            child = menu[edit]
            if uses_model:
                proposal['proposal_review']=reviews[edit]
            make_claim = research_v213.contract if self.single else contract
            claim = make_claim(formula, child, edit, plans[edit], why,
                             f"{source}/{n}" if arm in "EF" else None, uses_model and not self.efficient, version)
            self.seen.add(child)
            proposal.update(edit=edit, hypothesis=why, code=child.code(), formula=asdict(child),
                            contract=claim, falsifier=claim["falsifier"])
        except Exception as exc:
            if self.efficient and not (isinstance(exc,Rejected) and str(exc)=="no_directed_edit"):
                raise
            reason = str(exc) if isinstance(exc, Rejected) else type(exc).__name__
            self.log("PROPOSAL", dict(**proposal, invalid=reason))
            record_result(candidate_id=cid,status="FAILED",phase="proposal",error=reason)
            self.history.append(dict(status="failed", reason="invalid_proposal"))
            return
        if self.trail is not None:
            # Advisory only. Never modify the menu, controller, budget or judge.
            proposal["neighbors"]=self.trail.check(cid,child,parent_id,formula)
        if self.iteration_policy:
            from .research_iteration import check_candidate
            proposal["archive_check"]=(check_candidate(self.reference,child) if self.reference
                                       else dict(status="unavailable"))
        self.log("PROPOSAL", proposal)
        queued = perf_counter()
        try:
            with evaluation_lock or nullcontext():
                started = perf_counter()
                cpu = process_time()
                timing["queue_ms"] = round((started - queued) * 1000, 3)
                try:
                    result = self.period.evaluate(child)
                finally:
                    timing["evaluation_ms"] = round((perf_counter() - started) * 1000, 3)
                    if self.falsify:
                        timing["evaluation_cpu_ms"] = round((process_time()-cpu)*1000,3)
                decision = (research_v211.guarded(judge,self.root,parent,self.parent,result)
                            if quality else self.judge(self.root, self.parent, result))
        except Exception as exc:
            record_result(candidate_id=cid,status="FAILED",phase="evaluation",error=type(exc).__name__)
            self.history.append(dict(edit=edit, status="failed", reason=type(exc).__name__))
            return
        extra = research_v29.extra_evidence(result) if self.efficient else {}
        if self.falsify and decision["status"] == "keep":
            cpu = process_time()
            proof = research_v215.measure(self.period, child, profile=self.diversity.profile)
            decision = self.diversity.guard(decision, child, extra["schedule"], proof, extra["targets"])
            timing["screen_cpu_ms"] = round((process_time()-cpu)*1000,3)
            extra["novelty_evidence"] = proof
        record_result(candidate_id=cid, status="EVALUATED", ast_hash=child.identity,
                                decision=decision, test=verdict(decision), **evidence(result),
                                **extra)
        if quality and cid in self.diversity.misses:
            self.repair_history[cid] = child, result
        if decision["status"] == "keep":
            self.formula, self.parent, self.parent_id = child, result, cid
        self.history.append(dict(edit=edit, parent=proposal["parent_candidates"][0],
                                 expression=child.code(), **decision))

    def freeze(self):
        reason = stop_reason(self.history, self.budget, self.adaptive)
        if self.diversity:
            if sum(self.diversity.spent.values()) != self.diversity.budget*len(self.diversity.tasks):
                raise ValueError("cannot freeze before all shared slots are spent")
            reason = "campaign_budget_exhausted"
        if self.frozen or not reason:
            raise ValueError("incomplete or repeated freeze")
        self.frozen = True
        self.stop = reason
        self.log("SELECTION", dict(task=self.task.name, candidate_id=self.parent_id,
                                   formula=asdict(self.formula), spent=len(self.history),
                                   model_requests=self.calls, stop=reason))

    def audit(self, period):
        if not self.frozen or period.start <= self.period.end or hasattr(self, "audited"):
            raise ValueError("requires one frozen, disjoint historical audit")
        self.audited = True
        root = period.evaluate(Formula(self.task.family))
        chosen = period.evaluate(self.formula)
        decision = self.judge(root, root, chosen)
        audit_proof = {}
        if self.falsify:
            audit_proof = research_v215.audit_evidence(period, self.formula, root, chosen, decision,
                                                       profile=self.diversity.profile)
            decision = self.diversity.decide(decision, self.formula, chosen["schedule"],
                                             audit_proof["proof"])
        if self.formula == Formula(self.task.family):
            decision.update(status="unchanged" if decision["status"] != "insufficient" else "insufficient",
                            reason="no_child_retained")
        dates = sorted(root["picks"].keys() & chosen["picks"].keys())
        overlaps = [len(set(root["picks"][d]) & set(chosen["picks"][d])) / len(root["picks"][d])
                    for d in dates]
        row = dict(task=self.task.name, candidate_id=self.parent_id, formula=asdict(self.formula),
                   audit=decision, spent=len(self.history), model_requests=self.calls,
                   kept=sum(r["status"] == "keep" for r in self.history),
                   failed=sum(r["status"] == "failed" for r in self.history),
                   development_net=self.parent["diagnostics"]["trading"]["net"],
                   historical_net=chosen["diagnostics"]["trading"]["net"],
                   historical_ic=chosen["diagnostics"]["standalone"]["mean"],
                   historical_composite_ic=None if self.single else chosen["diagnostics"]["composite"]["mean"],
                   target_overlap=sum(overlaps)/len(overlaps) if overlaps else None,
                   net=chosen["net"].to_dict(), baseline_net=root["net"].to_dict())
        if self.adaptive:
            row["stop"] = self.stop
        extra = dict(single_evidence=research_v213.audit_evidence(root,chosen)) if self.single else {}
        if self.falsify:
            extra["novelty_audit"] = audit_proof
        self.log("AUDIT", dict(**row, diagnostics=chosen["diagnostics"], **extra))
        return row
