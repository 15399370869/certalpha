"""Synchronized A–F benchmark. Every arm freezes before any audit evaluation."""
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import json
import random

import numpy as np
import pandas as pd

from .autonomous_research import GATE, Search, Task
from .factor_repair import FAMILIES
from .iteration_stop import POLICY, replay_stops, stop_reason
from . import research_v216, research_v218
from .research_contract import VERSION
from . import research_v28, research_v29, research_v210, research_v211, research_v212, research_v213, research_v214, research_v215
from .search_evidence_journal import SearchEvidenceJournal, digest, inspect_journal

ARMS = dict(A="random", B="nearest_window", C="direct", D="memory",
            E="memory_diagnostics", F="memory_shuffled_diagnostics")


def contrasts(rows):
    """Average task deltas by cycle before block resampling to avoid counting seeds as dates."""
    lookup = {r["task"]: r for r in rows}
    targets = [r for r in rows if r["task"].endswith("-E")]
    if len(targets) == len(rows):
        return {}
    result = {}
    for arm in "ABCDF":
        pairs = []
        for r in targets:
            other = lookup[r["task"][:-1] + arm]
            pairs.append(pd.Series(r["net"], dtype=float) - pd.Series(other["net"], dtype=float))
        frame = pd.concat(pairs, axis=1).dropna().sort_index()
        n = len(frame)
        key = "E-" + arm
        scheduled = max(r["audit"]["n_scheduled"] for r in rows)
        if n < max(GATE.min_pairs, scheduled * GATE.min_coverage) or any(
            r["failed"] == r["spent"] or r["audit"]["status"] == "insufficient"
            for r in rows if r["task"][-1] in ("E", arm)
        ):
            result[key] = dict(status="insufficient", cycles=n)
            continue
        delta = frame.mean(axis=1).to_numpy()
        rng = np.random.default_rng(1729)
        indices = (rng.integers(n, size=(5000, (n+3)//4, 1)) + np.arange(4)) % n
        samples = delta[indices.reshape(5000, -1)[:, :n]].mean(axis=1)
        lo, hi = np.quantile(samples, [.005, .995])
        result[key] = dict(status="historical_only", cycles=n, tasks=len(pairs),
                           mean_bp=float(delta.mean()*1e4),
                           bonferroni_99pct_bp=[float(lo*1e4), float(hi*1e4)])
    return result


def aggregate(rows):
    metrics = {}
    for arm in sorted({r["task"][-1] for r in rows}):
        group = [r for r in rows if r["task"][-1] == arm]
        spent = sum(r["spent"] for r in group)
        retained = sum(r["kept"] for r in group)
        passed = sum(r["audit"]["status"] == "keep" for r in group)
        metrics[arm] = dict(tasks=len(group), attempts=spent, kept=retained,
                            failed=sum(r["failed"] for r in group),
                            model_requests=sum(r["model_requests"] for r in group),
                            retained_per_attempt=retained/spent, historical_passes=passed,
                            historical_pass_rate=passed/len(group))
    return metrics


def run(out, development, load_audit, *, binding, budget=5, families=("reversal",),
        seeds=(17,), benchmark=False, model=None, workers=1, paired=False, efficient=False, task_only=False,
        diverse=False, uniform=False, quality=False, mechanisms=False, standalone=False, compose=False,
        falsify=False, reconstruct=False, sources=False, adaptive_sources=False):
    if sum((compose,mechanisms,falsify,reconstruct,sources,adaptive_sources)) > 1:
        raise ValueError("choose one mechanism policy")
    mechanisms = mechanisms or compose or falsify or reconstruct or sources or adaptive_sources
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("invalid concurrency")
    if workers > 1 and not hasattr(model, "for_candidate"):
        raise ValueError("parallel calls require separate model clients")
    if (not families or not seeds or len(set(families)) != len(families)
            or len(set(seeds)) != len(seeds) or not set(families) <= FAMILIES.keys()
            or any(type(s) is not int for s in seeds)
            or (benchmark and len(families) < 2)):
        raise ValueError("benchmark needs distinct tasks for negative control")
    arms = ARMS if benchmark else {"E": ARMS["E"]}
    if standalone:
        if (benchmark or paired or efficient or task_only or diverse or uniform or quality or mechanisms
                or workers!=1 or len(families)*len(seeds)*budget>160):
            raise ValueError("V2.13 requires a separate serial search of at most 160 attempts")
        development = research_v213.SinglePeriod(development)
    if quality and (uniform or task_only or diverse or efficient):
        raise ValueError("V2.11 requires its own allocation policy")
    if mechanisms and (quality or uniform or task_only or diverse or efficient or model is not None):
        raise ValueError("V2.12 requires standalone offline allocation")
    diverse = diverse or quality or mechanisms
    if (uniform and (not diverse or model is not None)) or (diverse and task_only):
        raise ValueError("allocation comparison requires offline diversity mode")
    efficient = efficient or diverse
    if task_only and (not efficient or model is not None):
        raise ValueError("task-only comparison requires offline efficient mode")
    if efficient:
        if (benchmark or paired or workers!=1 or len(families)*len(seeds)*budget>160
                or (model is not None and not getattr(model,"task",None))):
            raise ValueError("V2.9 requires a serial search and at most 160 slots")
        arms=research_v29.ARMS
    if paired:
        if not benchmark or budget != 5 or len(families)*len(seeds)*4*budget > 160:
            raise ValueError("paired study requires five rounds and at most 160 model slots")
        arms = research_v28.ARMS
    tasks = [Task(f, s, a) for s in seeds for f in families for a in arms]
    diversity = None
    if sources or adaptive_sources:
        version = research_v218.ADAPTIVE if adaptive_sources else research_v218.FIXED
        diversity = research_v218.Expander([t.name for t in tasks],budget,version)
    elif reconstruct:
        diversity = research_v216.Researcher([t.name for t in tasks],budget)
    elif falsify:
        diversity = research_v215.Falsifier([t.name for t in tasks],budget)
    elif compose:
        diversity = research_v214.Composer([t.name for t in tasks],budget)
    elif mechanisms:
        diversity = research_v212.Mechanisms([t.name for t in tasks],budget)
    elif quality:
        diversity = research_v211.Quality([t.name for t in tasks],budget)
    elif diverse:
        diversity = research_v210.Diversity([t.name for t in tasks],budget,not uniform)
    thresholds = {k: v for k, v in asdict(GATE).items() if k.startswith(("min_", "max_"))}
    protocol = dict(schema="certalpha.autoresearch/v2", source=binding, arms=arms,
                    contract_version=VERSION, neutral_available=development.neutral,
                    tasks=[t.name for t in tasks], budget=budget, gate=thresholds,
                    generator="rules" if model is None else "model", workers=workers,
                    search=[str(development.start.date()), str(development.end.date())],
                    model_task=getattr(model, "task", None), pool_admitted=False,
                    independent_validation=False)
    if sources or adaptive_sources:
        protocol.update(contract_version=version,design=dict(diversity.design))
    elif reconstruct:
        protocol.update(contract_version=research_v216.VERSION,design=dict(research_v216.POLICY))
    elif falsify:
        protocol.update(contract_version=research_v215.VERSION,design=dict(research_v215.POLICY))
    elif compose:
        protocol.update(contract_version=research_v214.VERSION,design=dict(research_v214.POLICY))
    elif mechanisms:
        protocol.update(contract_version=research_v212.VERSION,design=dict(research_v212.POLICY))
    elif quality:
        protocol.update(contract_version=research_v211.VERSION,design=dict(research_v211.POLICY))
    elif diversity:
        protocol.update(contract_version=research_v210.VERSION,
                        design=dict(research_v210.POLICY,redistribution=not uniform))
    elif efficient:
        design=dict(research_v29.POLICY)
        if task_only:
            design["deduplicate"]="task"
        protocol.update(contract_version=research_v29.VERSION,design=design)
    elif not benchmark:
        protocol["stop_policy"] = dict(POLICY)
    if standalone:
        protocol.update(contract_version=research_v213.VERSION, design=dict(research_v213.POLICY))
    if paired:
        protocol.update(contract_version=research_v28.VERSION, design=research_v28.POLICY)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise FileExistsError("existing campaign summary")
    packet=binding.get("preparation")
    if packet is not None:
        from .research_preparation import historical
        if benchmark or paired or packet!=historical(families,development.start):
            raise ValueError("unverified or out-of-scope historical references")
    reference=None
    if binding.get("history_policy"):
        from .research_iteration import attach,VERSION as HISTORY_VERSION
        if benchmark or paired or packet is None or binding["history_policy"]!=HISTORY_VERSION:
            raise ValueError("history comparison requires a prepared search")
        reference=attach(protocol)
    path = out / "events.jsonl"
    journal = SearchEvidenceJournal(path, binding=protocol)
    writer, evaluation = Lock(), Lock()

    def check_cancel():
        if (out / "cancel.request").exists():
            raise InterruptedError("cancelled before next experiment")

    def record(kind, data, observation=None):
        with writer:
            journal.append(kind, data, observation)

    def step(search):
        check_cancel()
        if search.task.arm in "CDEF" and hasattr(model, "for_candidate"):
            search.model = model.for_candidate(f"{search.task.name}/{len(search.history)+1}")
        search.step(donors.get(search.task.name), evaluation_lock=evaluation,
                    version=protocol["contract_version"], keys=menus.get(search.task.name))

    try:
        searches = []
        shared=set() if efficient and not task_only else None
        for t in tasks:
            check_cancel()
            search = Search(t, development, budget+5 if diversity else budget, journal, model,
                            adaptive=not (benchmark or efficient), efficient=efficient, shared=shared,
                            diversity=diversity)
            if packet is not None:
                from .signal_neighbors import Trail
                search.preparation=packet
                search.trail=Trail(development,search.parent_id,search.formula)
            search.reference=reference
            search.iteration_policy=protocol.get("archive_policy")
            search.log = record
            search.log_observed = record
            searches.append(search)
        if diversity:
            by_name={s.task.name:s for s in searches}
            menus,donors={},{}
            for _ in range(budget*len(tasks)):
                parents={t:s.formula for t,s in by_name.items()}
                name=diversity.next_task(parents,shared,development.neutral)
                step(by_name[name])
            for search in searches:
                search.freeze()
        for trial in range(0 if diversity else budget):
            menus = {}
            order = [x for x in searches if not x.frozen]
            if not order:
                break
            if paired:
                by_name = {x.task.name:x for x in searches}
                for x in searches:
                    if x.task.arm in "CE":
                        other = x.task.name[:-1] + {"C":"D", "E":"F"}[x.task.arm]
                        keys = research_v28.paired_menu(x.task.name, trial+1, x.menu(), by_name[other].menu())
                        menus[x.task.name] = menus[other] = keys
                random.Random(f"v28/{trial}").shuffle(order)
            # Snapshot all F parents before any edits. Cyclic permutation has no fixed points.
            donors = {}
            if benchmark:
                for seed in seeds:
                    batch = [x for x in searches if x.task.arm == "F" and x.task.seed == seed]
                    shift = random.Random(f"{seed}/{trial}").randrange(1, len(batch))
                    for current, donor in zip(batch, batch[shift:] + batch[:shift]):
                        donors[current.task.name] = (donor.task.name, donor.feedback())
            if workers == 1:
                for search in order:
                    step(search)
            else:
                # One round barrier. Only model requests overlap, panel reads and writes are serialized.
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(step, order))
            check_cancel()
            for search in order:
                if stop_reason(search.history, budget, search.adaptive):
                    search.freeze()
        check_cancel()
        journal.append("FREEZE", dict(selected={x.task.name: x.parent_id for x in searches}))
        audit = load_audit()
        if "audit" in binding and list(binding["audit"]) != [str(audit.start.date()), str(audit.end.date())]:
            raise ValueError("audit dates differ from protocol")
        if standalone:
            audit = research_v213.SinglePeriod(audit)
        rows = [search.audit(audit) for search in searches]
        summary = dict(protocol=protocol, audit=[str(audit.start.date()), str(audit.end.date())],
                       arms=aggregate(rows), contrasts=contrasts(rows), rows=rows)
        journal.append("END", dict(summary_digest=digest(summary)))
    except Exception as exc:
        journal.append("ABORT", dict(error=type(exc).__name__))
        raise
    finally:
        journal.close()
    summary["tail"] = journal.previous
    with (out / "summary.json").open("x", encoding="utf8") as f:
        json.dump(summary, f, ensure_ascii=False, allow_nan=False, indent=2)
    verify(out)
    return summary


def verify(out):
    path = out / "events.jsonl"
    check = inspect_journal(path)
    summary = json.loads((out / "summary.json").read_text("utf8"))
    if check["pending_count"] or check["tail_sha256"] != summary.pop("tail"):
        raise ValueError("incomplete journal")
    events = [json.loads(line) for line in path.read_text("utf8").splitlines()]
    kinds = [e["kind"] for e in events]
    tasks = summary["protocol"]["tasks"]
    protocol = summary["protocol"]
    if protocol.get("archive_policy") or protocol.get("source",{}).get("history_policy"):
        from .research_iteration import verify_checks
        verify_checks(protocol,events)
    allocations = (replay_stops(events, protocol, summary["rows"]) if "stop_policy" in protocol
                   else {t: protocol["budget"] for t in tasks})
    if protocol.get("contract_version") in (research_v210.VERSION,research_v211.VERSION,research_v212.VERSION,research_v214.VERSION,research_v215.VERSION,research_v216.VERSION,*research_v218.VERSIONS):
        allocations={r["task"]:r["spent"] for r in summary["rows"]}
        if (set(allocations)!=set(tasks) or sum(allocations.values())!=len(tasks)*protocol["budget"]
                or any(type(n) is not int or n%5 or abs(n-protocol["budget"])>5 for n in allocations.values())):
            raise ValueError("invalid shared budget")
    spent = sum(allocations.values())
    if (events[0]["payload"] != summary["protocol"] or kinds.count("ATTEMPT") != spent
            or check["proposal_count"] != spent + len(tasks)
            or kinds.count("FREEZE") != 1 or kinds.count("SELECTION") != len(tasks)
            or kinds[kinds.index("FREEZE"):] != ["FREEZE"] + ["AUDIT"]*len(tasks) + ["END"]
            or events[-1]["payload"]["summary_digest"] != digest(summary)):
        raise ValueError("inconsistent run, budget, freeze or report")
    expected = {f"{task}/{n}" for task in tasks for n in range(1, allocations[task] + 1)}
    attempts = {e["payload"]["candidate_id"] for e in events if e["kind"] == "ATTEMPT"}
    frozen = events[kinds.index("FREEZE")]["payload"]["selected"]
    if (attempts != expected or set(frozen) != set(tasks)
            or frozen != {r["task"]: r["candidate_id"] for r in summary["rows"]}
            or summary["arms"] != aggregate(summary["rows"])):
        raise ValueError("inconsistent allocation or selection")
    verification = dict(verified=True, tasks=len(tasks), attempts=spent, tail=check["tail_sha256"])
    if protocol.get("contract_version") in (research_v29.VERSION,research_v210.VERSION,research_v211.VERSION,research_v212.VERSION,research_v214.VERSION,research_v215.VERSION,research_v216.VERSION,*research_v218.VERSIONS):
        from .autoresearch_review import reconcile
        verification.update(research_v29.replay(events,protocol,summary["rows"],summary["audit"]))
        reconcile(out,summary)
    elif protocol.get("contract_version"):
        from .autoresearch_review import verify_plans
        verification.update(verify_plans(events, summary["protocol"]))
    if protocol.get("contract_version")==research_v213.VERSION:
        verification.update(research_v213.replay(events,protocol,summary["rows"]))
    return verification
