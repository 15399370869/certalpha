"""Post-freeze analysis. No planner imports or consumes this module."""
from collections import Counter

from . import VALIDATION, VERSIONS
from .engine import arm_name, screened
from .hypotheses import EVENTS, supported


def _results(rows, ids):
    if ids is None:
        return None
    by_id = {t["candidate_id"]: t["idea"]["mechanism"] for t in rows}
    names = sorted({by_id[cid] for cid in ids})
    if len(names) != len(ids):
        raise ValueError("a mechanism was counted more than once in a seed")
    return names


def _losing_control(check):
    """Why did the more complex explanation fail its additional stress test?"""
    if check["status"] == "keep":
        return "passed"
    if check["status"] == "discard":
        return "below_hurdle"
    scenarios = [s for s in check.get("scenarios", ()) if s["extra_bp"] > 0]
    if any(s["locked"] for s in scenarios):
        return "unresolved_exit"
    if any(s.get("low_bp", 1) <= 0 for s in scenarios):
        return "uncertain"
    return "incomplete"


def route_metrics(trials):
    # Count each proposed hypothesis once. The reason distribution below is per stock test.
    result = {}
    for route in ("rebuild", *EVENTS):
        rows = [t for t in trials if (t["route"] == "rebuild" if route == "rebuild"
                                    else t["idea"]["spec"]["channel"] == route)]
        if not rows:
            continue
        tests = [r for t in rows for r in t["rows"]]
        counts = Counter(r["decision"]["reason"] for r in tests)
        original = [screened(t) for t in rows if t.get("trigger")]
        pending = [r for r in tests if r["decision"]["reason"] == "support_or_control"]
        # Count each deferred stock test once even if several rivals share a locked holding.
        deferred = Counter()
        for row in pending:
            issues = {_losing_control(c) for c in row["controls"].values()}
            unresolved, uncertain = "unresolved_exit" in issues, "uncertain" in issues
            deferred["both" if unresolved and uncertain else "unresolved_exit" if unresolved
                     else "uncertain" if uncertain else "other"] += 1
        result[route] = dict(
            slots=len(rows), unique_formulas=len({t["idea"]["identity"] for t in rows}),
            mechanisms=len({t["idea"]["mechanism"] for t in rows}),
            groups=len(tests), supported=sum(supported(r["event_support"]) for r in tests),
            ordinary=sum(r["gate"]["status"] == "keep" for r in tests),
            passed=sum(r["decision"]["status"] == "keep" for r in tests),
            reasons=dict(counts), consensus=sum(t["consensus"] == "keep" for t in rows),
            triggers=dict(Counter(t["trigger"]["cause"] for t in rows if t.get("trigger"))),
            restored=sum(t["recovered"] for t in original),
            deferred=dict(deferred),
            counterexample_results=dict(Counter(t["reason"] for t in original)),
            rival_checks=dict(Counter(_losing_control(c) for r in tests for c in r["controls"].values())),
        )
    return result


def _paired(settings, summary, by_arm, reference, target):
    pairs = []
    for seed in settings["seeds"]:
        a, b = (arm_name(v, seed) for v in (reference, target))
        left, right = by_arm[a], by_arm[b]
        if len(left) != len(right) or any(x["family"] != y["family"] for x, y in zip(left, right)):
            raise ValueError("budgets or parent families do not match")
        va, vb = (summary["arms"][k] for k in (a, b))
        ia = [t["idea"]["identity"] for t in left]
        ib = [t["idea"]["identity"] for t in right]
        ma, mb = _results(left, va["passed"]), _results(right, vb["passed"])
        tested = ma is not None and mb is not None
        pairs.append(dict(seed=seed, slots=len(left),
                          changed_positions=sum(x != y for x, y in zip(ia, ib)),
                          changed_routes=sum(x["route"] != y["route"] for x, y in zip(left, right)),
                          added_formulas=len(set(ib) - set(ia)),
                          selected_delta=len(vb["selected"]) - len(va["selected"]),
                          before=len(ma) if tested else None, after=len(mb) if tested else None,
                          delta=len(mb) - len(ma) if tested else None,
                          gained=sorted(set(mb) - set(ma)) if tested else None,
                          lost=sorted(set(ma) - set(mb)) if tested else None))
    # Avoid interpreting two uses of the same stock history as two independent experiments.
    enough = len(pairs) >= 2 and all(p["delta"] is not None for p in pairs)
    return dict(reference=reference, target=target, pairs=pairs,
                improved=all(p["delta"] > 0 for p in pairs) if enough else None)


def compare(summary, by_arm, checks):
    """Paired counts, unique mechanisms, and a separate root pressure diagnostic."""
    settings = summary["settings"]
    versions = [v for v in VERSIONS if v in settings["versions"]]
    contrasts = list(zip(versions, versions[1:]))
    if len(versions) > 2:
        contrasts.append((versions[0], versions[-1]))
    results = {}
    for version in versions:
        arms = [arm_name(version, s) for s in settings["seeds"]]
        rows = [r for key in arms for r in by_arm[key]]
        winners = []
        joint = []
        strict = []
        counts = []
        for key in arms:
            s = summary["arms"][key]
            passed = _results(by_arm[key], s["passed"])
            if passed is None:
                continue
            winners.extend(passed)
            counts.append(len(passed))
            joint.extend(_results(by_arm[key], s["all_checks"]))
            # Secondary diagnostic only. Never feeds into selection, budget, or history.
            ids = [cid for cid in s["passed"] if all(
                checks[str(b)][cid]["stress"]["status"] == "keep" for b in VALIDATION)]
            strict.extend(_results(by_arm[key], ids))
        tested = not settings["development_only"]
        blocks = [x for t in rows for x in t["rejected"] if x["match"] != "within_arm_rank_duplicate"]
        results[version] = dict(slots=len(rows), counts=counts if tested else None,
            frozen=sum(len(summary["arms"][arm]["selected"]) for arm in arms),
            mechanisms=sorted(set(winners)) if tested else None,
            joint=sorted(set(joint)) if tested else None,
            pressure=sorted(set(strict)) if tested else None,
            memory_blocks=len(blocks), distinct_blocked=len({x["identity"] for x in blocks}),
            block_types=dict(Counter(x["match"] for x in blocks)), routes=route_metrics(rows))
    return dict(versions=results, seeds=settings["seeds"],
                comparisons=[_paired(settings, summary, by_arm, a, b) for a, b in contrasts])
