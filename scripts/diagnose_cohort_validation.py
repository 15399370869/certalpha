"""Explain a closed study's held-stock outcomes without changing selection or memory.

One record per frozen formula and stock partition. Group 1 is the fixed descriptive
reference for composition, including when that particular group did not pass.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from cohort_inputs import read_sample, sha
from run_cohort_research import binding
from certalpha.research_cohorts import SEARCH, VALIDATION
from certalpha.research_cohorts.diagnosis import diagnose, stress_path
from certalpha.research_cohorts.engine import verify, check_markets, save
from certalpha.research_cohorts.hypotheses import Idea, REASONS
from certalpha.research_cohorts.trial import Market, validate_one
from certalpha.search_evidence_journal import digest


def source_trials(by_arm, summary):
    if not summary["opened"] or summary["settings"]["development_only"]:
        raise ValueError("no registered validation, refusing to open held stocks")
    unique = {}
    for key, trials in by_arm.items():
        for t in trials:
            if t["candidate_id"] not in summary["arms"][key]["selected"]:
                continue
            h = t["idea"]["identity"]
            entry = unique.setdefault(h, dict(idea=t["idea"], instances=[], reference=t["rows"][0]))
            if t["idea"]["code"] != entry["idea"]["code"]:
                raise ValueError("same normalized code has different representations")
            entry["instances"].append(t["candidate_id"])
    return unique


def locking(exposures, reference):
    if exposures is None or reference is None:
        return None
    return [dict(entry=k[0], extra_bp=k[1], root=reference[k]["locked"], candidate=v["locked"])
            for k,v in exposures.items()]


def replay(directory):
    protocol, by_arm, summary, checks = verify(directory)
    entries = source_trials(by_arm, summary)
    registered = protocol["binding"]
    if registered != binding():
        raise ValueError("current source or data changed")
    families = protocol["settings"]["families"]
    anchor = Market(read_sample(1, SEARCH))
    check_markets([anchor], [1], SEARCH)
    records = []
    for group in VALIDATION:
        target = Market(read_sample(group, SEARCH))
        check_markets([target], [group], SEARCH)
        for identity, entry in entries.items():
            idea = Idea(**entry["idea"]["spec"])
            origin = anchor.evaluate(idea).evidence
            baseline = {k:v for k,v in origin.items() if k not in ("mix","within")}
            if digest(baseline) != digest({k: entry["reference"][k] for k in baseline}):
                raise ValueError("developer reference changed")
            tested = target.evaluate(idea)
            check = validate_one(target, idea, families)
            if any(digest(checks[str(group)][cid]) != digest(check) for cid in entry["instances"]):
                raise ValueError("independent result changed")
            diagnostic = diagnose([origin, tested.evidence])[1]
            _, root, _ = target.analyst.root(idea.family)
            positions = locking(stress_path(target.analyst.tape, tested.blend), root)
            for counts, case in zip(positions or (), check["stress"]["scenarios"]):
                if counts["root"] + counts["candidate"] != case["locked"]:
                    raise ValueError("unresolved holding count mismatch")
            records.append(dict(identity=identity, candidates=entry["instances"], name=entry["idea"]["name"],
                mechanism=idea.mechanism, window=idea.window, group=group, decision=check["decision"],
                flags=diagnostic["flags"], structure=diagnostic["structure"], costs=check["costs"],
                style=check["style"], gate=check["gate"], root_stress=check["stress"], locks=positions))
        print(f"verified {len(entries)} distinct formulas for group {group}", flush=True)
    if registered != binding() or digest(verify(directory)[3]) != digest(checks):
        raise ValueError("inputs changed before completion")
    metrics = {}
    for group in VALIDATION:
        pool = [r for r in records if r["group"] == group]
        losers = [r for r in pool if r["decision"]["status"] != "keep"]
        metrics[str(group)] = dict(n=len(pool), passed=len(pool)-len(losers),
            reasons=dict(Counter(r["decision"]["reason"] for r in losers)),
            flags=dict(Counter(f for r in losers for f in r["flags"])),
            pressure=dict(Counter(r["root_stress"]["status"] for r in pool)))
    return dict(schema="certalpha.held-diagnostics/1", source=directory.name, code_sha=sha(Path(__file__)),
        scope=digest(registered), validation_sha=sha(directory/"validation.jsonl"),
        reference=1, dates=list(SEARCH), post_freeze_only=True, distinct=len(entries),
        groups=metrics, records=records)


def plain(item):
    status = item["decision"]
    result = dict(name=item["name"], window=item["window"], group=item["group"], status=status["status"],
                  reason=status["reason"], hints="、".join(REASONS[key] for key in item["flags"]),
                  cases=" ".join(item["candidates"]), formula=item["identity"])
    result.update({k:item["costs"].get(k) for k in ("pairs","gross_bp","extra_fees_bp","net_bp","lower_bp","upper_bp")})
    result.update(residual_ic=item["style"].get("mean"), style_r2=item["style"].get("r2"),
                  pressure=item["root_stress"]["status"])
    for x in item["locks"] or ():
        key = f"entry{x['entry']}_extra{x['extra_bp']}"
        result["locked_root_"+key] = x["root"]
        result["locked_candidate_"+key] = x["candidate"]
    for key, evidence in item["structure"].items():
        for col in ("tv","gap","within_gap","common","signal"):
            result[key+"_"+col] = evidence.get(col)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new .json diagnostic file, also writes a .csv")
    args = parser.parse_args()
    other = args.out.with_suffix(".csv")
    if args.out.suffix != ".json" or args.out.exists() or other.exists():
        raise FileExistsError("use an unused .json and .csv destination")
    result = replay(args.study)
    rows = [plain(item) for item in result["records"]]
    save(args.out, dict(data=result,digest=digest(result)))
    with other.open("x", encoding="utf-8-sig", newline="") as f:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result["groups"]))


if __name__ == "__main__":
    main()
