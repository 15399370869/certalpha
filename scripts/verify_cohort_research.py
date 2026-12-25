"""Reprice immutable V2.19–2.23 journals against the registered local inputs.

This is a read-only audit, not a search. It never imports or executes code from a
run directory. Supply the studies used for memory before their dependent study.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path

from cohort_inputs import ROOT, read_sample, sha
from run_cohort_research import binding
from certalpha.research_cohorts import DEVELOPMENT, VALIDATION, SEARCH, LATER
from certalpha.research_cohorts.engine import check_markets, verify, save
from certalpha.research_cohorts.hypotheses import Idea
from certalpha.research_cohorts.trial import Development, Market, validate_one
from certalpha.search_evidence_journal import digest


def require_equal(got, expected, label):
    if digest(got) != digest(expected):
        raise ValueError(f"replay mismatch at {label}")


def check_snapshot(path, registered):
    for name, expected in {**registered["scorer"], **registered["reporting"]}.items():
        if sha(path / "snapshot" / (name + ".txt")) != expected:
            raise ValueError("source snapshot mismatch for " + name)


def coverage(path):
    with path.open(encoding="utf8") as journal:
        for line in journal:
            record = json.loads(line)
            if record["kind"] == "COVERAGE":
                yield record["payload"]


def reprice_development(markets, families, by_arm, fingerprint):
    rejects = 0
    trials = 0
    for arm, entries in by_arm.items():
        dev = Development(markets, families)
        for trial in entries:
            cid = trial["candidate_id"]
            for blocked in trial["rejected"]:
                if blocked["rank_hash"] is not None:
                    actual = fingerprint(Idea(**blocked["spec"]))
                    require_equal(actual, blocked["rank_hash"], cid + " excluded ranks")
                    rejects += 1
            idea = Idea(**trial["idea"]["spec"])
            require_equal(fingerprint(idea), trial["rank_hash"], cid + " ranks")
            outcome = dev.evaluate(cid, idea)
            require_equal(outcome, {k: trial[k] for k in ("consensus", "rows")}, cid)
            trials += 1
        print(f"{arm} verified {len(entries)} complete proposals", flush=True)
    return dict(proposals=trials, development_rows=trials * len(markets),
                rejected_ranks=rejects)


def reprice_checks(directory, families, by_arm, checks):
    if not checks:
        return {}
    formulas = {t["candidate_id"]: Idea(**t["idea"]["spec"])
                for trials in by_arm.values() for t in trials}
    panels = iter(coverage(directory / "validation.jsonl"))
    counts = {}
    for bucket, dates in [*((b, SEARCH) for b in VALIDATION), (1, LATER)]:
        market = Market(read_sample(bucket, dates))
        check_markets([market], [bucket], dates)
        label = "later" if dates == LATER else str(bucket)
        require_equal(next(panels), dict(label=label, panel=market.sample.coverage()),
                      "validation panel " + label)
        for cid, expected in checks[label].items():
            require_equal(validate_one(market, formulas[cid], families), expected, label + " " + cid)
        counts[label] = len(checks[label])
        print(f"check {label} verified {counts[label]} frozen candidates", flush=True)
    return counts


def audit(directories):
    registered = binding()
    studies = []
    memories = {}
    markets = None
    fingerprint = None
    for directory in directories:
        protocol, by_arm, summary, checks = verify(directory)
        require_equal(registered, protocol["binding"], "source and input files")
        check_snapshot(directory, registered)
        for archive in protocol["history"]:
            require_equal(memories.get(archive["source"]), archive, "prior development evidence")
        if markets is None:
            markets = [Market(read_sample(b, SEARCH)) for b in DEVELOPMENT]
            check_markets(markets, DEVELOPMENT, SEARCH)
            fingerprint = lru_cache(None)(Development(markets, ()).fingerprint)
        observed = next(coverage(directory / "development.jsonl"))
        require_equal(dict(panels=[m.sample.coverage() for m in markets],
                           mix=[m.analyst.mix for m in markets]), observed, "development panels")
        families = protocol["settings"]["families"]
        counts = reprice_development(markets, families, by_arm, fingerprint)
        require_equal(counts["proposals"], summary["slots"], "budget")
        counts["checks"] = reprice_checks(directory, families, by_arm, checks)
        memory = json.loads((directory / "memory.json").read_bytes())
        memories[memory["source"]] = memory
        paths = ["development.jsonl", "freeze.json", "memory.json", "summary.json"]
        if checks:
            paths.extend(["validation_open.json", "validation.jsonl"])
        studies.append(dict(run=directory.name, **counts,
                            sha256={name: sha(directory / name) for name in paths}))
    require_equal(registered, binding(), "inputs after replay")
    for run, directory in zip(studies, directories):
        require_equal(run["sha256"], {k: sha(directory / k) for k in run["sha256"]}, "journal stability")
    return dict(schema="certalpha.cohort-repricing/1", verified=True,
                binding=digest(registered), verifier=sha(Path(__file__).resolve()),
                input_files=len(registered["inputs"]["files"]),
                scored_files=len(registered["scorer"]), runs=studies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, help="optional new audit receipt file")
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        raise FileExistsError(args.out)
    result = audit(args.studies)
    if args.out:
        save(args.out, dict(data=result, digest=digest(result)))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
