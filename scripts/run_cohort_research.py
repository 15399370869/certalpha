"""CertAlpha V2.19–V2.23. Offline, equal-budget, proposal-first stock cohort studies."""
import argparse
import json
from pathlib import Path
import shutil
import sys

from cohort_inputs import ROOT, read_sample, bind_inputs, sha
from certalpha.research_cohorts import VERSIONS,FAMILIES
from certalpha.research_cohorts.engine import (config,run,scope_for,verify,verify_development)

RUNS=ROOT/"certalpha_runs"


def sources():
    names=("factor_diagnostics","factor_repair","economic_hypotheses","mechanism_stress",
           "research_v210","research_v215","research_v216","prescreen","panel_loader",
           "bounded_factor_research","autonomous_research","research_contract","orchestrator",
           "holdout","forecast_dates","search_evidence_journal","factor_contract")
    files=[ROOT/"certalpha"/(k+".py") for k in names]
    files.extend(ROOT/"certalpha/research_cohorts"/(k+".py") for k in (
        "__init__","diagnosis","events","hypotheses","trial","memory","policy","engine"))
    files.extend(ROOT/"scripts"/(name+".py") for name in (
        "cohort_inputs","run_bounded_factor_research","research_sources","run_branch_ablation"))
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def binding():
    return dict(inputs=bind_inputs(),scorer=sources(),python=sys.version,
                reporting={f:sha(ROOT/f) for f in ("scripts/run_cohort_research.py","certalpha/research_cohorts/report.py")})


def histories(directory,bind,explicit,automatic):
    matches=[]
    if automatic:
        explicit=sorted((d for d in directory.parent.glob("autoresearch_v2_cohort_*")
                         if (d/"memory.json").is_file() and (d/"freeze.json").is_file()),
                        key=lambda d:d.name)
    for old in explicit:
        if old.resolve()==directory.resolve():
            raise ValueError("cannot preload the active study")
        with (old/"memory.json").open(encoding="utf8") as f:
            data=json.load(f)
        if scope_for(bind)!=data["scope"]:
            if automatic:
                continue
            raise ValueError("incompatible memory inputs or policy")
        _,_,_,learned=verify_development(old)
        if learned!=data:
            raise ValueError("failure archive mismatch")
        matches.append(learned)
    return matches


def execute(args):
    if args.action=="verify":
        _,_,summary,_=verify(args.out)
        print(json.dumps(dict(verified=True,slots=summary["slots"],opened=summary["opened"])))
        return
    if args.out.exists():
        raise FileExistsError("new directory required")
    settings=config(args.versions,args.seeds,args.budget,args.families,development_only=args.development_only)
    bind=binding()
    history=histories(args.out,bind,args.memory,args.auto_memory) if any(
        k in args.versions for k in VERSIONS[3:]) else ()
    prior=any(args.out.parent.glob("autoresearch_v2_cohort_*/validation_open.json"))
    def pinned():
        if bind!=binding():
            raise ValueError("research source or input changed during study")
    result=run(args.out,settings,bind,read_sample,history=history,check_inputs=pinned,prior_validation=prior)
    for name,h in {**bind["scorer"],**bind["reporting"]}.items():
        dest=args.out/"snapshot"/(name+".txt")
        dest.parent.mkdir(parents=True,exist_ok=True)
        if sha(ROOT/name)!=h:
            raise ValueError("source changed before snapshot")
        with (ROOT/name).open("rb") as f,dest.open("xb") as out:
            shutil.copyfileobj(f,out)
    print(json.dumps(dict(slots=result["slots"],arms={k:dict(frozen=len(r["selected"]),
          validated=r["passed"],blocked=r["memory_blocks"]) for k,r in result["arms"].items()}),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["study","verify"])
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--versions",nargs="+",choices=VERSIONS,default=["v2.23"])
    parser.add_argument("--seeds",nargs="+",type=int,default=[263,269])
    parser.add_argument("--families",nargs="+",choices=FAMILIES,default=list(FAMILIES))
    parser.add_argument("--budget",type=int,default=20,help="proposal slots per family, seed and arm")
    parser.add_argument("--development-only",action="store_true")
    memory=parser.add_mutually_exclusive_group()
    memory.add_argument("--memory",nargs="+",type=Path,default=[])
    memory.add_argument("--auto-memory",action="store_true")
    execute(parser.parse_args())


if __name__=="__main__":
    main()
