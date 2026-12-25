"""Reprice an already frozen V2.18 queue on the three historical development samples."""
import argparse
import json
from pathlib import Path

from cohort_inputs import ROOT, bind_inputs, read_sample, sha
from certalpha.factor_repair import restore_formula
from certalpha.research_cohorts import DEVELOPMENT, POLICY
from certalpha.research_cohorts.diagnosis import Analyst,diagnose
from certalpha.research_v215 import _score
from certalpha.search_evidence_journal import digest


def rerun(source):
    # Only the existing frozen development formulas are inputs. No prior validation returns.
    frozen=json.loads((source/"freeze.json").read_bytes())
    plan=json.loads((source/"plan.json").read_bytes())
    if plan["version"]!="v2.18" or frozen["plan_sha"]!=sha(source/"plan.json"):
        raise ValueError("wrong legacy experiment")
    binding=bind_inputs()
    old={**frozen["binding"][0]["files"],**frozen["sources"]}
    if any(binding["files"].get(k)!=v for k,v in old.items()):
        raise ValueError("legacy data mismatch")
    analysts=[Analyst(read_sample(b)) for b in DEVELOPMENT]
    results={}
    for key,row in frozen["queue"].items():
        f=restore_formula(row["spec"])
        if f.identity!=key or f.code()!=row["code"]:
            raise ValueError("legacy formula changed")
        proof=[]
        for a in analysts:
            evidence,child,_=a.evaluate(f.family,_score(a.z,f))
            proof.append(evidence)
        diagnoses=diagnose(proof)
        for d in proof:
            d.pop("within")
            d.pop("mix")
        results[key]=dict(spec=row["spec"],observations=proof,diagnoses=diagnoses)
        print(f.family,key[:10],[(o["gate"]["reason"],d["flags"]) for o,d in zip(proof,diagnoses)],flush=True)
    if binding!=bind_inputs():
        raise ValueError("data changed during diagnosis")
    return dict(schema="certalpha.v219.repricing/v1",queue=digest(frozen),source=binding,
                code={p.relative_to(ROOT).as_posix():sha(p) for p in
                      [Path(__file__).resolve(),ROOT/"scripts/cohort_inputs.py",
                       *(ROOT/"certalpha/research_cohorts"/f for f in ("__init__.py","events.py","diagnosis.py"))]},
                policy=POLICY,coverage=[a.sample.coverage() for a in analysts],
                mixes=[a.mix for a in analysts],results=results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"certalpha_runs/v218_sources_20261212")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=rerun(args.source)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(dict(data=result,digest=digest(result)),f,ensure_ascii=False,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
