"""Paired local stress test in a separate historical cohort. No model API or live state."""
from dataclasses import asdict
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from certalpha.autonomous_research import judge, evidence
from certalpha.autoresearch_benchmark import verify
from certalpha.autoresearch_review import reconcile
from certalpha.factor_repair import Formula
from certalpha.research_contract import GATE
from certalpha.research_reserve import reserve
from certalpha.search_evidence_journal import SearchEvidenceJournal, digest, inspect_journal
from run_autoresearch_v2 import period, inputs, sha


def mask(source):
    verified = verify(source)
    s=json.loads((source/"summary.json").read_bytes())
    p=s["protocol"]
    if p["contract_version"]!="v2.8" or p["generator"]!="model":
        raise ValueError("requires a completed paired model study")
    reconcile(source,s)
    # Only carry forward availability and a content fingerprint, never model edits or returns.
    failed={}
    with (source/"events.jsonl").open("rb") as stream:
        for line in stream:
            e=json.loads(line)
            if e["kind"]=="RESULT":
                row=e["payload"]
                task,n=row["candidate_id"].split("/")
                if task[-1] in "CDEF" and n!="0":
                    failed[row["candidate_id"]]=row.get("phase")=="proposal"
    return failed, verified["tail"]


def decide(task, dev, failed, rescue, log):
    label = ("reserve/" if rescue else "drop/")+task
    root=parent=Formula(task.split("-")[0])
    seen={root}
    baseline=incumbent=dev.evaluate(root)
    parent_id=label+"/0"
    log("PROPOSAL",dict(candidate_id=parent_id,parent_candidates=[],formula=asdict(root)))
    log("RESULT",dict(candidate_id=parent_id,status="EVALUATED",ast_hash=root.identity,**evidence(baseline)))
    prior={}
    evaluated=[]
    for n in range(1,6):
        cid=f"{label}/{n}"
        alt=reserve(task,n,parent,seen,dict(incumbent["diagnostics"],last_test=prior),dev.neutral)
        unavailable=failed[f"{task}/{n}"]
        skip=unavailable and not rescue
        prop=dict(candidate_id=cid,parent_candidates=[parent_id],lost_slot=unavailable,
                  generator="skipped" if skip else "local_reserve" if unavailable else "local_control")
        if skip or alt is None:
            log("PROPOSAL",prop)
            log("RESULT",dict(candidate_id=cid,status="SKIPPED",reason="unavailable" if skip else "empty"))
            prior={}
            continue
        key,child,lead=alt
        log("PROPOSAL",dict(**prop,edit=key,formula=asdict(child),lead=lead))
        seen.add(child)
        result=dev.evaluate(child)
        prior=judge(baseline,incumbent,result)
        log("RESULT",dict(candidate_id=cid,status="EVALUATED",ast_hash=child.identity,
                          decision=prior,**evidence(result)))
        evaluated.append(child.identity)
        if prior["status"]=="keep":
            parent,parent_id,incumbent=child,cid,result
    row=dict(task=task,candidate=parent_id,formula=asdict(parent),evaluated=evaluated)
    log("SELECTION",row)
    return row


def run(source,out):
    failed,tail=mask(source)
    tasks=sorted({cid.split("/")[0] for cid in failed})
    if len(failed)!=5*len(tasks):
        raise ValueError("incomplete mask")
    files=[Path(__file__),ROOT/"scripts/run_autoresearch_v2.py",ROOT/"scripts/run_branch_ablation.py"]
    files.extend(ROOT/"certalpha"/(f+".py") for f in ("research_reserve","research_contract","research_v28",
        "autonomous_research","factor_repair","factor_diagnostics","bounded_factor_research","orchestrator"))
    spec=dict(schema="local_reserve_stress_v1",source_tail=tail,missing=failed,files=inputs(),
              code={p.relative_to(ROOT).as_posix():sha(p) for p in files},model_requests=0,
              universe="daily CSMAR members modulo 17 equals two",gate=asdict(GATE),
              search=["2019-01-01","2020-12-31"],audit=["2022-01-01","2023-08-07"],
              interpretation="Local rule against same rule under service and proposal losses. No model effect.")
    out.mkdir(parents=True,exist_ok=False)
    journal=SearchEvidenceJournal(out/"events.jsonl",binding=spec)
    try:
        dev=period(spec["search"],2)
        frozen={mode:[decide(task,dev,failed,mode=="reserve",journal.append) for task in tasks]
                for mode in ("drop","reserve")}
        journal.append("FREEZE",dict(selected=digest(frozen)))
        audit=period(spec["audit"],2)
        stats={}
        for mode,rows in frozen.items():
            passed=set()
            for x in rows:
                f=Formula(**x["formula"])
                root=Formula(f.family)
                base=audit.evaluate(root)
                decision=judge(base,base,audit.evaluate(f))
                if f==root and decision["status"]!="insufficient":
                    decision.update(status="unchanged",reason="no_child_retained")
                if decision["status"]=="keep":
                    passed.add(f.identity)
                x["audit"]=decision
                journal.append("AUDIT",dict(candidate=x["candidate"],decision=decision))
            stats[mode]=dict(valid=sum(len(x["evaluated"]) for x in rows),
                distinct=len({h for x in rows for h in x["evaluated"]}),
                retained=sum(not x["candidate"].endswith("/0") for x in rows),
                passes=sum(x["audit"]["status"]=="keep" for x in rows),unique_passes=len(passed))
        data=dict(spec=spec,rows=frozen,stats=stats)
        journal.append("END",dict(summary_digest=digest(data)))
    finally:
        journal.close()
    proof=inspect_journal(out/"events.jsonl")
    if proof["pending_count"] or proof["tail_sha256"]!=journal.previous:
        raise ValueError("incomplete reserve test")
    data["tail"]=journal.previous
    (out/"summary.json").write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),"utf8")
    print(stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.source,args.out)
