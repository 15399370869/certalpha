"""Separate research parents from distinct discoveries in completed V2.15 runs."""
from pathlib import Path
from time import process_time
import hashlib
import json

from .factor_repair import restore_formula
from .research_v215 import _score, single_targets
from .research_v216 import profile, summarize, POLICY
from .search_evidence_journal import digest

SCHEMA="certalpha.exposure-review/v1"


def path_for(directory):
    return directory.parent/"autoresearch_exposures"/(directory.name+".json")


def eligible(summary):
    p=summary["protocol"]
    return p.get("contract_version") in ("v2.15","v2.17","v2.18") and "certalpha/research_v216.py" in p["source"].get("code",{})


def build(directory,summary,proof,dev):
    if (not eligible(summary) or proof["tail"]!=summary["tail"] or not proof["verified"]
            or [str(dev.start.date()),str(dev.end.date())]!=summary["protocol"]["search"]):
        raise ValueError("wrong screening study or period")
    start=process_time()
    ids=proof["productivity"]["diversity"]["mechanism_candidates"]
    formulas={}
    results={}
    for raw in (directory/"events.jsonl").read_bytes().splitlines():
        event=json.loads(raw)
        if event["kind"]=="FREEZE":
            break
        row=event["payload"]
        cid=row.get("candidate_id")
        if cid not in ids:
            continue
        if event["kind"]=="PROPOSAL":
            formulas[cid]=restore_formula(row["formula"])
        elif event["kind"]=="RESULT":
            f=formulas[cid]
            signal=_score(dev,f)
            if (row["decision"]["status"]!="keep" or f.identity!=row["ast_hash"]
                    or single_targets(signal)!=row["novelty_evidence"]["single"]):
                raise ValueError("changed screening candidate")
            results[cid]=dict(mechanism=ids[cid],ast=f.identity,**summarize(dev.schedule,profile(dev,signal)))
    if set(results)!=set(ids):
        raise ValueError("incomplete screening candidates")
    return dict(schema=SCHEMA,id=directory.name,tail=summary["tail"],rows=results,
                policy=digest(POLICY),scorer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                cpu_seconds=process_time()-start)


def read(directory,tail,ids):
    path=path_for(directory)
    if not path.exists():
        return None
    try:
        wrapper=json.loads(path.read_bytes())
        data=wrapper["data"]
        if (data["id"]==directory.name and data["tail"]==tail and data["schema"]==SCHEMA
                and data["policy"]==digest(POLICY) and digest(data)==wrapper["digest"]
                and {cid:r["mechanism"] for cid,r in data["rows"].items()}==ids):
            return data
    except (ValueError,KeyError,TypeError,OSError,AttributeError):
        pass
    return dict(error="invalid_exposure_review")
