"""Frozen multi-cohort experiment. The validation loader is first called after durable freeze."""
from functools import lru_cache
import re
from pathlib import Path
from time import process_time
import json
import os

from ..search_evidence_journal import SearchEvidenceJournal,digest
from . import DEVELOPMENT,VALIDATION,SEARCH,LATER,VERSIONS,POLICY,FAMILIES
from .hypotheses import Idea,supported
from .memory import FailureMemory,export
from .policy import Planner,shortlist
from .trial import Development,Market,rollup,verdict,validate_one


def save(path,data):
    with Path(path).open("x",encoding="utf8") as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.flush()
        os.fsync(f.fileno())


def scope_for(binding):
    return digest(dict(policy=POLICY,inputs=binding["inputs"],scorer=binding["scorer"]))


def config(versions,seeds,budget,families=FAMILIES,*,development_only=False):
    versions,seeds,families=list(versions),list(seeds),list(families)
    if (not versions or len(set(versions))!=len(versions) or not set(versions)<=set(VERSIONS)
        or not seeds or len(set(seeds))!=len(seeds) or any(type(n) is not int or n<1 for n in seeds)
        or not families or len(set(families))!=len(families) or not set(families)<=set(FAMILIES)
        or type(budget) is not int or not 1<=budget<=30 or budget*len(families)*len(seeds)>160
        or type(development_only) is not bool):
        raise ValueError("invalid cohort research contract")
    return dict(versions=versions,seeds=seeds,budget=budget,families=families,
                development_only=development_only)


def arms(settings):
    for version in settings["versions"]:
        for seed in settings["seeds"]:
            yield version,seed


def arm_name(version,seed):
    return f"{version}-{seed}"


def screened(trial):
    # A specific refutation must have its own direct outcome in the implicated group.
    trigger=trial.get("trigger")
    if not trigger:
        return None
    target=next(r for r in trial["rows"] if r["bucket"]==trigger["stock_group"])
    return dict(source=trigger["source"],bucket=target["bucket"],
                recovered=target["decision"]["status"]=="keep",
                still_present=trigger["cause"] in target["diagnosis"]["flags"],
                status=target["decision"]["status"],reason=target["decision"]["reason"])


def freeze_state(protocol,by_arm,tail):
    selected={k:shortlist(t) for k,t in by_arm.items()}
    return dict(protocol_sha=digest(protocol),development_tail=tail,selected=selected,
                formulas={t["candidate_id"]:t["idea"] for k,rows in by_arm.items()
                          for t in rows if t["candidate_id"] in selected[k]})


def _finish_dev(protocol,by_arm,tail):
    frozen=freeze_state(protocol,by_arm,tail)
    memory=export(scope_for(protocol["binding"]),tail,[r for rows in by_arm.values() for r in rows])
    frozen["memory_sha"]=digest(memory)
    return frozen,memory


def _system(protocol):
    data=protocol["binding"]
    settings=protocol["settings"]
    if (settings!=config(**settings) or protocol["policy"]!=POLICY
            or protocol["generator"]!="rules" or protocol.get("model_requests")!=0):
        raise ValueError("unsupported study")
    memory=FailureMemory(scope_for(data),protocol["history"])
    if protocol["memory"]!=memory.binding():
        raise ValueError("failed mechanism memory changed")
    return memory


def check_markets(markets,expected,dates):
    if tuple(m.bucket for m in markets)!=tuple(expected):
        raise ValueError("wrong stock partition")
    seen=set()
    for m in markets:
        z=m.sample.period
        names=set(z.base.columns)
        if (not names or seen&names or any(int(k)%17!=m.bucket for k in names)
                or (str(z.start.date()),str(z.end.date()))!=tuple(dates)):
            raise ValueError("cohort identity or time partition mismatch")
        seen.update(names)


def _open(directory):
    if (directory/"cancel.request").exists():
        raise InterruptedError("study cancelled")


def run(directory,settings,binding,load_sample,*,history=(),check_inputs=None,prior_validation=False):
    """Multiple arms share immutable computed data, never allocation or outcomes from a peer."""
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=False)
    memory=FailureMemory(scope_for(binding),history)
    protocol=dict(settings=settings,binding=binding,policy=POLICY,history=list(history),
                  memory=memory.binding(),generator="rules",model_requests=0)
    _system(protocol)
    journal=SearchEvidenceJournal(directory/"development.jsonl",binding=protocol)
    validation=None
    try:
        _open(directory)
        markets=[Market(load_sample(b,SEARCH)) for b in DEVELOPMENT]
        check_markets(markets,DEVELOPMENT,SEARCH)
        journal.append("COVERAGE",dict(panels=[m.sample.coverage() for m in markets],
                                      mix=[m.analyst.mix for m in markets]))
        by_arm={}
        fingerprint=lru_cache(None)(Development(markets,settings["families"]).fingerprint)
        for version,seed in arms(settings):
            key=arm_name(version,seed)
            state=Planner(version,seed,settings["families"],memory)
            dev=Development(markets,settings["families"])
            trials=by_arm[key]=[]
            for _ in range(settings["budget"]*len(settings["families"])):
                _open(directory)
                before=process_time()
                proposal=state.next(fingerprint)
                journal.append("PROPOSAL",proposal)
                idea=Idea(**proposal["idea"]["spec"])
                cid=proposal["candidate_id"]
                counts=sum(m.computed for m in markets)
                try:
                    outcome=dev.evaluate(cid,idea)
                except Exception as exc:
                    journal.append("FAILURE",dict(candidate_id=cid,error=type(exc).__name__))
                    raise
                row=dict(proposal,**outcome)
                state.observe(row)
                trials.append(row)
                journal.append("RESULT",dict(candidate_id=cid,**outcome),
                     dict(cpu_seconds=process_time()-before,computed=sum(m.computed for m in markets)-counts))
            journal.append("SELECTION",dict(arm=key,selected=shortlist(trials),ledger=state.ledger()))
        _open(directory)
        if check_inputs:
            check_inputs()
        frozen,learned=_finish_dev(protocol,by_arm,journal.previous)
        journal.append("FREEZE",frozen)
        journal.close()
        save(directory/"freeze.json",frozen)
        save(directory/"memory.json",learned)
        # Verify allocation and memory without opening any validation partition.
        verify_development(directory)
        _open(directory)
        results={}
        if not settings["development_only"] and frozen["formulas"]:
            opening=dict(freeze=digest(frozen),prior_use=bool(prior_validation),
                         stocks=list(VALIDATION),later=list(LATER))
            save(directory/"validation_open.json",opening)
            validation=SearchEvidenceJournal(directory/"validation.jsonl",binding=opening)
            for bucket,dates in [*((b,SEARCH) for b in VALIDATION),(1,LATER)]:
                _open(directory)
                market=Market(load_sample(bucket,dates))
                check_markets([market],[bucket],dates)
                label="later" if dates==LATER else str(bucket)
                validation.append("COVERAGE",dict(label=label,panel=market.sample.coverage()))
                rows=results[label]={}
                for cid,desc in frozen["formulas"].items():
                    _open(directory)
                    idea=Idea(**desc["spec"])
                    rows[cid]=validate_one(market,idea,settings["families"])
                    validation.append("CHECK",dict(candidate_id=cid,label=label,evidence=rows[cid]))
            if check_inputs:
                check_inputs()
            validation.append("END",dict(results=digest(results)))
            validation.close()
        from .report import summarize,write
        summary=summarize(protocol,by_arm,frozen,results)
        save(directory/"summary.json",dict(data=summary,digest=digest(summary),
                 freeze_sha=digest(frozen),tail=validation.previous if validation else None))
        verify(directory)
        write(directory,summary,by_arm,results)
        return summary
    except BaseException as exc:
        save(directory/"interrupted.json",dict(error=type(exc).__name__))
        raise
    finally:
        journal.close()
        if validation:
            validation.close()


def _read(path):
    return json.loads(path.read_bytes())


def _events(path):
    prev="0"*64
    rows=[]
    with path.open(encoding="utf8") as f:
        for i,line in enumerate(f):
            row=json.loads(line)
            sha=row.pop("sha256")
            if row["sequence"]!=i or row["previous"]!=prev or digest(row)!=sha:
                raise ValueError("broken cohort journal")
            prev=sha
            rows.append((row["kind"],row["payload"],sha))
    return iter(rows)


def _take(stream,kind):
    event=next(stream,None)
    if event is None or event[0]!=kind:
        raise ValueError("missing or out-of-order event "+kind)
    return event[1:]


def _row(row,bucket):
    if row["bucket"]!=bucket or row["decision"]!=verdict(row,row["peers"]):
        raise ValueError("stock verdict changed")
    cost=row["costs"]
    if "net_bp" in cost and abs(cost["net_bp"]-cost["gross_bp"]+cost["extra_fees_bp"])>1e-8:
        raise ValueError("gross and net reconciliation changed")
    if cost["pairs"]>row["scheduled"] or row["gate"]["status"] not in ("keep","discard","insufficient"):
        raise ValueError("unsupported stock evidence")
    if "diagnosis" in row and row["diagnosis"]["bucket"]!=bucket:
        raise ValueError("mismatched cause")


def _check_idea(row,idea):
    channel=idea["spec"]["channel"]
    is_event=channel in ("guidance","revision","filing")
    if is_event!=(row["event_support"] is not None):
        raise ValueError("wrong event coverage")
    expected=set()
    if row["gate"]["status"]=="keep" and supported(row["event_support"]) and channel!="plain":
        expected={"driver"} if channel in ("peer","independent") else {"driver","channel","additive"}
    if set(row["controls"])!=expected:
        raise ValueError("incomplete rival tests")


def verify_development(directory):
    """Replay decisions using development.jsonl alone. Never read historical audits here."""
    directory=Path(directory)
    stream=_events(directory/"development.jsonl")
    protocol,_=_take(stream,"RUN")
    memory=_system(protocol)
    coverage,_=_take(stream,"COVERAGE")
    if ([x["bucket"] for x in coverage["panels"]]!=list(DEVELOPMENT)
            or any((x["start"],x["end"])!=SEARCH for x in coverage["panels"])):
        raise ValueError("wrong reward cohort")
    settings=protocol["settings"]
    by_arm={}
    for version,seed in arms(settings):
        state=Planner(version,seed,settings["families"],memory)
        name=arm_name(version,seed)
        trials=by_arm[name]=[]
        for _ in range(settings["budget"]*len(settings["families"])):
            prop,_=_take(stream,"PROPOSAL")
            ranks={r["identity"]:r["rank_hash"] for r in prop["rejected"]}
            ranks[prop["idea"]["identity"]]=prop["rank_hash"]
            if not re.fullmatch("[0-9a-f]{64}",prop["rank_hash"]):
                raise ValueError("invalid rank fingerprint")
            expected=state.next(lambda f:ranks.get(f.describe()["identity"]))
            if digest(expected)!=digest(prop):
                raise ValueError("candidate or routing changed")
            outcome,_=_take(stream,"RESULT")
            if (outcome["candidate_id"]!=prop["candidate_id"] or len(outcome["rows"])!=len(DEVELOPMENT)
                    or outcome["consensus"]!=rollup(outcome["rows"])):
                raise ValueError("development selection changed")
            for row,bucket in zip(outcome["rows"],DEVELOPMENT):
                _row(row,bucket)
                _check_idea(row,prop["idea"])
            trial={**prop,**outcome}
            state.observe(trial)
            trials.append(trial)
        selection,tail=_take(stream,"SELECTION")
        if selection!=dict(arm=name,selected=shortlist(trials),ledger=state.ledger()):
            raise ValueError("selection or budget changed")
    expected,learned=_finish_dev(protocol,by_arm,tail)
    frozen,_=_take(stream,"FREEZE")
    if (next(stream,None) or frozen!=expected or _read(directory/"freeze.json")!=frozen or
            _read(directory/"memory.json")!=learned):
        raise ValueError("frozen cohort evidence changed")
    return protocol,by_arm,frozen,learned


def verify(directory):
    directory=Path(directory)
    protocol,by_arm,frozen,_=verify_development(directory)
    results={}
    tail=None
    if not protocol["settings"]["development_only"] and frozen["formulas"]:
        opening=_read(directory/"validation_open.json")
        stream=_events(directory/"validation.jsonl")
        if (opening!=dict(freeze=digest(frozen),prior_use=opening.get("prior_use"),stocks=list(VALIDATION),
                          later=list(LATER)) or type(opening["prior_use"]) is not bool
                or _take(stream,"RUN")[0]!=opening):
            raise ValueError("validation run not bound to freeze")
        for label in [*map(str,VALIDATION),"later"]:
            coverage,_=_take(stream,"COVERAGE")
            bucket=1 if label=="later" else int(label)
            dates=LATER if label=="later" else SEARCH
            panel=coverage["panel"]
            if (coverage["label"]!=label or panel["bucket"]!=bucket or
                    (panel["start"],panel["end"])!=dates):
                raise ValueError("validation order or cohort changed")
            current=results[label]={}
            for cid in frozen["formulas"]:
                rec,_=_take(stream,"CHECK")
                if rec["candidate_id"]!=cid or rec["label"]!=label:
                    raise ValueError("wrong validation candidate")
                current[cid]=rec["evidence"]
                _row(current[cid],bucket)
                _check_idea(current[cid],frozen["formulas"][cid])
        end,tail=_take(stream,"END")
        if end["results"]!=digest(results) or next(stream,None):
            raise ValueError("incomplete validation")
    elif any((directory/name).exists() for name in ("validation.jsonl","validation_open.json")):
        raise ValueError("unregistered validation")
    from .report import summarize
    summary=summarize(protocol,by_arm,frozen,results)
    if _read(directory/"summary.json")!=dict(data=summary,digest=digest(summary),
                                             freeze_sha=digest(frozen),tail=tail):
        raise ValueError("cohort summary changed")
    return protocol,by_arm,summary,results
