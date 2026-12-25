"""Single-arm budget-aware search. Model selects an ID, local code owns the hypothesis and test."""
from collections import Counter
from dataclasses import asdict
import json
import math
import pandas as pd

from .factor_repair import Formula, restore_formula
from .research_contract import GATE, Rejected, change, verify_contract
from .research_reserve import reserve
from .research_v28 import paired_menu, plans_for
from .search_evidence_journal import digest

VERSION = "v2.9"
ARMS = {"E":"efficient_search"}
POLICY = dict(deduplicate="campaign", local_steps=[2,4], cycle=5, max_requests_per_slot=1,
              budget_unit="assigned_slot", distinct="formula_and_top20_path", model_output="option_id")
REASONS = {"invalid_json","invalid_schema","invalid_option_id","transport_failed"}


def phase(n):
    return (n-1)%5+1


def prepare(task, n, parent, seen, diag, neutral):
    menu = {k:f for k,f in parent.children(neutral) if f not in seen}
    keys = paired_menu(task, n, menu, menu)
    if not keys:
        keys = sorted(menu)
    leads = plans_for("E", diag, parent, menu, keys)
    backup = reserve(task, n, parent, seen, diag, neutral)
    key = backup[0] if backup else next(iter(keys), None)
    for k,lead in leads.items():
        if lead["id"] == "explore":
            diff = change(parent, menu[k], k)
            lead["explanation"] = {
                "window": ("较长记忆可能缓解短期价格噪声" if diff["direction"]=="increase"
                           else "较短记忆可能更快捕捉近期市场变化"),
                "smooth": "检验信号平滑程度对短期噪声的敏感性",
                "condition": "检验市场状态或共同暴露是否改变信号表现",
                "curve": "检验极端排序的强度对组合贡献的影响",
            }[diff["field"]]
    return menu, leads, key


def allocation(task,n,parent,seen,diag,neutral,has_model):
    menu,plans,key = prepare(task,n,parent,seen,diag,neutral)
    call = has_model and phase(n) not in POLICY["local_steps"] and len(plans)>1
    return menu,plans,dict(model_request=call, ordered_edits=list(plans), reserve_edit=key,
                           available=len(plans), plans_digest=digest(plans))


def _strict_object(pairs):
    if len(pairs)!=len(dict(pairs)):
        raise Rejected("invalid_schema")
    return dict(pairs)


def select(model,parent,plans,history):
    from .proposal_review import edit_reviews
    reviews=edit_reviews('E',plans,history)
    choices=[dict(option_id=i, edit=k, review=reviews[k], observation=lead["anomaly"], evidence=lead["evidence"],
                  hypothesis=lead["explanation"]) for i,(k,lead) in enumerate(plans.items(),1)]
    payload=dict(parent=parent.code(), options=choices,
                 history=[{k:v for k,v in row.items() if k in ("edit","status","parent_net_delta")}
                          for row in history[-8:]])
    prompt=("First read each option's review of previous attempts, failure and budget rationale. "
            "The option selects its three answers. Choose one registered hypothesis to improve paired Top20 net vs parent and root. "
            "Equal blend with trend60, next open to fifth close, fees 3/13 bp. "
            'Return only JSON {"option_id":1} with the chosen integer. Do not supply text or code.')
    try:
        raw=model.chat(prompt,json.dumps(payload,ensure_ascii=False,allow_nan=False))
    except (TimeoutError, ConnectionError, RuntimeError):
        raise Rejected("transport_failed") from None
    if not model.model or model.last_model!=model.model:
        raise ValueError("model identity mismatch")
    try:
        reply=json.loads(raw,object_pairs_hook=_strict_object)
    except (json.JSONDecodeError, TypeError):
        raise Rejected("invalid_json") from None
    if type(reply) is not dict or set(reply)!={"option_id"}:
        raise Rejected("invalid_schema")
    i=reply["option_id"]
    if type(i) is not int or not 1<=i<=len(choices):
        raise Rejected("invalid_option_id")
    return list(plans)[i-1]


def choose(parent, plans, allocation, history, model):
    key=allocation["reserve_edit"]
    reason=None
    origin="rule"
    if not plans:
        raise Rejected("no_directed_edit")
    if allocation["model_request"]:
        try:
            key=select(model,parent,plans,history)
            origin="model"
        except Rejected as exc:
            if str(exc) not in REASONS:
                raise
            origin,reason="reserve",str(exc)
    return dict(origin=origin, model_error=reason, option_id=list(plans).index(key)+1,
                edit=key, hypothesis=plans[key]["explanation"])


def extra_evidence(result):
    return dict(schedule=list(result["schedule"]), targets={d:sorted(names) for d,names in result["picks"].items()},
                composite_daily_ic={str(t.date()):float(x) for t,x in result["composite_ic"].items()})


def restore(row,period):
    def series(values):
        if any(type(x) not in (int,float) or not math.isfinite(x) for x in values.values()):
            raise ValueError("invalid recorded values")
        return pd.Series(values,dtype=float)
    dates=row["schedule"]
    targets=row["targets"]
    if (not dates or dates!=sorted(set(dates)) or not set(row["net"])<=targets.keys()<=set(dates)
            or any(len(v)!=20 or sorted(set(v))!=v for v in targets.values())):
        raise ValueError("incomplete portfolio evidence")
    raw={i["date"]:i["value"] for i in row["daily_ic"] if i["fold_id"]=="development"}
    if len(raw)!=len(row["daily_ic"]) or any(not period[0]<=d<=period[1]
            for d in [*dates,*raw,*row["composite_daily_ic"]]):
        raise ValueError("invalid evidence dates")
    return dict(schedule=pd.Index(dates), net=series(row["net"]),ic=series(raw),
                composite_ic=series(row["composite_daily_ic"]))


def metrics(rows, roots):
    """Count exact repeats in either formula or target portfolios only once."""
    ids={r["ast_hash"] for r in roots}
    baskets={digest(r["targets"]) for r in roots}
    ledger=Counter()
    channels={k:Counter() for k in ("model","reserve","rule")}
    for prop,out in rows:
        ledger["assigned"]+=1
        if out["status"]!="EVALUATED":
            ledger["failed"]+=1
            continue
        source=channels[prop["origin"]]
        source["evaluated"]+=1
        ledger["evaluated"]+=1
        decision=out["decision"]["status"]
        if decision=="insufficient":
            ledger["insufficient"]+=1
            continue
        ledger["sufficient"]+=1
        source["sufficient"]+=1
        if decision=="keep":
            ledger["retained"]+=1
            source["retained"]+=1
        key=out["ast_hash"]
        path=digest(out["targets"])
        if key in ids:
            ledger["duplicate_formula"]+=1
        elif path in baskets:
            ledger["duplicate_targets"]+=1
        else:
            ledger["unique"]+=1
            source["unique"]+=1
        ids.add(key)
        baskets.add(path)
    return dict(**{k:ledger[k] for k in ("assigned","evaluated","failed","insufficient","sufficient",
                                         "duplicate_formula","duplicate_targets","unique","retained")},
                per_100=100*ledger["unique"]/ledger["assigned"], sources=channels)


def replay(events, protocol, summary_rows=None, audit_dates=None):
    from .autonomous_research import judge
    from .autoresearch_review import _diagnosis
    from . import research_v210 as diverse
    from . import research_v211 as quality
    from . import research_v212 as mechanisms
    from . import research_v214 as composition
    from . import research_v215 as novelty
    from . import research_v216 as exposure
    from . import research_v218 as expansion
    guarded=(novelty.VERSION,exposure.VERSION,*expansion.VERSIONS)
    design=protocol["design"]
    version=protocol["contract_version"]
    diversity=None
    policy=POLICY
    if version in guarded:
        if protocol["generator"]!="rules":
            raise ValueError("falsification must be offline")
        policy,controller=((exposure.POLICY,exposure.Researcher) if version==exposure.VERSION
                           else (novelty.POLICY,novelty.Falsifier))
        if version in expansion.VERSIONS:
            policy=expansion.DESIGNS[version]
            diversity=expansion.Expander(protocol["tasks"],protocol["budget"],version)
        else:
            diversity=controller(protocol["tasks"],protocol["budget"])
    elif version==composition.VERSION:
        if protocol["generator"]!="rules":
            raise ValueError("composition must be offline")
        policy=composition.POLICY
        diversity=composition.Composer(protocol["tasks"],protocol["budget"])
    elif version==mechanisms.VERSION:
        if protocol["generator"]!="rules":
            raise ValueError("mechanism research must be offline")
        policy=mechanisms.POLICY
        diversity=mechanisms.Mechanisms(protocol["tasks"],protocol["budget"])
    elif version==quality.VERSION:
        policy=quality.POLICY
        diversity=quality.Quality(protocol["tasks"],protocol["budget"])
    elif version==diverse.VERSION:
        policy=diverse.POLICY
        if protocol["generator"]=="rules" and design.get("redistribution") is False:
            policy=dict(policy,redistribution=False)
        diversity=diverse.Diversity(protocol["tasks"],protocol["budget"],policy["redistribution"])
    local_only=design==dict(POLICY,deduplicate="task")
    if ((design!=policy and not (local_only and not diversity)) or protocol["arms"]!=ARMS or protocol["workers"]!=1
            or protocol["generator"] not in ("rules","model") or "stop_policy" in protocol
            or not 1<=protocol["budget"]<=30 or len(protocol["tasks"])*protocol["budget"]>160
            or (local_only and protocol["generator"]!="rules")
            or (protocol["generator"]=="model")!=bool(protocol["model_task"])
            or protocol["gate"]!={k:v for k,v in asdict(GATE).items() if k.startswith(("min_","max_"))}):
        raise ValueError("invalid efficiency policy")
    def by_id(kind):
        return {e["payload"]["candidate_id"]:e["payload"] for e in events if e["kind"]==kind}
    att,props,results=map(by_id,("ATTEMPT","PROPOSAL","RESULT"))
    tasks=protocol["tasks"]
    sequence=[f"{t}/{i}" for i in range(1,protocol["budget"]+1) for t in tasks]
    if diversity:
        if len(att)!=len(sequence):
            raise ValueError("budget mismatch")
        sequence=list(att)
    if list(att)!=sequence or any(not t.endswith("-E") for t in tasks):
        raise ValueError("unexpected research order")
    expected_events=[]
    for t in tasks:
        expected_events.extend([("PROPOSAL",t+"/0"),("RESULT",t+"/0")])
    for cid in sequence:
        expected_events.extend([("ATTEMPT",cid),("PROPOSAL",cid),("RESULT",cid)])
    before_freeze=events[1:1+len(expected_events)]
    if [(e["kind"],e["payload"].get("candidate_id")) for e in before_freeze]!=expected_events:
        raise ValueError("noncausal proposal order")
    incumbents={t:t+"/0" for t in tasks}
    shared=set()
    seen={t:set() if local_only else shared for t in tasks}
    recorded={}
    roots=[]
    for t,k in incumbents.items():
        f=Formula(t.split("-")[0])
        root=results[k]
        if (props[k]["formula"]!=asdict(f) or props[k]["code"]!=f.code() or root["ast_hash"]!=f.identity
                or root["status"]!="EVALUATED" or props[k]["parent_candidates"]):
            raise ValueError("invalid root")
        seen[t].add(f)
        roots.append(root)
        recorded[k]=restore(root,protocol["search"])
        if version in guarded:
            diversity.register(k, root["schedule"], root["single_targets"], root["targets"])
    checked=0
    for cid in sequence:
        allocate=allocation
        if diversity:
            parents={name:restore_formula(props[k]["formula"]) for name,k in incumbents.items()}
            owner=diversity.next_task(parents,shared,protocol["neutral_available"])
            if cid!=f"{owner}/{diversity.spent[owner]+1}":
                raise ValueError("invalid diversity allocation")
            allocate=diversity.allocation
        t,index=cid.split("/")
        parent_id=incumbents[t]
        if version==quality.VERSION:
            parent_id=diversity.anchor(t,int(index),seen[t],protocol["neutral_available"])
        parent=restore_formula(props[parent_id]["formula"])
        a,p,r=att[cid],props[cid],results[cid]
        if a["diagnostic_source"]!=t or p["parent_candidates"]!=[parent_id]:
            raise ValueError("invalid V2.9 parent")
        source,diag=_diagnosis(cid,a,props,results)
        menu,plans,expected=allocate(t,int(index),parent,seen[t],diag,protocol["neutral_available"],
                                       protocol["generator"]=="model")
        if any(a[k]!=v for k,v in expected.items()) or a.get("counterexample")!=expected.get("counterexample"):
            raise ValueError("menu or reserve changed")
        if not plans:
            if (p.get("invalid")!="no_directed_edit" or r.get("phase")!="proposal"
                    or r.get("error")!=p["invalid"] or r["status"]!="FAILED"):
                raise ValueError("invalid exhausted attempt")
            if diversity:
                diversity.observe(t,p,r)
            continue
        origin=p["origin"]
        edit=p["edit"]
        if (origin not in (("model","reserve") if a["model_request"] else ("rule",))
                or (origin!="model" and edit!=a["reserve_edit"])
                or (p["model_error"] not in REASONS if origin=="reserve" else p["model_error"] is not None)
                or edit not in plans or type(p["option_id"]) is not int or p["option_id"]!=list(plans).index(edit)+1
                or p["hypothesis"]!=plans[edit]["explanation"] or p["formula"]!=asdict(menu[edit])):
            raise ValueError("invalid proposal attribution")
        child=menu[edit]
        verify_contract(p,r,parent,child,plans[edit],source,False,version)
        seen[t].add(child)
        checked+=1
        if r["status"]=="EVALUATED":
            recorded[cid]=restore(r,protocol["search"])
            if version==quality.VERSION:
                decision=quality.guarded(judge,recorded[t+"/0"],recorded[parent_id],
                                         recorded[incumbents[t]],recorded[cid])
            else:
                decision=judge(recorded[t+"/0"],recorded[parent_id],recorded[cid])
            if version in guarded:
                decision=diversity.guard(decision,child,r["schedule"],r.get("novelty_evidence"),r["targets"])
            if digest(decision)!=digest(r["decision"]):
                raise ValueError("decision replay mismatch")
            if decision["status"]=="keep":
                incumbents[t]=cid
        elif r["status"]!="FAILED" or r.get("phase")!="evaluation":
            raise ValueError("invalid result")
        if diversity:
            diversity.observe(t,p,r)
    if next(e["payload"]["selected"] for e in events if e["kind"]=="FREEZE")!=incumbents:
        raise ValueError("frozen selection mismatch")
    if summary_rows is not None:
        selections={e["payload"]["task"]:e["payload"] for e in events if e["kind"]=="SELECTION"}
        audit_events=[e["payload"] for e in events if e["kind"]=="AUDIT"]
        audits=[{k:v for k,v in a.items() if k not in ("diagnostics","novelty_audit")} for a in audit_events]
        if audits!=summary_rows or [row["task"] for row in audits]!=tasks:
            raise ValueError("audit rows differ from frozen ledger")
        for row, audit in zip(summary_rows, audit_events):
            t=row["task"]
            sel=selections[t]
            if version in guarded:
                dates=protocol["source"].get("audit",audit_dates or audit["novelty_audit"]["dates"])
                if not dates or (audit_dates and dates!=audit_dates) or dates[0]<=protocol["search"][1]:
                    raise ValueError("invalid historical dates")
                novelty.replay_audit(row,audit["novelty_audit"],restore_formula(row["formula"]),dates,
                                     judge_proof=diversity.decide)
            cids=[k for k in sequence if k.startswith(t+"/")]
            stop="campaign_budget_exhausted" if diversity else "budget_exhausted"
            if (sel["candidate_id"]!=incumbents[t] or sel["stop"]!=stop
                    or sel["formula"]!=props[incumbents[t]]["formula"] or row["formula"]!=sel["formula"]
                    or row["spent"]!=len(cids) or sel["spent"]!=len(cids)
                    or row["model_requests"]!=sum(att[k]["model_request"] for k in cids)
                    or sel["model_requests"]!=row["model_requests"]
                    or row["kept"]!=sum(results[k].get("decision",{}).get("status")=="keep" for k in cids)
                    or row["failed"]!=sum(results[k]["status"]=="FAILED" for k in cids)):
                raise ValueError("branch accounting mismatch")
    productivity=metrics([(props[k],results[k]) for k in sequence],roots)
    if diversity:
        productivity["diversity"]=diversity.stats()
    return dict(contracts=checked,blocked=len(sequence)-checked,productivity=productivity)
