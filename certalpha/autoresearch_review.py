"""Reconcile model attempts, local decisions and historical checks by candidate ID."""
from collections import Counter
import json

from .search_evidence_journal import digest


def _diagnosis(cid, att, proposals, results):
    task, index = cid.split("/")
    donor = att["diagnostic_source"]
    if task.endswith("-F") and (not donor or donor == task or donor.split("-")[1:] != task.split("-")[1:]):
        raise ValueError("invalid negative control")
    if task.endswith("-E") and donor != task:
        raise ValueError("incorrect diagnosis source")
    source_id = f"{donor}/{index}"
    source_parent = proposals[source_id]["parent_candidates"][0]
    diag = results[source_parent]["diagnostics"]
    last = results[f"{donor}/{int(index)-1}"]
    prior = {}
    if int(index)>1:
        lastprop = proposals[last["candidate_id"]]
        if last["status"] == "EVALUATED":
            prior = dict(edit=lastprop["edit"], **last["decision"])
        elif last.get("phase") == "proposal":
            prior = dict(status="failed", reason="invalid_proposal")
        else:
            prior = dict(edit=lastprop["edit"], status="failed", reason=last["error"])
    evidence = dict(diag, last_test=prior)
    if digest(evidence) != att["diagnostic_digest"]:
        raise ValueError("diagnostic evidence mismatch")
    return source_id, evidence


def verify_plans(events, protocol):
    """Replay only pre-trial observations, registered edits and outcomes. No audit input."""
    from .factor_repair import Formula
    from .research_contract import VERSION, options, verify_contract
    from . import research_v28 as v28
    version = protocol["contract_version"]
    from . import research_v213 as v213
    if version not in (VERSION, v28.VERSION, v213.VERSION):
        raise ValueError("unknown hypothesis contract")
    paired = version == v28.VERSION
    if paired and (protocol.get("design") != v28.POLICY or protocol["arms"] != v28.ARMS
                   or protocol["budget"] != 5 or len(protocol["tasks"]) > 48):
        raise ValueError("invalid paired design")
    def by_id(kind):
        return {e["payload"]["candidate_id"]: e["payload"] for e in events if e["kind"] == kind}
    attempts, proposals, results = map(by_id, ("ATTEMPT", "PROPOSAL", "RESULT"))
    allocations = {e["payload"]["task"]: e["payload"]["spent"] for e in events
                   if e["kind"] == "SELECTION" and "stop_policy" in protocol}
    checked = blocked = 0
    for task in protocol["tasks"]:
        arm = task[-1]
        incumbent = task + "/0"
        parent = Formula(task.split("-")[0])
        seen = {parent}
        for n in range(1, allocations.get(task, protocol["budget"])+1):
            cid = f"{task}/{n}"
            att, prop, out = attempts[cid], proposals[cid], results[cid]
            if prop["parent_candidates"] != [incumbent]:
                raise ValueError("proposal did not inherit incumbent")
            source, diag = _diagnosis(cid, att, proposals, results) if arm in "EF" else (None, {})
            menu = {k:f for k,f in parent.children(protocol["neutral_available"]) if f not in seen}
            if paired and arm in "CDEF":
                peer = task[:-1]+dict(C="D", D="C", E="F", F="E")[arm]
                other = Formula(**proposals[proposals[f"{peer}/{n}"]["parent_candidates"][0]]["formula"])
                used = {Formula(**proposals[f"{peer}/{j}"]["formula"]) for j in range(n)
                        if "formula" in proposals[f"{peer}/{j}"]}
                sibling = {k:f for k,f in other.children(protocol["neutral_available"]) if f not in used}
                keys = v28.paired_menu(task, n, menu, sibling)
                if keys != att.get("ordered_edits"):
                    raise ValueError("paired menu changed")
                plans = v28.plans_for(arm, diag, parent, menu, keys)
                if "invalid" not in prop and (type(prop.get("option_id")) is not int
                        or not 1 <= prop["option_id"] <= len(keys) or keys[prop["option_id"]-1] != prop.get("edit")):
                    raise ValueError("option binding changed")
            else:
                plans = options(arm, diag, parent, menu)
                policy=protocol.get("archive_policy")
                if policy and policy["mode"]=="prefer_new":
                    from .research_iteration import plan
                    plans,strategy=plan(policy,parent,menu,diag)
                    if strategy!=att.get("strategy"):
                        raise ValueError("history or repair plan changed")
            model = bool(plans) and arm in "CDEF" and protocol["generator"] == "model"
            if (protocol.get("archive_policy",{}).get("mode")=="prefer_new" and
                    att["strategy"]["all_seen"]):
                if prop.get("origin")!="history_rule" or prop.get("edit")!=next(iter(plans)):
                    raise ValueError("invalid repeat fallback")
                model=False
            if (att["plans_digest"] != digest(plans) or att["available"] != len(plans)
                    or att["model_request"] != model):
                raise ValueError("invalid pre-trial evidence or menu")
            if "invalid" in prop:
                if (out.get("phase") != "proposal" or out["status"] != "FAILED"
                        or out["error"] != prop["invalid"] or ("no_directed_edit" == prop["invalid"]) != (not plans)):
                    raise ValueError("invalid rejected proposal")
                blocked += 1
                continue
            key = prop.get("edit")
            if key not in plans or Formula(**prop["formula"]) != menu[key]:
                raise ValueError("unregistered hypothesis edit")
            child = menu[key]
            check = v213.verify_contract if version == v213.VERSION else verify_contract
            check(prop, out, parent, child, plans[key], source, model, version)
            seen.add(child)
            checked += 1
            if out.get("decision", {}).get("status") == "keep":
                incumbent, parent = cid, child
    return dict(contracts=checked, blocked=blocked)


def reconcile(directory, summary):
    p = summary["protocol"]
    binding = p.get("model_task")
    receipts, started = {}, {}
    if binding:
        for path in (directory / "llm_audit" / binding["task_id"]).glob("*.json"):
            if path.name == "task.json":
                continue
            r = json.loads(path.read_bytes())
            key = r.get("request_id")
            if (not key or r["task_id"] != binding["task_id"] or
                    any(r[k] != v for k, v in binding["identity"].items())):
                raise ValueError("receipt identity mismatch")
            if path.name.endswith(".started.json"):
                if key in started or r["status"] != "STARTED":
                    raise ValueError("duplicate model request")
                started[key] = r["attempt_id"]
            else:
                if key in receipts:
                    raise ValueError("duplicate receipt")
                receipts[key] = r
    attempts, proposals, results = {}, {}, {}
    with (directory / "events.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            event = json.loads(line)
            row = event["payload"]
            if event["kind"] in ("ATTEMPT", "PROPOSAL", "RESULT"):
                dest = {"ATTEMPT": attempts, "PROPOSAL": proposals, "RESULT": results}[event["kind"]]
                dest[row["candidate_id"]] = row
    target = {cid for cid, a in attempts.items() if a["model_request"]}
    efficient=p.get("contract_version") in ("v2.9","v2.10","v2.11","v2.12","v2.14","v2.15","v2.16","v2.17","v2.18")
    expected = target if efficient else {cid for cid in attempts if cid.split("/")[0][-1] in "CDEF" and binding
                and attempts[cid].get("available", 1)
                and not (p.get("archive_policy",{}).get("mode")=="prefer_new" and
                         attempts[cid].get("strategy",{}).get("all_seen"))}
    if (target != expected or set(started) != expected or set(receipts) != expected
            or len(set(started.values())) != len(started)
            or any(started[cid] != receipts[cid]["attempt_id"] for cid in expected)):
        raise ValueError("model budget or receipt mismatch")
    rows = {arm: Counter() for arm in p["arms"]}
    distinct = {arm: set() for arm in rows}
    issue, references = {}, {}
    for cid, att in attempts.items():
        task, index = cid.split("/")
        arm = task[-1]
        b = rows[arm]
        b["attempts"] += 1
        outcome = results[cid]
        reserve = efficient and proposals[cid].get("origin")=="reserve"
        if att["model_request"]:
            r = receipts[cid]
            b["sent"] += 1
            if (r["status"] == "RESPONSE_RECEIVED" and r.get("returned_model_status") == "matches"
                    and r.get("returned_model") == binding["identity"]["requested_model"]):
                b["matched"] += 1
            else:
                issue[cid] = r.get("error_type") or "model_mismatch"
                if reserve and (r["status"]!="FAILED" or proposals[cid]["model_error"]!="transport_failed"):
                    raise ValueError("invalid fallback receipt")
                if outcome["status"] == "EVALUATED" and not reserve:
                    raise ValueError("evaluated without a valid model receipt")
            usage = r.get("provider_usage") or {}
            if type(usage.get("total_tokens")) is int:
                b["tokens"] += usage["total_tokens"]
                b["reported"] += 1
        if reserve:
            b["recovered"]+=1
        if outcome["status"] == "EVALUATED":
            b["evaluated"] += 1
            distinct[arm].add(outcome["ast_hash"])
            decision = outcome["decision"]
            b["kept"] += int(decision["status"] == "keep")
            if decision.get("parent_net_delta") is not None:
                b["paired"] += 1
                b["parent_gain_bp"] += decision["parent_net_delta"]*10000
        else:
            issue.setdefault(cid, outcome.get("error", "failed"))
        if arm in "EF":
            source_id, _ = _diagnosis(cid, att, proposals, results)
            references[cid] = source_id
    for arm, b in rows.items():
        b["distinct"] = len(distinct[arm])
        b["failed"] = b["attempts"] - b["evaluated"]
        b["mean_parent_bp"] = b["parent_gain_bp"]/b["paired"] if b["paired"] else None
        if any(b[k] != summary["arms"][arm][k] for k in ("attempts", "kept", "failed")):
            raise ValueError("summary counts disagree")
    pairs = changed = 0
    for cid in attempts:
        if not cid.endswith("-E/1"):
            continue
        mirrored = cid[:-3]+"F/1"
        if mirrored in proposals and proposals[cid].get("edit") and proposals[mirrored].get("edit"):
            pairs += 1
            changed += int(proposals[cid]["edit"] != proposals[mirrored]["edit"])
    return dict(arms=rows, issues=issue, diagnosis_checks=len(references), first_pairs=pairs,
                changed=changed, unique_children=len(set().union(*distinct.values())))
