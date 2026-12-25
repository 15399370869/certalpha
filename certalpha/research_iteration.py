"""Current exploration only. No historical outcomes, model prose or audit scores."""
from collections import OrderedDict
from threading import Lock
import re
import json

from .history_signals import CACHE,checked_blocks,code_key,comparison,read_index
from .factor_repair import execute
from .research_contract import options
from .search_evidence_journal import digest
from .signal_neighbors import panel_data

VERSION="development-history/v1"
WINDOW=["2019-01-01","2020-12-31"]


def formula_key(f):
    try:
        return code_key(f.code())
    except (KeyError,TypeError,ValueError,SyntaxError):
        return None


class Reference:
    """One pinned index per campaign. All candidates are repriced on reference bucket zero."""
    def __init__(self,adaptive,cache=CACHE):
        self.cache=cache
        self.lock=Lock()
        self.memo=OrderedDict()
        self.index,key=read_index(cache)
        self.panel,self.eligible,self.fp=panel_data()
        grid=self.eligible.loc["2019":"2020"]
        if (self.fp!=self.index["fingerprint"] or list(grid.shape)!=self.index["shape"] or
                digest([list(map(str,grid.index)),list(grid.columns)])!=self.index["grid"]):
            raise ValueError("reference panel mismatch")
        checked_blocks(self.index,cache)
        # Never steer from an unattributed legacy entry or an unverified modifier.
        known=sorted({r["key"] for r in self.index["rows"] if r["source"]=="study"
                      and r["key"]==code_key(r["code"])}) if adaptive else []
        self.policy=dict(version=VERSION,mode="prefer_new" if adaptive else "observe",
                         key=key,as_of=self.index["as_of"],panel=self.fp,known=known,
                         size=len(self.index["rows"]),known_hash=digest(known))

    def check(self,formula):
        with self.lock:
            k=formula_key(formula)
            if not k:
                return dict(status="unsupported")
            if k not in self.memo:
                signal=execute(formula,self.panel,self.eligible,{}).loc["2019":"2020"]
                result=comparison(signal,self.index,self.fp,self.cache)
                # Keep historical formulas, raw IDs and outcomes away from model inputs.
                self.memo[k]=dict(status=result["status"],key=self.policy["key"],as_of=self.policy["as_of"],
                    tested=result["tested"],comparable=result["comparable"],flagged=result["flagged"],
                    top=[{k:r[k] for k in ("id","days","mean","absolute","flag")} for r in result["nearest"]])
                if len(self.memo)>128:
                    self.memo.popitem(last=False)
            return self.memo[k]


def attach(protocol):
    if protocol["source"].get("history_policy")!=VERSION:
        return None
    if list(protocol["arms"])!=["E"] or protocol["search"]!=WINDOW:
        raise ValueError("history comparison outside adaptive development scope")
    try:
        session=Reference("stop_policy" in protocol)
    except (OSError,ValueError,TypeError,AttributeError,KeyError,IndexError):
        protocol["archive_policy"]=dict(version=VERSION,mode="unavailable")
        return None
    protocol["archive_policy"]=session.policy
    return session


def repair(last):
    """Only the immediate development result may direct a follow-up."""
    status=last.get("status")
    reason=last.get("reason","")
    if not status or status=="keep":
        return "baseline",[]
    if status=="failed":
        return ("proposal" if reason=="invalid_proposal" else "execution"),[]
    if status=="insufficient":
        return "coverage",[]
    if status!="discard":
        return "review",[]
    if last.get("ic_up_net_down") is True:
        return "divergence",["smooth","curve","condition"]
    if "net_gain" in reason:
        return "net",["smooth","curve"]
    if reason.startswith("composite_"):
        return "blend",["condition","curve"]
    if "ic_guard" in reason:
        return "ic",["condition","window"]
    return "review",[]


def plan(policy,parent,menu,diagnostics):
    """Replayed against the frozen membership set, even after the active archive changes."""
    known=policy["known"]
    if (policy["version"]!=VERSION or policy["mode"]!="prefer_new" or digest(known)!=policy["known_hash"]
            or not re.fullmatch("[0-9a-f]{64}",policy["key"]) or known!=sorted(set(known))):
        raise ValueError("invalid history policy")
    seen=set(known)
    last=diagnostics.get("last_test") or {}
    reason,preferred=repair(last)
    original=options("E",diagnostics,parent,menu)
    # Only retain registered edits supported by an original diagnostic observation.
    fresh={k:f for k,f in menu.items() if formula_key(f) not in seen}
    alternatives=options("E",diagnostics,parent,fresh)
    selected=alternatives or original
    suggested=[k for k in selected if k.split("=")[0] in preferred]
    if suggested:
        selected={k:selected[k] for k in suggested}
    return selected,dict(reason=reason,preferred=suggested,avoided=[k for k in original if k not in fresh]
                         if alternatives else [],all_seen=bool(original and not alternatives),
                         proposed=list(selected))


def verify_checks(protocol,events):
    """Replay the snapshot binding and decision inputs without consulting a newer archive."""
    from .research_preparation import timestamp
    from .signal_neighbors import POLICY,THRESHOLD
    policy=protocol.get("archive_policy",{})
    adaptive="stop_policy" in protocol
    mode=policy.get("mode")
    if (protocol["source"].get("history_policy")!=VERSION or policy.get("version")!=VERSION
            or protocol["search"]!=WINDOW or list(protocol["arms"])!=["E"]
            or mode not in ("unavailable","prefer_new" if adaptive else "observe")):
        raise ValueError("invalid archive scope")
    if mode!="unavailable":
        known=policy["known"]
        if (not timestamp(policy["as_of"]) or timestamp(policy["as_of"])>timestamp(events[0]["at_utc"])
                or digest(known)!=policy["known_hash"] or known!=sorted(set(known))
                or (known and not adaptive) or len(known)>policy["size"] or policy["size"]<=0
                or any(not re.fullmatch("[0-9a-f]{64}",h) for h in [policy["key"],policy["panel"],*known])):
            raise ValueError("invalid archive membership")
    attempts=set()
    for event in events:
        kind,p=event["kind"],event["payload"]
        if kind=="FREEZE":
            break
        if kind=="ATTEMPT":
            attempts.add(p["candidate_id"])
            if ("strategy" in p)!=(mode=="prefer_new"):
                raise ValueError("unexpected choice policy")
        if kind!="PROPOSAL" or "invalid" in p or p["candidate_id"] not in attempts:
            continue
        record=p.get("archive_check") or {}
        status=record.get("status")
        if status=="unavailable" or (mode!="unavailable" and status=="unsupported"):
            continue
        if (mode=="unavailable" or status not in ("computed","insufficient") or
                any(record.get(k)!=policy[k] for k in ("key","as_of")) or
                record.get("tested")!=policy["size"]):
            raise ValueError("archive comparison binding mismatch")
        count=record["comparable"]
        flags=record["flagged"]
        if (type(count) is not int or not 0<=count<=policy["size"] or (count>0)!=(status=="computed")
                or len(record["top"])!=min(3,count) or set(flags)-{"same","inverse","mixed","ordinary"}
                or any(type(n) is not int or n<0 for n in flags.values()) or sum(flags.values())!=count):
            raise ValueError("invalid comparison coverage")
        for row in record["top"]:
            x,a=row["mean"],row["absolute"]
            expected=("same" if x>=THRESHOLD else "inverse" if x<=-THRESHOLD else
                      "mixed" if a>=THRESHOLD else "ordinary")
            if (not abs(x)<=a+1e-12 or not 0<=a<=1 or row["flag"]!=expected
                    or not flags.get(expected) or row["days"]<POLICY["min_common_days"]):
                raise ValueError("invalid comparison evidence")


def check_candidate(reference,formula):
    try:
        return reference.check(formula)
    except (OSError,ValueError,TypeError,KeyError,IndexError,ArithmeticError,AttributeError):
        return dict(status="unavailable")


def update_study(folder):
    """Only a completed study in the real, designated runs folder may publish."""
    from .free_catalog import ROOT,save
    from .history_signals import extend
    if (folder.resolve().parent!=(ROOT/"certalpha_runs").resolve() or
            not re.fullmatch("autoresearch_v2_[a-zA-Z0-9_-]{1,80}",folder.name)):
        raise ValueError("unexpected publication path")
    try:
        if not (CACHE/"index.json").is_file():
            from .history_signals import build
            history=folder.parent/"workspace"/"history.jsonl"
            rows=[]
            if history.exists():
                for line in history.read_bytes().splitlines():
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        continue
            build(rows,runs=folder.parent,cache=CACHE)
        receipt=extend(folder,cache=CACHE)
    except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
        receipt=dict(status="pending",error=type(exc).__name__)
    save(folder/"archive_receipt.json",receipt)
    return receipt
