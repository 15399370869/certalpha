"""Immutable receipts for read-only stock observations. No live market lookup on read."""
import hashlib
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def location(root, task):
    if not isinstance(task, str) or not re.fullmatch("[0-9a-f]{32}", task):
        raise ValueError("无效的观察编号")
    return Path(root) / "observations" / (task + ".json")


def make_ref(snapshot):
    response=snapshot
    child = response["subagent"]
    if "report" in response:
        r = response["report"]
        stocks, at, version = [r["code"]], r.get("as_of") or r["date"], r["run"]
        evidence = {"run":version,"report":r}
    else:
        r = response["result"]
        stocks, at = r["parameters"]["stocks"], r["parameters"]["as_of"]
        evidence = r.get("evidence") or {}
        version = evidence.get("data_version") or "UNKNOWN"
    return dict(taskId=child["taskId"], parentRef=child["parentRef"], stocks=stocks, asOf=at,
               dataVersion=version, evidenceFingerprint=fingerprint(evidence) if evidence else None,
               snapshotSha256=fingerprint(snapshot))
    

def archive(root, response, question="", parameters=None):
    if "report" not in response and "parameters" not in (response.get("result") or {}):
        return response
    snapshot=dict(response,question=question,requestedParameters=parameters)
    ref=make_ref(snapshot)
    p = location(root, ref["taskId"])
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("x",encoding="utf8") as out:
        json.dump({"ref":ref,"snapshot":snapshot},out,ensure_ascii=False,allow_nan=False)
    return dict(response, observationRef=ref)


def read(root, task):
    row=json.loads(location(root,task).read_bytes())
    snap=row["snapshot"]
    if row["ref"] != make_ref(snap) or snap["subagent"]["taskId"]!=task:
        raise ValueError("观察快照校验失败")
    return row


def resolve(root, refs, parent):
    if not isinstance(refs,list) or not 1<=len(refs)<=8:
        raise ValueError("每条消息最多附上八次观察")
    found=[]
    for request in refs:
        if not isinstance(request,dict) or set(request)!={"taskId","snapshotSha256"}:
            raise ValueError("无效的观察引用")
        ref=read(root,request["taskId"])["ref"]
        if ref["parentRef"]!=parent or request["snapshotSha256"]!=ref["snapshotSha256"]:
            raise ValueError("观察与主线或原始快照不匹配")
        if ref not in found:
            found.append(ref)
    return found


def observation_boundary(ref, cutoff):
    """Compare availability in the exchange timezone, never the report period."""
    try:
        value = ref["asOf"]
        if len(value) == 10:
            day = date.fromisoformat(value)
        else:
            instant = datetime.fromisoformat(value)
            if instant.tzinfo is None:
                return "unknown_time"
            day = instant.astimezone(timezone(timedelta(hours=8))).date()
        return "after_cutoff" if day > date.fromisoformat(cutoff) else ""
    except (TypeError, ValueError, KeyError, OverflowError):
        return "unknown_time"


def require_research_time(refs, cutoff=None):
    if not refs:
        return
    from .holdout import MINING_END
    end = min(cutoff or MINING_END, MINING_END)
    for ref in refs:
        if observation_boundary(ref, end):
            raise ValueError(f"问股观察 {ref.get('taskId','')} 的可用时间未知或晚于挖掘截止日 {end}，"
                             "请移除该观察及相关文字，仅在普通问股中查看。")


def summaries(root,refs, *, max_chars=700):
    rows=[]
    for ref in refs:
        row=read(root,ref["taskId"])
        if row["ref"]!=ref:
            raise ValueError("观察引用与快照不一致")
        snap=row["snapshot"]
        text = snap.get("answer") or snap.get("report",{}).get("summary","")
        rows.append({"ref":ref,"observation":text if max_chars is None else text[:max_chars]})
    return rows
