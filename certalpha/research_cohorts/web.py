"""Local, read-only projections; validation rows are shown only after full verification."""
from functools import lru_cache
from pathlib import Path
import json
from . import VERSIONS
from .comparison import compare
from .diagnosis import diagnose
from .engine import verify,screened
from .hypotheses import REASONS

PREFIX="autoresearch_v2_cohort_"


def plan(body):
    if set(body)!={"mode","version","seeds","budget","development_only"} or body["mode"]!="cohort":
        raise ValueError("跨股票研究只允许本地规则")
    version,budget,seeds=body["version"],body["budget"],body["seeds"]
    if (version not in (*VERSIONS,"compare") or type(budget) is not int or budget not in (5,10,15,20)
        or seeds not in ([263],[263,269],[277,281],[283,293]) or any(type(n) is not int for n in seeds)
        or type(body["development_only"]) is not bool):
        raise ValueError("未登记的跨股票研究配置")
    versions=VERSIONS if version=="compare" else (version,)
    return ["study","--versions",*versions,"--seeds",*map(str,seeds),"--budget",str(budget),
            "--auto-memory",*(["--development-only"] if body["development_only"] else [])]


def brief(row):
    # A held-out row can be diagnosed in isolation after verification. It must not
    # become the source for a new proposal or be compared with development stocks.
    causes=row["diagnosis"] if "diagnosis" in row else diagnose([row])[0]
    gate=row["gate"]
    return dict(group=row["bucket"],**row["decision"],costs=row["costs"],
                ordinary=gate["reason"],ic=gate.get("child_ic"),blend=gate.get("composite_child_ic"),
                flags=[REASONS[k] for k in causes.get("flags",[])],
                support=row["event_support"],style={k:row["style"].get(k) for k in
                                                ("r2","mean","dominant","paired","reason")},
                structure=causes.get("structure",{}),stress=row["stress"],controls=row["controls"],
                peers={k:v["nearest"] for k,v in row["peers"].items()})


def _trial(trial,checks):
    cid=trial["candidate_id"]
    new=trial["idea"]
    return dict(id=cid,route=trial["route"],name=new["name"],driver=new["spec"]["driver"],
                channel=new["spec"]["channel"],window=new["spec"]["window"],basis=trial["allocation"]["basis"],
                prior=trial["allocation"]["prior"],prediction=new["prediction"],
                expression=new["code"]["expression"],consensus=trial["consensus"],
                trigger=trial["trigger"],retest=screened(trial),
                skipped=[{k:r.get(k) for k in ("match","candidate_id","source","evidence")} for r in trial["rejected"]],
                groups=[brief(r) for r in trial["rows"]],
                checks={k:brief(batch[cid]) for k,batch in checks.items() if cid in batch})


@lru_cache(maxsize=3)
def _completed(folder,signature):
    _,by_arm,summary,checks=verify(folder)
    panels=_coverage(folder)
    opened=folder/"validation_open.json"
    return dict(state="done",verified=True,summary=summary,
                comparison=compare(summary,by_arm,checks),
                prior_use=json.loads(opened.read_bytes())["prior_use"] if opened.exists() else False,
                panels=panels,trials={k:[_trial(t,checks) for t in rows] for k,rows in by_arm.items()})


def _coverage(folder):
    with (folder/"development.jsonl").open("rb") as stream:
        next(stream)
        return json.loads(next(stream))["payload"]["panels"]


def view(folder,active=False,exit_code=None):
    folder=Path(folder)
    files=["summary.json","freeze.json","development.jsonl","memory.json",
           "validation.jsonl","validation_open.json"]
    try:
        if (folder/"summary.json").is_file() and (folder/"report.md").is_file():
            signature=tuple((f,(folder/f).stat().st_mtime_ns,(folder/f).stat().st_size)
                            for f in files if (folder/f).is_file())
            return dict(_completed(folder,signature),id=folder.name)
        path=folder/"development.jsonl"
        cancelled=(folder/"cancel.request").is_file()
        progress=total=0
        if path.is_file():
            with path.open("rb") as stream:
                header=stream.readline()
                if header.endswith(b"\n"):
                    s=json.loads(header)["payload"]["settings"]
                    total=s["budget"]*len(s["families"])*len(s["seeds"])*len(s["versions"])
                    progress=sum(b'"kind": "RESULT"' in line[:180] for line in stream if line.endswith(b"\n"))
        phase=("验证中" if (folder/"validation_open.json").is_file() else
               "冻结核验" if (folder/"freeze.json").is_file() else "开发评估")
        state=("stopping" if cancelled else "running") if active else (
            "cancelled" if cancelled else "failed" if exit_code or (folder/"interrupted.json").exists() else "unconfirmed")
        return dict(id=folder.name,state=state,verified=False,progress=progress,total=total,phase=phase)
    except (ValueError,TypeError,KeyError,IndexError,StopIteration,OSError,AttributeError) as exc:
        raise ValueError("跨股票研究证据不完整或已变化") from exc
