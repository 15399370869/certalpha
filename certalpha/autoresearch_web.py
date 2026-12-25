"""Loopback workbench. Project the journal into small public views, never expose provider config."""
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
import re
import subprocess
import sys
from threading import Lock
from uuid import uuid4

from .search_evidence_journal import digest
from .autoresearch_trace import annotate, attach_receipts, label, protocol_view
from .task_control import file_lock
from .evaluation_access import _pid_alive

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "certalpha_runs"
ID = re.compile(r"autoresearch_v2_[a-zA-Z0-9_-]{1,80}")
FAMILIES = ("reversal", "trend", "volume", "low_vol")
_lock = Lock()
_jobs = {}


def _active():
    for key, proc in _jobs.items():
        if proc.poll() is None:
            return key
    record = RUNS / "workspace/autoresearch-active.json"
    if record.is_file():
        info = json.loads(record.read_bytes())
        if (info["id"] not in _jobs and ID.fullmatch(info["id"])
                and not (folder(info["id"]) / "report.md").exists() and _pid_alive(info["pid"])):
            return info["id"]
    return None


def provider(choice=None, *, expected=None):
    from .task_llm import model_id
    selected = model_id(choice)
    try:
        reg = json.loads((RUNS / "workspace/providers.json").read_text("utf8"))
        (pair,) = [(n, p) for n, p in reg.items() if p.get("active")]
        name, p = pair
        if expected is not None and digest([name, p["model"], p["base_url"]]) != expected:
            return None
        model = selected or p["model"]
        return dict(model=model, fingerprint=digest([name, model, p["base_url"]]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _selection(body):
    """Validate the displayed provider, then pin the requested model for the worker."""
    from .task_llm import model_id
    payload = dict(body)
    choice = model_id(payload.pop('model', None))
    if choice:
        if not payload.get("provider"):
            raise ValueError("离线规则任务不能指定生成模型")
        active = provider(choice, expected=payload["provider"])
        if not active:
            raise ValueError("工作台服务商已变化，请刷新页面")
        payload["provider"] = active["fingerprint"]
        return payload, active
    return payload, None


def plan(body):
    if isinstance(body,dict) and body.get("mode")=="cohort":
        from .research_cohorts.web import plan as cohort_plan
        return cohort_plan(body)
    if not isinstance(body, dict) or set(body) - {"model"} != {"mode", "families", "seeds", "budget", "provider"}:
        raise ValueError("请检查配置字段")
    body, selected = _selection(body)
    mode, families, seeds, budget = (body[k] for k in ("mode", "families", "seeds", "budget"))
    standalone = mode=="single_v213"
    paired = mode == "paired_v28"
    quality = mode=="quality_v211"
    reconstruct = mode=="reconstruct_v216"
    expanded = mode in ("sources_v217","adaptive_v218")
    falsify = mode=="falsify_v215" or reconstruct or expanded
    compose = mode=="compose_v214" or falsify
    mechanisms = mode=="mechanisms_v212" or compose
    if mechanisms and body["provider"] is not None:
        raise ValueError("经济假说搜索仅支持离线规则")
    diverse = mode=="diverse_v210" or quality or mechanisms
    efficient = mode=="efficient_v29" or diverse
    preset = efficient and seeds in ([43,71],[101,103,107,109],[131,137],[151,157],[173,179],[181,191],[193,197],[199,211],[223,227],[229,233],[239,241],[251,257])
    if (mode not in ("search", "benchmark", "paired_v28", "efficient_v29","diverse_v210","quality_v211","mechanisms_v212","single_v213","compose_v214","falsify_v215","reconstruct_v216","sources_v217","adaptive_v218") or type(budget) is not int or not 1 <= budget <= 30
            or (diverse and budget not in (10,15,20,25))
            or (paired and budget != 5)
            or not isinstance(families, list) or not families or any(f not in FAMILIES for f in families)
            or len(set(families)) != len(families) or (mode in ("benchmark","paired_v28") and len(families) < 2)
            or not isinstance(seeds, list) or any(type(s) is not int for s in seeds)
            or (not preset and (not 1 <= len(seeds) <= 2 or any(s not in (17,29) for s in seeds)))
            or len(set(seeds)) != len(seeds)):
        raise ValueError("参数不合法，六组对照至少需要两个不同家族")
    if (standalone or efficient) and budget*len(families)*len(seeds)>160:
        raise ValueError("高效搜索最多分配 160 次尝试")
    args = ["search" if standalone or efficient else "benchmark" if paired else mode, "--families", *families, "--seeds", *map(str, seeds), "--budget", str(budget)]
    if efficient:
        args.append("--adaptive-v218" if mode=="adaptive_v218" else "--sources-v217" if expanded else "--reconstruct-v216" if reconstruct else "--falsify-v215" if falsify else "--compose-v214" if compose else "--mechanisms-v212" if mechanisms else "--quality-v211" if quality else "--diverse-v210" if diverse else "--efficient-v29")
    if standalone:
        args.append("--single-v213")
    if paired:
        args.append("--paired-v28")
    if body["provider"] is not None:
        active = selected or provider()
        if not active or active["fingerprint"] != body["provider"]:
            raise ValueError("工作台模型已变化，请刷新页面")
        args.extend(["--model", "--expected-provider", active["fingerprint"],
                     "--workers", "2" if paired else "4" if mode == "benchmark" else "1"])
        if active.get("model"):
            args.extend(["--model-id", active["model"]])
    return args


def start(body):
    from .mining_workbench import active as mining_active
    inquiry = isinstance(body, dict) and body.get("mode") == "inquiry"
    if inquiry:
        from .inquiry import validate, duplicate_question
        body, selected = _selection(body)
        question = validate(body, selected or provider())
    else:
        args = plan(body)
    record = RUNS / "workspace/autoresearch-active.json"
    with _lock, file_lock(record) as acquired:
        if not acquired or _active() or mining_active():
            raise ValueError("已有研究在运行，请等待完成或停止")
        name = "autoresearch_v2_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8]
        if inquiry:
            previous = duplicate_question(RUNS, question)
            if previous:
                return {"id": previous, "reused": True}
            name = name.replace("_v2_", "_v2_topic_")
            dest = folder(name)
            dest.mkdir(exist_ok=False)
            (dest / "question.json").write_text(json.dumps(question, ensure_ascii=False), "utf8")
            command = [str(ROOT / "scripts/run_inquiry.py"), str(dest)]
        elif body["mode"]=="cohort":
            name=name.replace("_v2_","_v2_cohort_")
            command=[str(ROOT/"scripts/run_cohort_research.py"),*args,"--out",str(folder(name))]
        else:
            command = [str(ROOT / "scripts/run_autoresearch_v2.py"), *args, "--out", str(RUNS / name)]
        exe = ROOT / ".venv/Scripts/python.exe"
        proc = subprocess.Popen([str(exe if exe.exists() else sys.executable),
                                 *command],
                                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        _jobs[name] = proc
        tmp = record.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(id=name, pid=proc.pid)), "utf8")
        tmp.replace(record)
        return {"id": name}


def folder(name):
    if not ID.fullmatch(name) or (RUNS / name).resolve().parent != RUNS.resolve():
        raise ValueError("研究编号无效")
    return RUNS / name


def cancel(name):
    d = folder(name)
    with _lock:
        if name != _active() or not d.exists() or (d / "summary.json").exists():
            raise ValueError("此任务当前无法停止")
        (d / "cancel.request").touch()
    return {"id": name}


def catalog():
    with _lock:
        names = {p.name for p in RUNS.glob("autoresearch_v2_*") if p.is_dir() and ID.fullmatch(p.name)}
        active = _active()
        if active:
            names.add(active)
        topics = sorted((n for n in names if n.startswith("autoresearch_v2_topic_")), reverse=True)
        names.difference_update(topics)
        cohorts=sorted((n for n in names if n.startswith("autoresearch_v2_cohort_")),
                       key=lambda n:(RUNS/n).stat().st_ctime_ns if (RUNS/n).exists() else 10**21,reverse=True)
        names.difference_update(cohorts)
        return dict(cohorts=cohorts[:100],topics=topics[:100], provider=provider(), active=active, paired_v28=True, efficient_v29=True, diverse_v210=True, quality_v211=True, mechanisms_v212=True, compose_v214=True, falsify_v215=True, reconstruct_v216=True, sources_v217=True, adaptive_v218=True, single_v213=True,
                    ids=sorted(names, key=lambda n: (RUNS/n).stat().st_ctime_ns if (RUNS/n).exists()
                               else 10**21, reverse=True)[:100])


def receipts(d):
    counts = dict(sent=0, matched=0, failed=0, tokens=0, known=0)
    for path in (d / "llm_audit").glob("*/*.json"):
        if path.name == "task.json":
            continue
        if path.name.endswith(".started.json"):
            counts["sent"] += 1
            continue
        try:
            r = json.loads(path.read_bytes())
        except (OSError, ValueError):
            continue
        if r.get("returned_model_status") == "matches":
            counts["matched"] += 1
        else:
            counts["failed"] += 1
        total = (r.get("provider_usage") or {}).get("total_tokens")
        if type(total) is int:
            counts["tokens"] += total
            counts["known"] += 1
    return counts


@lru_cache(maxsize=4)
def project(d, journal_version, summary_version, receipt_version):
    path = d / "events.jsonl"
    rows, selected, comparisons, arms = {}, {}, {}, {}
    protocol, stage, verified = {}, "准备数据", False
    activity = []
    if journal_version:
        with path.open("rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    break
                e = json.loads(line)
                kind, p = e["kind"], e["payload"]
                cid = p.get("candidate_id")
                # Publish only event coordinates. Provider configuration and raw payloads stay local.
                if kind in ("RUN","ATTEMPT","PROPOSAL","RESULT","SELECTION","FREEZE","AUDIT","ABORT","END"):
                    activity.append(dict(seq=e.get("sequence"), at=e.get("at_utc"), kind=kind,
                                         row=cid, task=p.get("task"), digest=label(e.get("sha256")),
                                         error=label(p.get("error")) if kind == "ABORT" else None))
                if kind == "RUN":
                    protocol = p
                    stage = "基线计算"
                elif kind == "ATTEMPT":
                    stage = "探索"
                    rows[cid] = dict(id=cid, source=p.get("diagnostic_source"), choices=p.get("ordered_edits"),
                                     repair=p.get("repair"),incumbent=p.get("incumbent"),counterexample=p.get("counterexample"))
                    if p.get("strategy"):
                        rows[cid]["strategy"]=p["strategy"]
                elif kind == "PROPOSAL":
                    if p.get("proposal_review"):
                        rows.setdefault(cid,dict(id=cid))["proposal_review"]=p["proposal_review"]
                    mechanism=(p.get("formula") or {}).get("mechanism")
                    if mechanism:
                        from .economic_hypotheses import hypothesis_for
                        h=hypothesis_for(mechanism)
                        rows.setdefault(cid,dict(id=cid)).update(mechanism=mechanism, mechanism_name=h.name,
                                                             prediction=h.prediction)
                    rows.setdefault(cid, dict(id=cid)).update(
                        parent=next(iter(p["parent_candidates"]), None), edit=p.get("edit"),
                        hypothesis=p.get("hypothesis"), code=p.get("code"), contract=p.get("contract"),
                        option_id=p.get("option_id"), origin=p.get("origin"), model_error=p.get("model_error"))
                    if p.get("references"):
                        rows[cid].update(references=p["references"],neighbors=p.get("neighbors"))
                    if p.get("archive_check"):
                        rows[cid]["archive_check"]=p["archive_check"]
                elif kind == "RESULT":
                    diag = p.get("diagnostics", {})
                    diag.pop("rolling60", None)
                    decision = p.get("decision") or dict(status="baseline" if p["status"] == "EVALUATED"
                                                          else "failed", reason=p.get("error"))
                    rows[cid].update(decision=decision, diagnostics=diag, test=p.get("test"))
                    from .failure_diagnosis import development_notes
                    notes=development_notes(decision,diag)
                    if notes:
                        rows[cid]["development_notes"]=notes
                elif kind == "SELECTION":
                    from .iteration_stop import LABELS
                    selected[p["task"]] = dict(candidate=p["candidate_id"], spent=p.get("spent"),
                                                stop=p.get("stop"), stop_label=LABELS.get(p.get("stop")))
                elif kind == "FREEZE":
                    stage = "冻结后复核"
                elif kind == "AUDIT":
                    selected[p["task"]].update(audit=p["audit"])
                elif kind == "ABORT":
                    stage = "已中止"
                if kind in ("ATTEMPT", "PROPOSAL", "RESULT"):
                    annotate(rows[cid], kind, e.get("at_utc"), p, e.get("observation"))
    attach_receipts(d, protocol, rows)
    review = None
    if summary_version:
        from .autoresearch_benchmark import verify
        from .autoresearch_review import reconcile
        proof=verify(d)
        verified = True
        summary = json.loads((d / "summary.json").read_bytes())
        comparisons, arms, stage = summary["contrasts"], summary["arms"], "已完成"
        if "workers" in protocol:
            from .research_comparison_view import reportable
            review = reconcile(d, summary)
            comparisons = reportable(summary, review)
            for cid, reason in review["issues"].items():
                if rows[cid].get("origin")=="reserve":
                    rows[cid]["model_error"]=reason
                else:
                    rows[cid]["decision"]["reason"] = reason
    return dict(tasks=protocol.get("tasks", []), budget=protocol.get("budget", 0), activity=activity,
                trace_protocol=protocol_view(protocol),
                stop_policy=protocol.get("stop_policy"),
                productivity=proof.get("productivity") if verified else None,
                deduplicate=protocol.get("design",{}).get("deduplicate"),
                redistribution=protocol.get("design",{}).get("redistribution"),
                contract_version=protocol.get("contract_version"), search=protocol.get("search"),
                audit_dates=protocol.get("source",{}).get("audit"),
                exhausted=[r["task"] for r in summary["rows"] if r["failed"] == r["spent"]] if verified else [],
                generator=protocol.get("generator"), verified=verified, rows=list(rows.values()),
                layer_tail=proof["tail"] if verified else None,
                selected=selected, contrasts=comparisons, arms=arms, stage=stage, review=review,
                model=((protocol.get("model_task") or {}).get("identity") or {}).get("requested_model"))


def detail(name):
    d = folder(name)
    with _lock:
        proc = _jobs.get(name)
        active = _active() == name
        if not active and not proc and not d.is_dir():
            raise ValueError("研究不存在")
    if name.startswith("autoresearch_v2_topic_"):
        from .inquiry import view
        return view(d, active)
    if name.startswith("autoresearch_v2_cohort_"):
        from .research_cohorts.web import view
        return view(d,active,proc.returncode if proc else None)

    def version(file):
        p = d / file
        return p.stat().st_mtime_ns if p.is_file() else None
    try:
        receipt_version = tuple(sorted(
            (path.parent.name, path.name, path.stat().st_mtime_ns) for path in (d / "llm_audit").glob("*/*.json")))
        view = project(d, version("events.jsonl"), version("summary.json") if not active else None,
                       receipt_version)
    except (ValueError, KeyError, TypeError, OSError, IndexError):
        raise ValueError("实验账本未通过核验，请检查原始记录") from None
    cancelled = (d / "cancel.request").exists()
    if active:
        state = "stopping" if cancelled else "running"
    elif cancelled and not view["verified"]:
        state = "cancelled"
    elif (proc and proc.returncode) or view["stage"] == "已中止":
        state = "failed"
    elif not view["verified"]:
        # External writers have no workspace PID. An absent summary is inconclusive.
        state = "unconfirmed"
    else:
        state = "failed" if view["exhausted"] or any(
            row["attempts"] == row["failed"] for row in view["arms"].values()) else "done"
    layers = None
    if view["verified"]:
        from .autoresearch_layers import read_review
        layers = read_review(d, view["layer_tail"])
    exposure=None
    if view["verified"] and view["contract_version"] in ("v2.15","v2.17","v2.18"):
        from .exposure_review import read
        exposure=read(d,view["layer_tail"],view["productivity"]["diversity"]["mechanism_candidates"])
    return dict(**view, id=name, state=state, usage=receipts(d), layers=layers,exposure_review=exposure,
                exit_code=proc.returncode if proc else None)
