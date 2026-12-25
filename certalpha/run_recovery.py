"""Read-only evidence used by workspace finalization and restart recovery."""
import json
from pathlib import Path
import re


def owner_may_be_live(meta):
    from .evaluation_access import _pid_alive
    pid = meta.get("pid_host")
    if not pid:
        return False  # legacy activity entries without host ownership
    if type(pid) is not int or not 0 < pid < 2**31:
        return True
    try:
        return _pid_alive(pid)
    except (OSError, ValueError, OverflowError):
        return True


def recorded(path, rid):
    """Read under the history lock when used for check-and-append."""
    if path.is_file():
        with path.open(encoding="utf8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and row.get("runId") == rid:
                    return True
    return False


def terminal_snapshot(folder, rid, kind):
    """The snapshot may have committed just before history append was interrupted."""
    from .status_model import is_terminal
    path = folder / "report_snapshot.json"
    if not path.exists():
        return None
    if path.is_symlink():
        raise ValueError("快照路径异常")
    snap = json.loads(path.read_bytes())
    if (not isinstance(snap, dict) or snap.get("kind") != kind or snap.get("runId") != rid
            or not is_terminal(snap) or not snap.get("finishedAt")):
        raise ValueError("快照身份或终态不完整，保留待核对")
    return dict(snap, result=snap)


def failure_trace(rec, folder):
    """Keep execution, exploration debit and evaluated trial separate. No log content."""
    if rec.get("kind") != "prescreen" or rec.get("status") not in (
            "failed", "interrupted", "cancelled", "timeout"):
        return None
    trial = rec.get("exploration_trial") or {}
    debit = (trial.get("kind") == "exploration_trial" and
             trial.get("run_id") == rec["runId"] and trial.get("hyp_id") == rec.get("hyp_id")
             and bool(trial.get("hyp_id")))
    def size(name):
        path = folder / name
        try:
            return path.stat().st_size if not path.is_symlink() else None
        except OSError:
            return None

    stage = None
    live = folder / "live.json"
    try:
        if not live.is_symlink() and live.stat().st_size <= 1024 * 1024:
            info = json.loads(live.read_bytes())
            if isinstance(info, dict) and isinstance(info.get("stage"), str):
                stage = info["stage"].strip()[:120] or None
    except (ValueError, OSError):
        pass
    out, err = size("child_stdout.log"), size("child_stderr.log")
    result = rec.get("result") or {}
    return dict(stage=stage, stdout_bytes=out, stderr_bytes=err,
                exit_code=rec.get("exitCode"), error_class=rec.get("error_class"),
                budget="reserved" if debit else "unknown",
                reservation_seq=trial.get("seq") if debit else None,
                trial_id=result.get("trial_id"), evaluated=rec.get("evaluated") is True)


def trace_failure(rec, folder):
    trace = failure_trace(rec, folder)
    if trace is None:
        return
    rec["failure_trace"] = trace
    result = rec.get("result") or {}
    if (trace["stderr_bytes"] == 0 and result.get("error_class") in
            ("WORKER_NONZERO_EXIT", "WORKER_EXITED_WITHOUT_RESULT")):
        reason = ("运行进程异常退出" if trace["exit_code"] else "未取得有效运行结果")
        where = f"最后上报阶段为{trace['stage']}。" if trace["stage"] else "未上报运行阶段。"
        logs = "标准输出和错误日志均为空" if trace["stdout_bytes"] == 0 else "错误日志为空"
        result["reason"] = f"{reason}（退出码 {trace['exit_code']}）。{where}{logs}，无法确认根因。未采纳部分结果。"


def run_folder(root, rid):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,120}", rid):
        raise ValueError("运行编号异常")
    folder = Path(root) / rid
    if folder.resolve() != Path(root).resolve() / rid:
        raise ValueError("运行路径异常")
    return folder


def annotate_report(snap, folder, registry):
    """Decorate the report response, never rewrite a historical artifact."""
    if snap.get("kind") != "prescreen" or snap.get("runId") != folder.name:
        return
    if snap.get("status") in ("failed", "cancelled", "interrupted", "timeout"):
        from .dual_track import verified_events
        rec = dict(snap, result=dict(snap))
        rec.pop("exploration_trial", None)
        try:
            matches = [e for e in verified_events(registry)
                       if e.get("kind") == "exploration_trial" and e.get("run_id") == folder.name]
            if len(matches) == 1:
                rec["exploration_trial"] = matches[0]
        except (ValueError, TypeError, KeyError, OSError):
            pass  # A missing or invalid chain does not establish a budget debit.
        trace_failure(rec, folder)
        trace = rec["failure_trace"]
        saved = snap.get("failure_trace")
        if isinstance(saved, dict):
            for key in ("stage", "stdout_bytes", "stderr_bytes"):
                trace[key] = saved.get(key, trace[key])
        snap["failure_trace"] = trace
        if not saved and rec["result"].get("reason"):
            snap["reason"] = rec["result"]["reason"]
    feedback = snap.get("branch_feedback")
    if isinstance(feedback, dict) and isinstance(feedback.get("paired"), dict):
        from .branch_feedback import assess
        from .research_campaign import classify
        try:
            feedback["assessment"] = assess(feedback["paired"], feedback.get("rows", []), snap.get("status"))
            category, action = classify(snap)
            snap["research_action"] = dict(category=category, action=action)
        except (TypeError, KeyError, ValueError, AttributeError):
            feedback.pop("assessment", None)
