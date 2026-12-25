"""Predeclared development-only limits for standalone automatic search."""
POLICY = dict(version="branch-stop/v1", failures=3, windows=4, discards=5, insufficient=3)
LABELS = {
    "failed_streak": "连续 3 轮提案或执行失败，先排查运行环境及提案约束",
    "insufficient_streak": "连续 3 轮缺少可比证据，先检查样本和成交覆盖",
    "window_streak": "连续 4 轮仅调整窗口且均被淘汰，暂停局部调参",
    "discard_streak": "连续 5 轮有效候选均被淘汰，需重新提出假设",
    "budget_exhausted": "已用完本分支预算",
}


def stop_reason(history, budget, adaptive):
    if len(history) >= budget:
        return "budget_exhausted"
    if not adaptive:
        return None

    def streak(key, status, window=False):
        n = POLICY[key]
        return len(history) >= n and all(
            row["status"] == status and (not window or row.get("edit", "").startswith("window="))
            for row in history[-n:])

    if streak("failures", "failed"):
        return "failed_streak"
    if streak("insufficient", "insufficient"):
        return "insufficient_streak"
    if streak("windows", "discard", True):
        return "window_streak"
    if streak("discards", "discard"):
        return "discard_streak"
    return None


def replay_stops(events, protocol, rows):
    """Reconstruct the first stopping point. No audit outcomes enter the rule."""
    tasks = protocol["tasks"]
    limit = protocol["budget"]
    if (protocol["stop_policy"] != POLICY or list(protocol["arms"]) != ["E"]
            or any(not t.endswith("-E") for t in tasks)
            or len(set(tasks)) != len(tasks) or len(rows) != len(tasks)):
        raise ValueError("invalid adaptive search protocol")
    history = {t: [] for t in tasks}
    choices = {t: t+"/0" for t in tasks}
    attempts, proposals, selected = {}, {}, {}
    counts = {t: 0 for t in tasks}
    for event in events:
        kind, payload = event["kind"], event["payload"]
        if kind not in ("ATTEMPT", "PROPOSAL", "RESULT", "SELECTION"):
            continue
        cid = payload["candidate_id"]
        task, index = cid.rsplit("/", 1)
        if task not in history or task in selected:
            raise ValueError("unknown or already closed branch")
        past = history[task]
        reason = stop_reason(past, limit, True)
        if kind == "SELECTION":
            if (not reason or payload.get("stop") != reason or payload.get("task") != task
                    or cid != choices[task] or payload["spent"] != len(past)
                    or payload["model_requests"] != counts[task]
                    or payload["formula"] != proposals[cid]["formula"]):
                raise ValueError("premature or inconsistent branch selection")
            selected[task] = payload
        elif index == "0":
            if kind == "ATTEMPT" or past:
                raise ValueError("invalid baseline")
            if kind == "PROPOSAL":
                proposals[cid] = payload
        elif reason or index != str(len(past)+1):
            raise ValueError("attempt outside branch policy")
        elif kind == "ATTEMPT":
            if cid in attempts:
                raise ValueError("repeated attempt")
            attempts[cid] = payload
            counts[task] += int(payload["model_request"])
        elif kind == "PROPOSAL":
            if cid not in attempts:
                raise ValueError("missing attempt")
            proposals[cid] = payload
        else:
            if payload["status"] == "FAILED":
                status = "failed"
            elif payload["status"] == "EVALUATED":
                status = payload["decision"]["status"]
                if status not in ("keep", "discard", "insufficient"):
                    raise ValueError("invalid evaluation decision")
            else:
                raise ValueError("invalid result")
            past.append(dict(status=status, edit=proposals[cid].get("edit", "")))
            if status == "keep":
                choices[task] = cid
    if set(selected) != set(tasks) or {r["task"] for r in rows} != set(tasks):
        raise ValueError("missing branch selection")
    for row in rows:
        task = row["task"]
        s = selected[task]
        if (any(row[k] != s[k] for k in ("spent", "model_requests", "stop", "candidate_id", "formula"))
                or row["kept"] != sum(r["status"] == "keep" for r in history[task])
                or row["failed"] != sum(r["status"] == "failed" for r in history[task])):
            raise ValueError("inconsistent branch summary")
    return {t: len(past) for t, past in history.items()}
