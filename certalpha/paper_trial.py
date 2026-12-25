"""Web-only routing for approved paper plans and separate historical simulations.

The UI can ask to execute the exact approved step, or the user can explicitly
request an independent simulation. The latter has its own receipts and never
calls a mining, candidate promotion or certification endpoint.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from .chat_progress import public_text, public_url
from .chat_workflow import canonical_command, digest, file_hash, now

_EXECUTE = {
    "执行当前已批准计划", "执行当前已批准计划。",
    "执行当前已批准计划，严格按步骤和冻结参数推进。",
    "继续当前已批准计划中的未完成步骤，不重复任何已尝试步骤。",
}
_TRIAL = re.compile(r"(?:请)?(?:按(?:当前|原|已批准的?)计划)?(?P<verb>查看|读回|重试|进行|执行|运行|做一次)?独立历史试算[。！!]?")
_ROOT = Path(__file__).resolve().parent.parent
_MILESTONES = (
    ("data", "已核对逐日成分和行情，正在按原公式计算并检查前视。"),
    ("signal", "信号检查完成，正在按原方向和费用模拟成交。"),
    ("ledger", "资金和年度收益已对账，正在核对收益标签及保存回执。"),
)


def _stopped(chat):
    return bool(chat.cancel_check and chat.cancel_check())


def _approval(snapshot):
    plan = snapshot.get("plan") or {}
    approval = snapshot.get("approval") or {}
    steps = snapshot.get("steps") or []
    if (snapshot.get("stage") != "implement" or approval.get("by") != "local_user"
            or approval.get("version") != snapshot["version"]
            or digest(plan) != snapshot.get("plan_hash") or approval.get("plan_hash") != digest(plan)
            or len(steps) != 1 or len(plan.get("steps", [])) != 1):
        raise ValueError("请先在网页批准一份单步预筛计划。")
    command = plan["steps"][0]["command"]
    if (steps[0]["command"] != command or command.get("action") != "mine_factor"
            or command.get("mode") != "prescreen" or canonical_command(command) != command):
        raise ValueError("冻结参数与当前步骤不一致或不是单项预筛。")
    return steps[0], command


def route(chat, text, attachments):
    text = text.strip()
    trial = _TRIAL.fullmatch(text)
    if (not trial and text not in _EXECUTE) or chat.workflow is None:
        return None
    if (chat._pit_as_of is not None or getattr(chat, "strategy_task", None) or attachments
            or getattr(chat, "main_operation", "research") == "revise"):
        return "本轮不适用独立历史试算。" if trial else None
    if not getattr(chat.tools, "paper_context_required", False):
        return "请从论文对话中使用已批准的计划进行独立历史试算。" if trial else None
    state = chat.workflow.snapshot()
    if not trial:
        plan_steps = (state.get("plan") or {}).get("steps", [])
        if len(plan_steps) != 1 or plan_steps[0].get("command", {}).get("action") != "mine_factor":
            return None
    chat.reply_source = "CertAlpha · 独立历史试算" if trial else "CertAlpha · 计划执行"
    if _stopped(chat):
        return "(已中断，未执行本次请求。)"
    try:
        step, cmd = _approval(state)
    except (ValueError, TypeError, KeyError):
        return "当前没有参数一致、经用户批准的单步预筛计划，未执行。"
    if not trial:
        if step["status"] != "pending":
            return "该步骤已尝试，未重复执行。请查看计划中的原始回执。"
        if (_directory(chat, state) / "request.json").exists():
            return ("此计划已有独立历史试算记录，未另行发起开发期预筛。"
                    "发送 **查看独立历史试算** 可读回最近回执。")
        chat._step_tools = chat._available_tools()
        if chat._step_tools.plan_step != (state["task_id"], state["version"], state["plan_hash"], step["index"]):
            return "计划或权限有变化，未执行。"
        # The normal dispatcher reserves the step, enforces paper/data gates
        # and checks the native receipt. Text alone cannot grant an approval.
        result = chat._exec(cmd).removeprefix("__REPLY__")
        if "缺少本地核验的论文—标的—数据绑定" in result and cmd["universe"] == "hs300" and cmd["data_source"] == "csmar":
            result += ("\n\n本次未运行论文预筛。如需只检验网页生成的表达式，发送 **独立历史试算**。"
                       "将沿用已批准的股票池、时期、方向和费用，保留论文出处，结果仅供历史分析。")
        return result
    if (step["status"] != "pending" and not (
            step["status"] == "failed" and (step.get("execution_receipt") or {}).get("execution_status") == "not_executed"
            and "缺少本地核验的论文—标的—数据绑定" in step.get("result", ""))):
        return "该步骤正在执行、已执行或状态未明，未重复试算。"
    if cmd.get("universe") != "hs300" or cmd.get("data_source") != "csmar" or "trading_design" not in cmd:
        return "独立历史试算需要已冻结的沪深300、CSMAR 与交易设计，未替换原计划的任何参数。"
    sources = [s for s in chat.tools.active_sources() if s.get("source_type") == "paper" and s.get("last_read")]
    if (len(sources) != 1 or not sources[0].get("pdf_verified") or sources[0].get("library_status") == "RECYCLED"
            or not re.fullmatch(r"[a-f0-9]{64}", str(sources[0].get("pdf_sha256") or ""))
            or sources[0].get("paper_id") != "pdf:" + sources[0]["pdf_sha256"]):
        return "未找到最近阅读且通过原件校验的唯一论文，未执行试算。"
    source = sources[0]
    chat._emit_sources(sources)
    request = dict(scope="independent_history", task_id=state["task_id"], version=state["version"],
                   plan_hash=state["plan_hash"], plan=state["plan"], command=cmd, approval=state["approval"],
                   sources=[dict(paper_id=source["paper_id"], title=public_text(source["title"]), n=source["n"],
                                 url=public_url(source["url"]), published=public_text(source.get("published")),
                                 page_store_sha256=source.get("page_store_sha256"))])
    started = time.monotonic()
    view = trial["verb"] in ("查看", "读回")
    chat._emit(dict(type="tool_start", action="paper_trial",
                    detail="核对原计划、回执和成交账本" if view else "核对原件、计划和沪深300逐日成分"))
    try:
        with chat.workflow.lock:
            chat.workflow._check_storage()
            if chat.workflow.state != state or _stopped(chat):
                raise ValueError("计划已变化或用户已中断，未执行本次试算。")
            directory = _directory(chat, state)
        report, reused, folder = _once(request, directory, chat, retry=trial["verb"] == "重试", view=view)
        ok = report["status"] == "computed"
        if ok and view:
            examples = _review_journal(folder, request, report)
            report = dict(report, quality_examples=examples)
        message = render(request, report)
        if ok:
            try:
                _save_markdown(folder, message)
            except OSError:
                message += "\n\n未保存 Markdown 副本，原始试算回执保留。可从本条回答导出。"
        if reused:
            checked = "已核对成交账本及逐日记录。" if ok and view else ""
            message += "\n\n" + checked + "已读取本计划的历史回执，没有重复计算。"
    except (OSError, EOFError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        ok = False
        reason = "无法读取或保存本次试算文件。" if isinstance(exc, OSError) else public_text(str(exc), 260)
        message = ("未能读回历史试算。 " if view else "独立历史试算未完成。 ") + reason
    chat._emit(dict(type="tool", action="paper_trial", ok=ok, dur_ms=int(1000*(time.monotonic()-started)),
                    preview="独立历史试算已完成，仅供描述分析。" if ok else message[:210]))
    return message


def _directory(chat, state):
    # Version is scoped to this task. Retain the full digest in both
    # receipts without exhausting Windows' path length on nested roots.
    return chat.workflow.task_dir / "independent_history" / f"v{state['version']}"


def _write(path, body):
    with path.open("x", encoding="utf8") as stream:
        json.dump(body, stream, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _save_markdown(folder, message):
    """Retain the exact public answer. Never replace an earlier rendering or a user's edits."""
    body = message.encode("utf8")
    path = folder / ("report-" + hashlib.sha256(body).hexdigest()[:12] + ".md")
    try:
        with path.open("xb") as stream:
            stream.write(body)
    except FileExistsError:
        if path.read_bytes() != body:
            raise


def _quality_examples(problems):
    from .paper_first import _safe
    notes = []
    for problem in problems:
        for item in problem.get("examples", []):
            date = item.get("observed_date") or item.get("date")
            code = item.get("instrument") or item.get("code")
            reason = _safe(item.get("reason") or problem["reason"], 95)
            text = f"{_safe(date, 10)} 的 {_safe(code, 12)}，{reason}。"
            if text not in notes:
                notes.append(text)
            if len(notes) >= 3:
                return notes
    return notes


def _review_journal(folder, request, report):
    """Validate the saved tables against their own entries. No pricing data or new simulation."""
    from .trade_journal import validate_journal
    with gzip.open(folder / "journal.json.gz", "rt", encoding="utf8") as stream:
        evidence = json.load(stream)
    if (evidence.get("schema") != "independent-history/v1" or not report.get("evaluation_only")
            or evidence.get("request_sha256") != digest(request) or evidence.get("evaluation_only") is not True
            or evidence.get("eligible_for_candidate_selection") is not False):
        raise ValueError("成交账本与回执的身份或用途不一致。")
    journal = evidence["journal"]
    validate_journal(journal)
    metrics = report["metrics"]
    if (journal["complete"] is not True or len(journal["dates"]) + 1 != report["data"]["days"]
            or journal["initial_date"] != metrics["base"] or journal["dates"][-1] != metrics["end"]
            or len(journal["trades"]) != metrics["fills"]
            or abs(journal["daily"][-1]["equity_cents"] / journal["initial_cash_cents"] - 1 - metrics["net"]) > 1e-10):
        raise ValueError("成交账本与原始回执的期间、成交笔数或收益不一致。")
    return _quality_examples(evidence["execution_data_quality"]["problems"])


def _once(request, folder, chat, *, retry=False, view=False):
    """A fresh run requires an explicit retry of a completed, unevaluated attempt."""
    root = folder
    key = digest(request)
    attempt = 1
    while True:
        result_path, claim = folder / "result.json", folder / "request.json"
        if not claim.exists():
            if view:
                raise ValueError("当前计划没有可读的独立历史试算回执，未发起计算。")
            if retry and attempt == 1:
                raise ValueError("本计划没有可重试的失败记录。")
            folder.mkdir(exist_ok=True, parents=True)
            try:
                _write(claim, dict(request=request, request_sha256=key, started_at=now(), attempt=attempt))
            except FileExistsError:
                raise ValueError("同一计划已有请求正在处理，本次未重复执行。") from None
            break
        if not result_path.is_file():
            raise ValueError("计划已提交且没有完整回执，请检查进行中的任务，未自动重试。") from None
        record = json.loads(result_path.read_bytes())
        original = json.loads(claim.read_bytes())
        if (record.get("request_sha256") != key or original.get("request_sha256") != key
                or digest(original["request"]) != key
                or record.get("report_sha256") != digest(record["report"])):
            raise ValueError("独立试算回执与本次参数或文件指纹不符。")
        if record["report"].get("status") == "computed":
            if file_hash(folder / "journal.json.gz") != record["report"]["journal_sha256"]:
                raise ValueError("历史试算成交账本指纹已变化。")
            return record["report"], True, folder
        if record["report"].get("status") != "not_evaluated" or "metrics" in record["report"]:
            raise ValueError("回执状态不明确，未重复执行。")
        attempt += 1
        next_folder = root / f"r{attempt}"
        if not retry and not next_folder.exists():
            return record["report"], True, folder
        folder = next_folder
    if chat.on_draft:
        d = request["command"]
        chat.on_draft(f"独立历史试算 · 沪深300（000300）\n{d['start_date']} 至 {d['end_date']}　{d['expression']}\n"
                      "正在读取 CSMAR 逐日成分、行情和公司行动，按已批准的交易设计计算。")
    report = _launch(request, folder, chat)
    _write(result_path, dict(request_sha256=key, finished_at=now(), report=report, report_sha256=digest(report)))
    return report, False, folder


def _launch(request, folder, chat):
    """Run an isolated local data worker. The browser never supplies a shell command or paths."""
    interpreter = _ROOT / ".venv" / "Scripts" / "python.exe"
    cmd = [str(interpreter) if interpreter.is_file() else sys.executable,
           "-B", "-X", "utf8", "-m", "certalpha.paper_trial_engine", str(folder)]
    deadline = time.monotonic() + min(600, int(request["command"]["timeout_s"]))
    progress = iter(_MILESTONES)
    milestone = next(progress)
    with (folder / "worker.log").open("xb") as log, subprocess.Popen(
            cmd, cwd=_ROOT, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
        while proc.poll() is None:
            with chat.workflow.lock:
                state = chat.workflow.state
                changed = (state["approval"] != request["approval"] or state["task_id"] != request["task_id"]
                           or state["stage"] != "implement" or chat.workflow.write_failed)
            if changed or _stopped(chat) or time.monotonic() > deadline:
                proc.kill()
                proc.wait()
                return dict(status="not_evaluated", reason="授权变化、用户中断或超过运行时限，未使用部分结果。")
            if milestone and (folder / (milestone[0] + ".ok")).is_file():
                if chat.on_draft:
                    chat.on_draft("\n\n" + milestone[1])
                milestone = next(progress, None)
            try:
                proc.wait(timeout=0.4)
            except subprocess.TimeoutExpired:
                continue
        if proc.returncode:
            return dict(status="not_evaluated", reason=f"历史计算进程异常退出（{proc.returncode}），未读取中间结果。")
    envelope = json.loads((folder / "worker.json").read_bytes())
    if envelope["request_sha256"] != digest(request):
        raise ValueError("独立试算请求身份已变化。")
    report = envelope["report"]
    if report.get("status") == "computed" and report["journal_sha256"] != file_hash(folder / "journal.json.gz"):
        raise ValueError("试算成交账本指纹不符。")
    return report


def _gaps(report):
    from .paper_first import _safe
    for item in report["gaps"]:
        if item.startswith("论文预筛仍受限。") and "缺少本地核验的论文—标的—数据绑定" in item:
            item = "尚未核实原文、研究标的和所用数据之间的对应关系，论文预筛仍受限。"
        elif item.startswith("执行数据质量提示"):
            item = item.replace("production_anomalies", "生产数据异常")
        yield "- " + _safe(item, 300)
        if item.startswith("执行数据质量提示"):
            for example in report.get("quality_examples", []):
                yield "  - " + _safe(example, 160)


def render(request, report):
    from .paper_first import _safe
    cmd, source = request["command"], request["sources"][0]
    lines = [f"## { _safe(cmd['name']) } · 沪深300独立历史试算"]
    if report["status"] != "computed":
        reason = report.get("reason") or "无可用回执"
        if "multiple same-day distributions" in reason:
            reason = "同一证券同日有多条分配记录，需核对权益基数。" + reason.partition(": ")[2]
        return "\n\n".join([*lines, "本次未得到完整的试算结果，未写入预筛或确认记录。",
                             "**待核验**　" + _safe(reason, 300)])
    design = cmd["trading_design"]
    selection = design["selection"]
    data = report["data"]
    m = report["metrics"]
    def pct(value):
        return f"{value:.2%}" if value is not None else "未取得"
    def number(value, n=3):
        return f"{value:.{n}f}" if value is not None else "未取得"
    lines.extend([
        f"**扣费后累计收益 {pct(m['net'])}**，同期沪深300价格指数收益 {pct(m['benchmark'])}。"
        + (f"两者相差 {100*m['excess']:+.2f} 个百分点。" if m["excess"] is not None else ""),
        "**网页提出的经济假设**　" + _safe(cmd["hypothesis"], 200),
        f"`{cmd['expression']}`　{'高分' if cmd['direction'] == 1 else '低分'}优先。"
        f"行情价格采用 CSMAR 总回报复权。按当日成分等权选取前 {selection['top_n']} 只，信号每 {design['signal_update_days']} 日更新，"
        f"每 {design['rebalance_days']} 个交易日调仓，最早次日开盘执行。"
        f"平滑窗口 {design['smoothing']['window']} 日。",
        f"申请区间 {cmd['start_date']} 至 {cmd['end_date']}。实际行情 {data['start']} 至 {data['end']}，"
        f"共 {data['days']} 个交易日。初始资金 {m['capital']:,.0f} 元。组合与基准从 {m['base']} "
        f"同步计量至 {m['end']}。组合预热 {data['signal_window']['warmup_days']} 日，"
        f"首个可用信号日 {data['signal_window']['evaluation_start']}。",
        "| 组合指标 | 结果 |\n|---|---:|\n"
        f"| 费前累计收益 | {pct(m['gross'])} |\n| 扣费后年化收益 | {pct(m['annualized'])} |\n"
        f"| 最大回撤幅度 | {pct(m['drawdown'])} |\n| 年化波动率 | {pct(m['volatility'])} |\n"
        f"| 夏普比率 | {number(m['sharpe'])} |\n| 年化双边换手 | {number(m['turnover'], 2)} 倍 |\n"
        f"| 成交笔数 | {m['fills']} |\n| 买入受阻 / 卖出受阻 | {m['blocked_buys']} / {m['blocked_sells']} |",
        "| 年份 | 组合净收益 | 沪深300 | 差值（百分点） |\n|---|---:|---:|---:|\n" +
        "\n".join(f"| {r['year']} | {pct(r['net'])} | {pct(r['index'])} | {number(r['difference'], 2)} |"
                  for r in report["years"]),
    ])
    full_years = [row for row in report["years"] if row["difference"] is not None]
    if len(full_years) >= 2:
        ahead = sum(row["difference"] > 0 for row in full_years)
        lines.append(f"在表中 {len(full_years)} 个有基准对照的年份里，组合有 {ahead} 年跑赢指数。"
                     "各年差值按未四舍五入的收益计算。")
    if ic := report.get("signal") or report.get("observed_signal"):
        lines.append(f"**{design['label_horizon_days']} 日收益诊断（有效配对）**　RankIC {number(ic['rankic'], 5)}，"
                     f"未年化 ICIR {number(ic['icir'], 4)}，信号覆盖率 {pct(ic['coverage'])}，有效交易日 {ic['days']}。"
                     f"有效配对 {ic['pairs']:,} / {ic['total']:,} 个到期股票日。"
                     "按信号日成分统计，重叠标签的分层均值不能直接当作组合收益。")
        if len(ic["groups"]) == 5:
            rising = all(a < b for a, b in zip(ic["groups"], ic["groups"][1:]))
            lines.append(f"按选股得分从低到高分五组，{ic['group_days']} 日的各组平均收益依次为 "
                         + "、".join(f"{r:.4%}" for r in ic["groups"]) +
                         f"。高分组减低分组为 {100*(ic['groups'][-1]-ic['groups'][0]):+.4f} 个百分点，未扣费。"
                         + ("五组均值逐级上升。" if rising else "五组均值没有逐级上升。"))
    costs = m["costs"]
    action_note = ""
    if proof := data.get("reconciliation"):
        from .paper_trial_actions import _URL
        action_note = (f"依据[民生银行 2018-038 实施公告]({_URL}#page=2)，"
                       "600016 在 2018-07-05 的派现与转增按同一登记基数核对，保留两条原始记录。"
                       f"公告指纹 `{proof['source_sha256'][:12]}`。")
    title = _safe(source["title"])
    link = public_url(source.get("url", "")).replace("(", "%28").replace(")", "%29")
    if link and not re.search(r'[\s<>\\\[\]]', link):
        title = f"[{title}]({link})"
    lines.extend([
        f"**费用**　按 `{design['cost_assumption_ref']}` 记账。"
        f"{_safe(request['plan'].get('scope', {}).get('组合费用', ''))}。占初始资金的比例分别为"
        f"佣金 {pct(costs['commission'])}、卖出印花税 {pct(costs['stamp_tax'])}、价差 {pct(costs['spread_cost'])}、"
        f"滑点 {pct(costs['slippage_cost'])}、冲击 {pct(costs['impact_cost'])}。",
        f"**数据与出处**　CSMAR，沪深300（000300）逐日成分 {data['pit_source']}，指数按收盘价计算。"
        f"论文线索《{title}》{_safe(source.get('published'), 10)}。"
        f"原件指纹 `{source['paper_id'][4:16]}`。执行计划 `{request['plan_hash'][:12]}`，"
        f"面板 `{report['panel_sha256'][:12]}`，代码 `{report['code_sha256'][:12]}`，"
        f"成交账本 `{report['journal_sha256'][:12]}`。"
        f"描述性分析使用 `{report['research_scope']}`，波动率与夏普按每年 252 个交易日、无风险利率 0 计算。"
        + action_note,
        "### 待核验与限制",
        "\n".join(_gaps(report)),
    ])
    return "\n\n".join(lines)
