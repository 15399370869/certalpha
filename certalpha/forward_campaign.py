"""Write-once prospective signal and matured-outcome ledger for a frozen roster."""
from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from zoneinfo import ZoneInfo

from .evaluation_protocol import content_hash


class ForwardCampaignError(RuntimeError):
    pass


def _bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _write_new(path: Path, value, *, readonly=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    with os.fdopen(fd, "wb") as stream:
        stream.write(_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())
    if readonly:
        os.chmod(path, stat.S_IREAD)


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _day(value: str) -> date:
    try:
        out = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ForwardCampaignError(f"非法日期: {value!r}") from exc
    return out


def _manifest(repo: Path) -> dict:
    names = (
        "certalpha/orchestrator.py", "certalpha/pit_data.py",
        "certalpha/portfolio_execution.py", "certalpha/execution_core.py",
        "certalpha/execution_schema.py", "certalpha/statistical_validation.py",
        "certalpha/forward_campaign.py",
        "certalpha/research_intake.py", "certalpha/knowledge_model.py",
        "certalpha/csmar_loader.py", "certalpha/factor_search/static_checks.py",
        "profiles/pku_certalpha/evaluation_protocol_registry_v1.json",
        "docs/evidence/corporate_action_rounding_v1/policy_registry.json",
    )
    files = {name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
             for name in names}
    return {"files": files, "sha256": content_hash(files)}


def freeze(directory, roster_path, *, start_date: str, end_date: str):
    """Register a future-only tracker from an already frozen candidate roster."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    roster_file = Path(roster_path)
    roster = _read(roster_file)
    roster_body = {k: v for k, v in roster.items() if k != "sha256"}
    if roster.get("sha256") != content_hash(roster_body):
        raise ForwardCampaignError("来源候选清单哈希不匹配")
    if roster.get('research_intake_version') == 1:
        from .research_intake import validate_roster
        validate_roster(roster)
    start, end = _day(start_date), _day(end_date)
    today = datetime.now(timezone.utc).astimezone(ZoneInfo("Asia/Shanghai")).date()
    if start <= today or end < start:
        raise ForwardCampaignError("前向起点必须晚于登记日，终点不得早于起点")
    repo = Path(__file__).resolve().parents[1]
    body = {
        "schema": "certalpha.forward-campaign-contract/v1",
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_roster_path": str(roster_file),
        "source_roster_sha256": roster["sha256"],
        "campaign_id": roster["campaign_id"] + "-forward",
        "candidate_ids": roster["candidate_ids"],
        "candidates": roster["candidates"],
        "trial_budget": len(roster["candidate_ids"]),
        "data_source": "CSMAR",
        "universe": roster["universe"],
        "protocol_ref": roster["protocol_ref"],
        "protocol_hash": roster["protocol_hash"],
        "cost_hash": roster["cost_hash"],
        "label": roster["label"],
        "acceptance": roster.get("acceptance"),
        "research_intake_version": roster.get("research_intake_version"),
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "signal_timing": "after_close",
        "entry_time": "t+1_open under frozen portfolio protocol",
        "holding_period_trading_days": 5,
        "code_manifest": _manifest(repo),
        "recording_rule": (
            "save all frozen candidate signal maps before their labels mature; append-only; "
            "no direction flip, replacement, deletion or result-dependent threshold change"
        ),
        "outcome_rule": (
            "save raw IC, reconciled net strategy daily return and failures when observable; "
            "historical evidence is never merged with prospective evidence"
        ),
        "status": "REGISTERED_WAITING_FOR_FUTURE_CSMAR_DATA",
    }
    contract = {**body, "sha256": content_hash(body)}
    _write_new(root / "contract.json", contract, readonly=True)
    initial = {
        "schema": "certalpha.forward-campaign-status/v1",
        "contract_sha256": contract["sha256"],
        "historical": {"status": "REFERENCED_SEPARATELY", "metrics": None,
                       "source_roster_sha256": roster["sha256"]},
        "prospective": {"status": body["status"], "signals": [],
                        "outcomes": [], "metrics": None},
        "combined_metric": None,
    }
    _write_new(root / "status_at_registration.json", initial)
    return contract


def load_contract(directory):
    contract = _read(Path(directory) / "contract.json")
    body = {k: v for k, v in contract.items() if k != "sha256"}
    if contract.get("schema") != "certalpha.forward-campaign-contract/v1" \
            or contract.get("sha256") != content_hash(body):
        raise ForwardCampaignError("前向合同内容或哈希不匹配")
    return contract


def record_signals(directory, artifact):
    """Record all candidates' same-day scores before any future label is read."""
    root = Path(directory)
    contract = load_contract(root)
    if contract['code_manifest'] != _manifest(Path(__file__).resolve().parents[1]):
        raise ForwardCampaignError('冻结代码发生变化；必须使用匹配的冻结执行版本')
    payload = _read(Path(artifact))
    now = datetime.now(timezone.utc)
    local = now.astimezone(ZoneInfo("Asia/Shanghai"))
    signal_day = _day(payload.get("signal_date"))
    data_max = _day(payload.get("data_max_date"))
    if signal_day != local.date() or local.hour < 15:
        raise ForwardCampaignError("只接受上海时区当日 15:00 后生成的信号")
    if not (_day(contract["start_date"]) <= signal_day <= _day(contract["end_date"])):
        raise ForwardCampaignError("信号日不在冻结前向窗口")
    if data_max > signal_day:
        raise ForwardCampaignError("数据最大日期晚于信号日")
    candidates = payload.get("candidates")
    if not isinstance(candidates, dict) or set(candidates) != set(contract["candidate_ids"]):
        raise ForwardCampaignError("信号候选集合与冻结清单不一致")
    for ident, signals in candidates.items():
        if not isinstance(signals, dict) or not signals:
            raise ForwardCampaignError(f"{ident} 信号表为空")
        if any(not isinstance(k, str) or type(v) not in (int, float)
               or not math.isfinite(v) for k, v in signals.items()):
            raise ForwardCampaignError(f"{ident} 信号含非法证券代码或非有限值")
    record = {
        "schema": "certalpha.forward-signals/v1",
        "contract_sha256": contract["sha256"],
        "recorded_at_utc": now.isoformat(),
        "signal_date": signal_day.isoformat(),
        "declared_data_max_date": data_max.isoformat(),
        "candidate_ids": contract["candidate_ids"],
        "candidates": candidates,
        "status": "RECORDED_BEFORE_LABEL_MATURITY",
    }
    record["sha256"] = content_hash(record)
    _write_new(root / "signals" / f"{signal_day.isoformat()}.json", record, readonly=True)
    return record


def record_outcomes(directory, artifact):
    """Append matured raw outcomes while preserving failed candidates."""
    root = Path(directory)
    contract = load_contract(root)
    payload = _read(Path(artifact))
    signal_day = _day(payload.get("signal_date"))
    signal_file = root / "signals" / f"{signal_day.isoformat()}.json"
    if not signal_file.is_file():
        raise ForwardCampaignError("没有先验信号记录，禁止补写结果")
    signal = _read(signal_file)
    if signal.get("contract_sha256") != contract["sha256"]:
        raise ForwardCampaignError("信号记录未绑定当前合同")
    if signal.get('sha256') != content_hash({k:v for k,v in signal.items() if k!='sha256'}):
        raise ForwardCampaignError('信号记录哈希不匹配')
    # Calendar days are only a conservative earliest bound. Outcome records
    # remain UNVERIFIED until exchange-session maturity is independently checked.
    exit_day=_day(payload.get('label_exit_date'))
    today=datetime.now(timezone.utc).astimezone(ZoneInfo('Asia/Shanghai')).date()
    if (exit_day-signal_day).days < contract['holding_period_trading_days'] or exit_day>=today:
        raise ForwardCampaignError('标签尚未成熟或退出日期无法核验')
    outcomes = payload.get("candidates")
    if not isinstance(outcomes, dict) or set(outcomes) != set(contract["candidate_ids"]):
        raise ForwardCampaignError("结果候选集合与冻结清单不一致")
    required = {"status", "raw_ic", "net_strategy_return", "failure_reason"}
    for ident, row in outcomes.items():
        if not isinstance(row, dict) or not required <= set(row):
            raise ForwardCampaignError(f"{ident} 结果字段不完整")
        if row["status"] not in ("computed", "failed"):
            raise ForwardCampaignError(f"{ident} 非法状态")
        if row["status"] == "failed" and not row["failure_reason"]:
            raise ForwardCampaignError(f"{ident} 失败记录缺原因")
        if row['status']=='computed' and any(type(row[k]) not in (int,float) or not math.isfinite(row[k]) for k in ('raw_ic','net_strategy_return')):
            raise ForwardCampaignError(f'{ident} 结果缺失或非有限值')
    record = {
        "schema": "certalpha.forward-outcomes/v1",
        "contract_sha256": contract["sha256"],
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "signal_date": signal_day.isoformat(),
        "candidate_ids": contract["candidate_ids"],
        "candidates": outcomes,
        "status": "UNVERIFIED_PROSPECTIVE_OBSERVATIONS",
        "label_exit_date": exit_day.isoformat(),
        "exchange_calendar_maturity_verified": False,
    }
    record["sha256"] = content_hash(record)
    _write_new(root / "outcomes" / f"{signal_day.isoformat()}.json", record, readonly=True)
    return record


def status(directory):
    root = Path(directory)
    contract = load_contract(root)
    signals = sorted(p.stem for p in (root / "signals").glob("*.json"))
    outcomes = sorted(p.stem for p in (root / "outcomes").glob("*.json"))
    if not set(outcomes) <= set(signals):
        raise ForwardCampaignError("存在无先验信号的结果记录")
    return {
        "schema": "certalpha.forward-campaign-status/v1",
        "contract_sha256": contract["sha256"],
        "historical": {"status": "REFERENCED_SEPARATELY", "metrics": None,
                       "source_roster_sha256": contract["source_roster_sha256"]},
        "prospective": {
            "status": "TRACKING" if signals else contract["status"],
            "signal_dates": signals, "outcome_dates": outcomes,
            "pending_outcomes": sorted(set(signals) - set(outcomes)),
            "metrics": None if not outcomes else "calculate only from prospective outcomes",
        },
        "combined_metric": None,
    }

