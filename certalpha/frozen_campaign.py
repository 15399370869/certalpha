"""Write-once candidate campaign with complete raw evidence and selection tests.

The freeze phase loads only the CSMAR panel identity and validates expressions.
It never evaluates a candidate or a label.  The execute phase refuses any roster
change, saves every candidate including failures, and reports historical and
prospective evidence in separate objects.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .evaluation_protocol import content_hash
from .orchestrator import compile_expression
from .pit_data import get_corporate_actions, get_panel
from .portfolio_execution import (
    REQUIRED_FIELDS, execution_campaign_identity, run_portfolio_execution,
)
from .prescreen import daily_rank_ic
from .spec import FactorSpec
from .statistical_validation import (
    InferencePolicy, block_mean_ci, evaluate_campaign, hac_mean,
)
from .trade_journal import validate_journal


SCHEMA = "certalpha.frozen-candidate-campaign/v1"
DEFAULT_CANDIDATES = (
    {
        "candidate_id": "mom20",
        "expression": "close / delay(close, 20) - 1",
        "direction": 1,
        "hypothesis": "过去 20 个交易日相对强势在短期内可能延续。",
        "economic_rationale": "价格延续候选；这里只登记待检验机制，不把历史结果当作因果证明。",
    },
    {
        "candidate_id": "mom60",
        "expression": "close / delay(close, 60) - 1",
        "direction": 1,
        "hypothesis": "过去 60 个交易日的中期相对强势可能延续。",
        "economic_rationale": "较慢的趋势候选，用于比较同一家族不同窗口；窗口在看结果前固定。",
    },
    {
        "candidate_id": "rev5",
        "expression": "-(close / delay(close, 5) - 1)",
        "direction": 1,
        "hypothesis": "过去 5 个交易日的极端变动可能出现短期反转。",
        "economic_rationale": "短周期反转候选；方向已经写入表达式，运行后不得翻转。",
    },
    {
        "candidate_id": "lowvol20",
        "expression": "-ts_std(close / delay(close, 1) - 1, 20)",
        "direction": 1,
        "hypothesis": "较低的 20 日价格波动可能对应更稳定的后续表现。",
        "economic_rationale": "低波动候选；负号和窗口在候选清单中预先冻结。",
    },
    {
        "candidate_id": "volume_surprise20",
        "expression": "volume / ts_mean(volume, 20) - 1",
        "direction": 1,
        "hypothesis": "相对自身 20 日均值的成交量放大可能携带短期信息。",
        "economic_rationale": "成交量异动候选；仅使用当日收盘后可得成交量。",
    },
    {
        "candidate_id": "price_volume_corr20",
        "expression": "-corr(close / delay(close, 1) - 1, volume / delay(volume, 1) - 1, 20)",
        "direction": 1,
        "hypothesis": "价格与成交量变化的近期相关结构可能包含拥挤或反转信息。",
        "economic_rationale": "价量相关候选；20 日窗口、负方向和输入字段预先固定。",
    },
)


class CampaignError(RuntimeError):
    pass


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _write_new(path: Path, value: Any, *, readonly: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    with os.fdopen(fd, "wb") as stream:
        stream.write(_json_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())
    if readonly:
        os.chmod(path, stat.S_IREAD)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _next_weekday(day: date) -> date:
    nxt = day + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


def _code_hash(repo: Path) -> str:
    h = hashlib.sha256()
    paths = sorted((repo / "certalpha").rglob("*.py"))
    paths += [repo / "profiles" / "pku_certalpha" / "evaluation_protocol_registry_v1.json",
              repo / "docs" / "evidence" / "corporate_action_rounding_v1" / "policy_registry.json"]
    for path in paths:
        if path.is_file():
            h.update(path.relative_to(repo).as_posix().encode("utf-8"))
            h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def _load_inputs(start: str, end: str):
    fields = sorted(REQUIRED_FIELDS | {"limit_status_known"})
    pit = get_panel(fields, universe="hs300", start=start, end=end,
                    asof_rule="after_close", adjustment="csmar_total_return")
    actions = get_corporate_actions(codes=pit.data["close"].columns,
                                    start=start, end=end)
    return pit, actions


def _audit_identity(path: str | os.PathLike[str] | None) -> dict[str, Any]:
    if not path:
        return {"status": "not_provided", "independent_history_proven": False}
    p = Path(path)
    if not p.is_file():
        return {"status": "missing", "path": str(p), "independent_history_proven": False}
    raw = p.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    negative_markers = ("没有任何历史区间", "未参与开发选择", "完整总数未知", "独立证据")
    return {
        "status": "reviewed",
        "path": str(p),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "independent_history_proven": False,
        "decision": "现有历史区间无法证明未参与开发；历史运行仅作工程评价，直接登记前向跟踪。",
        "matched_boundary_markers": [x for x in negative_markers if x in text],
    }


def prepare(output: str | os.PathLike[str], *, start: str, end: str,
            independence_audit: str | os.PathLike[str] | None = None,
            candidates=DEFAULT_CANDIDATES) -> dict[str, Any]:
    """Freeze the complete roster and prospective contract before results."""
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[1]
    pit, actions = _load_inputs(start, end)
    shared = execution_campaign_identity(pit.data)
    candidate_rows = [dict(x) for x in candidates]
    ids = [x["candidate_id"] for x in candidate_rows]
    if not ids or len(ids) != len(set(ids)):
        raise CampaignError("候选清单为空或 candidate_id 重复")
    for item in candidate_rows:
        spec = FactorSpec(item["candidate_id"], item["hypothesis"],
                          item["economic_rationale"], item["expression"])
        compile_expression(spec, pit.data)  # syntax/field validation only; no evaluation
        if item.get("direction") not in (-1, 1):
            raise CampaignError(f"{item['candidate_id']} direction 必须为 ±1")
    audit = _audit_identity(independence_audit)
    frozen_at = datetime.now(timezone.utc)
    code_sha = _code_hash(repo)
    body = {
        "schema": SCHEMA,
        "campaign_id": f"csmar-hs300-{frozen_at.strftime('%Y%m%dT%H%M%SZ')}",
        "frozen_at_utc": frozen_at.isoformat(),
        "freeze_rule": "complete roster, directions, protocol, costs and dates frozen before any candidate result",
        "candidate_ids": ids,
        "candidates": candidate_rows,
        "dates": shared["dates"],
        "protocol_ref": shared["identity"]["protocol_ref"],
        "protocol_hash": shared["identity"]["protocol_hash"],
        "data_hash": shared["identity"]["data_hash"],
        "cost_hash": shared["identity"]["cost_hash"],
        "universe_hash": shared["identity"]["universe_hash"],
        "code_hash": code_sha,
        "data_source": "CSMAR",
        "universe": "hs300",
        "date_start": start,
        "date_end": end,
        "label": "total_return_adjusted_close(t+5)/adjusted_open(t+1)-1",
        "ic_date_basis": "stored on execution date t+1; signal and label originate at prior trading date t",
        "configuration_definition": "one frozen expression and direction equals one configuration; no hidden parameter sweep",
        "candidate_count": len(ids),
        "inference_policy": asdict(InferencePolicy(horizon=5)),
        "corporate_action_registry_sha256": actions["metadata"]["fractional_policy_registry_sha256"],
        "historical_independence_audit": audit,
        "historical_evidence_class": "engineering_historical_not_independent",
    }
    roster = {**body, "sha256": content_hash(body)}
    _write_new(root / "freeze" / "roster.json", roster, readonly=True)

    forward_start = _next_weekday(frozen_at.date())
    forward_body = {
        "schema": "certalpha.prospective-campaign-contract/v1",
        "campaign_id": roster["campaign_id"],
        "roster_sha256": roster["sha256"],
        "candidate_ids": ids,
        "candidates": candidate_rows,
        "trial_budget": len(ids),
        "data_source": "CSMAR",
        "universe": "hs300 point-in-time membership",
        "signal_timing": "after_close",
        "entry_time": "next_open_proxy_under_frozen_execution_protocol",
        "label": body["label"],
        "protocol_hash": body["protocol_hash"],
        "cost_hash": body["cost_hash"],
        "code_hash": code_sha,
        "start_date": forward_start.isoformat(),
        "end_date": (forward_start + timedelta(days=370)).isoformat(),
        "failure_rule": "all candidates retained; no direction flip, candidate replacement or result-dependent threshold change",
        "reporting_rule": "prospective metrics reported separately from historical engineering metrics",
        "status": "REGISTERED_WAITING_FOR_FUTURE_CSMAR_DATA",
    }
    prospective = {**forward_body, "sha256": content_hash(forward_body)}
    _write_new(root / "freeze" / "prospective_contract.json", prospective, readonly=True)
    status = {
        "schema": "certalpha.separate-evidence-status/v1",
        "historical": {"status": "FROZEN_NOT_RUN", "independent": False, "metrics": None},
        "prospective": {"status": prospective["status"], "metrics": None,
                        "observations": [], "contract_sha256": prospective["sha256"]},
        "combined_metric": None,
        "rule": "historical and prospective evidence are never pooled into one number",
    }
    _write_new(root / "evidence_status_before_run.json", status)
    return {"output": str(root), "campaign_id": roster["campaign_id"],
            "roster_sha256": roster["sha256"], "candidate_count": len(ids),
            "frozen_at_utc": roster["frozen_at_utc"],
            "prospective_start": prospective["start_date"]}


def _verify_roster(root: Path) -> dict[str, Any]:
    roster_path = root / "freeze" / "roster.json"
    roster = _read_json(roster_path)
    body = {k: v for k, v in roster.items() if k != "sha256"}
    if roster.get("schema") != SCHEMA or roster.get("sha256") != content_hash(body):
        raise CampaignError("冻结候选清单内容或哈希不匹配")
    if root.joinpath("records").exists() or root.joinpath("campaign_report.json").exists():
        raise CampaignError("活动已经产生结果；禁止覆盖或第二次选择性运行")
    return roster


def _finite_or_none(values) -> list[float | None]:
    out = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = float("nan")
        out.append(number if np.isfinite(number) else None)
    return out


def _write_csv(path: Path, frame: pd.DataFrame) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = frame.to_csv(index=True, index_label="date", lineterminator="\n").encode("utf-8-sig")
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return hashlib.sha256(raw).hexdigest()


def execute(output: str | os.PathLike[str]) -> dict[str, Any]:
    """Execute every frozen candidate and persist every raw series and failure."""
    root = Path(output)
    roster = _verify_roster(root)
    pit, actions = _load_inputs(roster["date_start"], roster["date_end"])
    shared = execution_campaign_identity(pit.data, protocol_ref=roster["protocol_ref"])
    for key in ("protocol_hash", "data_hash", "cost_hash", "universe_hash"):
        if shared["identity"].get(key) != roster[key]:
            raise CampaignError(f"运行输入与冻结清单 {key} 不一致")
    if shared["dates"] != roster["dates"]:
        raise CampaignError("运行日期与冻结日期不一致")
    policy = InferencePolicy(**roster["inference_policy"])
    panel = pit.data
    close, opening = panel["close"], panel["open"]
    eligible = panel["universe_member"].fillna(False).astype(bool)
    fwd = close.shift(-policy.horizon) / opening.shift(-1) - 1.0
    exec_index = pd.DatetimeIndex(roster["dates"])
    records: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    statuses: list[dict[str, Any]] = []
    (root / "records").mkdir(parents=True, exist_ok=False)

    for item in roster["candidates"]:
        ident = item["candidate_id"]
        try:
            spec = FactorSpec(ident, item["hypothesis"], item["economic_rationale"],
                              item["expression"])
            factor = compile_expression(spec, panel)(panel)
            portfolio = run_portfolio_execution(
                factor, panel, corporate_actions=actions["rows"],
                protocol_ref=roster["protocol_ref"])
            journal = portfolio["trade_journal"]
            net = validate_journal(journal)
            signal_ic = daily_rank_ic(factor.where(eligible), fwd).reindex(panel.index[:-1])
            signal_ic.index = panel.index[1:]
            ic = signal_ic.reindex(exec_index)
            if journal.get("dates") != roster["dates"] or len(net) != len(exec_index):
                raise CampaignError("账本日期或净收益长度与冻结清单不一致")
            record = {
                "schema": "certalpha.candidate-raw-record/v1",
                "candidate_id": ident,
                "status": "computed",
                "failure_reason": None,
                "roster_sha256": roster["sha256"],
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                "expression": item["expression"],
                "direction": item["direction"],
                "dates": roster["dates"],
                "ic_series": _finite_or_none(ic.to_numpy()),
                "net_returns": [float(x) for x in np.asarray(net, dtype=float)],
                "journal": journal,
                "portfolio_summary": portfolio["summary"],
                "factor_ic_summary": portfolio["factor_ic"],
                "corporate_action_metadata": actions["metadata"],
            }
            records[ident] = record
            statuses.append({"candidate_id": ident, "status": "computed",
                             "failure_reason": None})
        except Exception as exc:  # every frozen failure is itself evidence
            record = {
                "schema": "certalpha.candidate-raw-record/v1",
                "candidate_id": ident,
                "status": "failed",
                "failure_reason": f"{type(exc).__name__}: {exc}",
                "roster_sha256": roster["sha256"],
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                "expression": item["expression"], "direction": item["direction"],
                "dates": roster["dates"], "ic_series": [], "net_returns": [],
                "journal": None,
            }
            records[ident] = record
            failure = {"candidate_id": ident, "status": "failed",
                       "failure_reason": record["failure_reason"]}
            failures.append(failure)
            statuses.append(failure)
        _write_new(root / "records" / f"{ident}.json", records[ident])

    status_raw = b"".join(_json_bytes(x) for x in statuses)
    failure_raw = b"".join(_json_bytes(x) for x in failures)
    (root / "candidate_status.jsonl").write_bytes(status_raw)
    (root / "failures.jsonl").write_bytes(failure_raw)

    ic_frame = pd.DataFrame(
        {ident: records[ident].get("ic_series", [])
         if len(records[ident].get("ic_series", [])) == len(exec_index)
         else [None] * len(exec_index) for ident in roster["candidate_ids"]},
        index=exec_index)
    net_frame = pd.DataFrame(
        {ident: records[ident].get("net_returns", [])
         if len(records[ident].get("net_returns", [])) == len(exec_index)
         else [np.nan] * len(exec_index) for ident in roster["candidate_ids"]},
        index=exec_index)
    matrix_hashes = {
        "raw_ic.csv": _write_csv(root / "matrices" / "raw_ic.csv", ic_frame),
        "net_strategy_daily_returns.csv": _write_csv(
            root / "matrices" / "net_strategy_daily_returns.csv", net_frame),
        "config_returns.csv": _write_csv(
            root / "matrices" / "config_returns.csv", net_frame),
    }
    matrix_manifest = {
        "schema": "certalpha.same-protocol-config-matrix/v1",
        "roster_sha256": roster["sha256"],
        "candidate_ids": roster["candidate_ids"],
        "dates": roster["dates"],
        "protocol_hash": roster["protocol_hash"],
        "data_hash": roster["data_hash"],
        "cost_hash": roster["cost_hash"],
        "universe_hash": roster["universe_hash"],
        "files": matrix_hashes,
        "missing_candidate_policy": "failed candidates remain as all-missing columns; never dropped",
    }
    matrix_manifest["sha256"] = content_hash(matrix_manifest)
    _write_new(root / "matrices" / "manifest.json", matrix_manifest)

    automatic_tests: dict[str, Any] = {}
    for ident in roster["candidate_ids"]:
        campaign = evaluate_campaign(roster, records, target=ident, policy=policy)
        if records[ident]["status"] == "computed":
            net = records[ident]["net_returns"]
            daily_policy = InferencePolicy(**{**asdict(policy), "horizon": 1})
            individual = {
                "ic_hac": hac_mean(records[ident]["ic_series"],
                                   direction=records[ident]["direction"], policy=policy),
                "net_return_hac": hac_mean(net, direction=1, policy=daily_policy),
                "block_bootstrap": block_mean_ci(net, policy),
            }
        else:
            individual = {"status": "failed", "reason": records[ident]["failure_reason"]}
        automatic_tests[ident] = {"individual": individual, "campaign": campaign}

    all_computed = all(records[x]["status"] == "computed" for x in roster["candidate_ids"])
    report = {
        "schema": "certalpha.frozen-campaign-report/v1",
        "campaign_id": roster["campaign_id"],
        "roster_sha256": roster["sha256"],
        "freeze_time_utc": roster["frozen_at_utc"],
        "first_result_time_utc": min(x["recorded_at_utc"] for x in records.values()),
        "freeze_precedes_all_results": all(
            x["recorded_at_utc"] > roster["frozen_at_utc"] for x in records.values()),
        "candidate_count": len(roster["candidate_ids"]),
        "computed_count": sum(records[x]["status"] == "computed" for x in records),
        "failed_count": len(failures),
        "all_candidates_preserved": bool(set(records) == set(roster["candidate_ids"])),
        "same_protocol_matrix_complete": bool(
            all_computed and np.isfinite(net_frame.to_numpy()).all()),
        "automatic_tests": automatic_tests,
        "historical_evaluation": {
            "evidence_class": "engineering_historical_not_independent",
            "independent": False,
            "date_start": roster["date_start"], "date_end": roster["date_end"],
            "reason": roster["historical_independence_audit"].get("decision",
                "未证明历史区间未参与开发"),
            "metrics": automatic_tests,
        },
        "prospective_evaluation": {
            "status": "REGISTERED_WAITING_FOR_FUTURE_CSMAR_DATA",
            "contract": "freeze/prospective_contract.json",
            "metrics": None,
        },
        "combined_metric": None,
        "formal_independent_confirmation": "not_established",
        "claim_boundary": (
            "FDR、DSR、PBO、Reality Check 与区块 Bootstrap 已按冻结集合自动计算；"
            "这些结果不把参与开发的历史区间变成独立样本，也不证明真实成交。"
        ),
    }
    report["sha256"] = content_hash(report)
    _write_new(root / "campaign_report.json", report)
    separate = {
        "schema": "certalpha.separate-evidence-report/v1",
        "historical": report["historical_evaluation"],
        "prospective": report["prospective_evaluation"],
        "combined_metric": None,
        "prohibition": "不得将历史工程评价和未来前向评价合并成一个绩效数字",
    }
    separate["sha256"] = content_hash(separate)
    _write_new(root / "historical_and_prospective_separate.json", separate)
    return {"output": str(root), "campaign_id": roster["campaign_id"],
            "computed": report["computed_count"], "failed": report["failed_count"],
            "freeze_precedes_all_results": report["freeze_precedes_all_results"],
            "matrix_complete": report["same_protocol_matrix_complete"],
            "formal_independent_confirmation": report["formal_independent_confirmation"],
            "report_sha256": report["sha256"]}


def finalize(output: str | os.PathLike[str]) -> dict[str, Any]:
    """Finish an interrupted report from immutable candidate records.

    This path never reloads CSMAR or recalculates a candidate.  It is allowed
    only when the complete frozen record set and matrix manifest already exist
    and no campaign report has been written.
    """
    root = Path(output)
    roster = _read_json(root / "freeze" / "roster.json")
    body = {k: v for k, v in roster.items() if k != "sha256"}
    if roster.get("schema") != SCHEMA or roster.get("sha256") != content_hash(body):
        raise CampaignError("冻结候选清单内容或哈希不匹配")
    if (root / "campaign_report.json").exists():
        raise CampaignError("最终报告已存在，禁止覆盖")
    record_dir = root / "records"
    expected = {f"{x}.json" for x in roster["candidate_ids"]}
    actual = {p.name for p in record_dir.glob("*.json")}
    if actual != expected:
        raise CampaignError(f"候选记录集合不完整: expected={sorted(expected)} actual={sorted(actual)}")
    records = {ident: _read_json(record_dir / f"{ident}.json")
               for ident in roster["candidate_ids"]}
    for ident, record in records.items():
        if record.get("candidate_id") != ident or record.get("roster_sha256") != roster["sha256"]:
            raise CampaignError(f"{ident} 未绑定冻结清单")

    manifest = _read_json(root / "matrices" / "manifest.json")
    manifest_body = {k: v for k, v in manifest.items() if k != "sha256"}
    if manifest.get("sha256") != content_hash(manifest_body):
        raise CampaignError("配置矩阵清单哈希不匹配")
    for name, expected_hash in manifest["files"].items():
        got = hashlib.sha256((root / "matrices" / name).read_bytes()).hexdigest()
        if got != expected_hash:
            raise CampaignError(f"配置矩阵被修改: {name}")

    policy = InferencePolicy(**roster["inference_policy"])
    automatic_tests: dict[str, Any] = {}
    for ident in roster["candidate_ids"]:
        campaign = evaluate_campaign(roster, records, target=ident, policy=policy)
        record = records[ident]
        if record["status"] == "computed":
            daily_policy = InferencePolicy(**{**asdict(policy), "horizon": 1})
            individual = {
                "ic_hac": hac_mean(record["ic_series"], direction=record["direction"],
                                   policy=policy),
                "net_return_hac": hac_mean(record["net_returns"], direction=1,
                                            policy=daily_policy),
                "block_bootstrap": block_mean_ci(record["net_returns"], policy),
            }
        else:
            individual = {"status": "failed", "reason": record["failure_reason"]}
        automatic_tests[ident] = {"individual": individual, "campaign": campaign}

    failures = [x for x in records.values() if x["status"] != "computed"]
    all_computed = not failures
    first_result = min(x["recorded_at_utc"] for x in records.values())
    report = {
        "schema": "certalpha.frozen-campaign-report/v1",
        "campaign_id": roster["campaign_id"],
        "roster_sha256": roster["sha256"],
        "freeze_time_utc": roster["frozen_at_utc"],
        "first_result_time_utc": first_result,
        "freeze_precedes_all_results": bool(all(
            x["recorded_at_utc"] > roster["frozen_at_utc"] for x in records.values())),
        "candidate_count": len(roster["candidate_ids"]),
        "computed_count": sum(x["status"] == "computed" for x in records.values()),
        "failed_count": len(failures),
        "all_candidates_preserved": bool(set(records) == set(roster["candidate_ids"])),
        "same_protocol_matrix_complete": bool(all_computed),
        "matrix_manifest_sha256": manifest["sha256"],
        "automatic_tests": automatic_tests,
        "historical_evaluation": {
            "evidence_class": "engineering_historical_not_independent",
            "independent": False,
            "date_start": roster["date_start"], "date_end": roster["date_end"],
            "reason": roster["historical_independence_audit"].get(
                "decision", "未证明历史区间未参与开发"),
            "metrics": automatic_tests,
        },
        "prospective_evaluation": {
            "status": "REGISTERED_WAITING_FOR_FUTURE_CSMAR_DATA",
            "contract": "freeze/prospective_contract.json", "metrics": None,
        },
        "combined_metric": None,
        "formal_independent_confirmation": "not_established",
        "finalized_from_existing_records": True,
        "claim_boundary": (
            "FDR、DSR、PBO、Reality Check 与区块 Bootstrap 已按冻结集合自动计算；"
            "这些结果不把参与开发的历史区间变成独立样本，也不证明真实成交。"
        ),
    }
    report["sha256"] = content_hash(report)
    _write_new(root / "campaign_report.json", report)
    separate = {
        "schema": "certalpha.separate-evidence-report/v1",
        "historical": report["historical_evaluation"],
        "prospective": report["prospective_evaluation"],
        "combined_metric": None,
        "prohibition": "不得将历史工程评价和未来前向评价合并成一个绩效数字",
    }
    separate["sha256"] = content_hash(separate)
    _write_new(root / "historical_and_prospective_separate.json", separate)
    return {"output": str(root), "campaign_id": roster["campaign_id"],
            "computed": report["computed_count"], "failed": report["failed_count"],
            "freeze_precedes_all_results": report["freeze_precedes_all_results"],
            "matrix_complete": report["same_protocol_matrix_complete"],
            "formal_independent_confirmation": report["formal_independent_confirmation"],
            "report_sha256": report["sha256"],
            "finalized_from_existing_records": True}

