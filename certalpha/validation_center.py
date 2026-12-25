"""Read-only candidate dossiers. Never run a trial or open an unused holdout."""
import hashlib
import json
import math
import re
from pathlib import Path

from . import dual_track, history_forward_validation as forward
from .confirmation_queue import pending_catalog
from .confirmation_runtime import SEALED_RESULT, bind_runtime_protocol, strict_contract_issues
from .holdout import DEFAULT_HOLDOUT_START
from .route_benchmark_report import build_summary
from .status_model import derive_research_verdict
from .unified_precheck import _canonical_ast_hash


def eligible(row):
    return (not row.get("demo") and not row.get("evaluation_only") and row.get("evaluated") is not False
            and row.get("research_verdict") in (None, "", "prescreen_passed")
            and derive_research_verdict(row)["verdict"] == "prescreen_passed")


def source_identity(snapshot, digest):
    factor = snapshot["factor"]
    if not eligible(snapshot) or not factor.get("expression"):
        raise ValueError("原报告没有可核对的预筛通过记录")
    ast = _canonical_ast_hash(factor["expression"])
    if snapshot.get("ast_hash") and snapshot["ast_hash"] != ast:
        raise ValueError("预筛公式与登记指纹不一致")
    protocol = snapshot.get("protocol_hash") or (snapshot.get("fingerprints") or {}).get("protocol")
    return dict(run_id=snapshot["runId"], report_sha256=digest, ast_hash=ast,
                protocol_hash=protocol, factor_id=factor.get("id"))


def explicit_sign(factor):
    params = factor.get("params") or {}
    signs = [s for s in (factor.get("expected_sign"), factor.get("direction"), params.get("direction"))
             if s is not None]
    if any(type(s) is not int or s not in (-1, 1) for s in signs) or len(set(signs)) > 1:
        raise ValueError("原报告的预测方向无效或相互冲突")
    return signs[0] if signs else None


def verify_source(contract, workdir):
    """Old contracts remain executable but cannot confer a grade on another run."""
    if "prescreen_source" not in contract:
        return
    ref = contract["prescreen_source"]
    if not isinstance(ref, dict) or not isinstance(ref.get("run_id"), str):
        raise ValueError("预筛来源编号缺失")
    snapshot, digest = forward.source(workdir, ref["run_id"])
    sign = explicit_sign(snapshot["factor"])
    if sign is not None and (type(contract.get("expected_sign")) is not int or contract["expected_sign"] != sign):
        raise ValueError("确认方向与原预筛方向不一致")
    if (ref != source_identity(snapshot, digest) or not ref.get("protocol_hash")
            or not ref.get("factor_id") or ref["factor_id"] != contract.get("factor_id")
            or ref["ast_hash"] != _canonical_ast_hash(contract["expression"])):
        raise ValueError("确认合同与原预筛报告、公式或协议不一致")
    data = snapshot["data"]
    if not forward.day(data["start"]) <= forward.day(data["end"]) < DEFAULT_HOLDOUT_START:
        raise ValueError("预筛开发区间已触及默认封存段，须核查独立区间")
    execution = contract["execution"]
    if not forward.day(execution["start_date"]) < DEFAULT_HOLDOUT_START <= forward.day(execution["end_date"]):
        raise ValueError("确认运行区间须覆盖开发段和封存段")
    factor = snapshot["factor"]
    universe = factor.get("universe") or data.get("universe")
    if (not universe or universe != execution["universe"] or universe != contract["universe"]
            or not factor.get("data_source") or factor["data_source"] != execution["data_source"]):
        raise ValueError("确认股票池或数据源与预筛记录不一致")


def draft(snapshot, ref):
    factor = snapshot["factor"]
    data = snapshot.get("data") or {}
    from .factor_search.canonicalize import canonicalize
    contract = dict.fromkeys(dual_track.CONFIRM_REQUIRED)
    contract.update(prescreen_source=ref, factor_id=factor.get("id"), title=factor.get("name"),
                    expression=factor["expression"], canonical_expression=canonicalize(factor["expression"]),
                    hypothesis=factor.get("hypothesis"), mechanism=factor.get("mechanism"),
                    family=factor.get("family"), expected_sign=explicit_sign(factor),
                    universe=factor.get("universe") or data.get("universe"))
    contract["execution"] = dict(mode="confirm", profile="confirmation_pit_strict",
                                 universe=contract["universe"], data_source=factor.get("data_source"),
                                 start_date=None, end_date=None)
    contract["fingerprints"] = dict.fromkeys((*dual_track.FINGERPRINT_KEYS, "certificate_path", "data_root"))
    contract["knowledge_context"] = dict(page_stores={}, nli_models={}, human_review_ledger=None,
                                         human_review_ledger_head_sha256=None)
    contract["knowledge_model"] = factor.get("knowledge_model") or {}
    bind_runtime_protocol(contract)
    return contract


def window_check(data, windows):
    try:
        start, end = forward.day(data.get("start")), forward.day(data.get("end"))
        if end < start:
            raise ValueError
    except ValueError:
        return dict(status="unknown", overlaps=[])
    overlaps = [[max(start, left), min(end, right)] for left, right in windows
                if start <= right and end >= left]
    return dict(start=start, end=end, overlaps=overlaps,
                status="overlap" if overlaps else "disjoint",
                reaches_confirmation=end >= DEFAULT_HOLDOUT_START)


def published(row, registry, workdir, ref):
    """Require source, contract, publication and immutable worker bytes to agree."""
    rid, hyp, sha = row["runId"], row["hyp_id"], row["contract_sha256"]
    contract = dual_track.frozen_contract(hyp, sha, registry_path=str(registry), strict_run_id=True)
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", rid)
            or contract.get("prescreen_source") != ref or contract["run_id"] != rid
            or dual_track.contract_sha256(contract) != sha or strict_contract_issues(contract)
            or contract["execution"]["profile"] != "confirmation_pit_strict"):
        return False
    verify_source(contract, workdir)
    entry = dual_track.confirmation_entry(rid, registry_path=str(registry))
    events = [e for e in dual_track._load_events(registry)
              if e.get("kind") == "result_published" and e.get("run_id") == rid]
    if len(events) != 1 or any(e.get("hyp_id") != hyp or e.get("contract_sha256") != sha
                               for e in (entry, events[0])):
        return False
    path = (workdir / rid / SEALED_RESULT).resolve()
    if not path.is_relative_to(workdir.resolve()) or path.parent.name != rid:
        return False
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != events[0].get("result_sha256") or digest != row.get("sealed_result_sha256"):
        return False
    seal = json.loads(raw)
    result = seal["result"]
    return (seal.get("schema") == "certalpha-confirmation-result-v1" and seal.get("track") == "confirm"
            and seal.get("run_id") == rid and seal.get("hyp_id") == hyp and seal.get("contract_sha256") == sha
            and seal.get("read_only") is True and seal.get("child_returncode") == 0
            and result.get("evaluated") is True and result.get("execution_state") == "succeeded"
            and result.get("status") == events[0].get("status") == row.get("status") == "success"
            and (result.get("metrics") or {}).get("holdout_passed") is True
            and (result.get("selection_audit") or {}).get("verdict") == "passed")


def benchmark(root):
    folder = root / "certalpha_runs/route_benchmark"
    try:
        meta = json.loads((folder / "benchmark_summary.json").read_bytes())
        raw = (folder / "benchmark_details.json").read_bytes()
        recomputed = build_summary(raw, meta)
        if recomputed != meta:
            raise ValueError("对照实验摘要不一致")
        return {k: recomputed[k] for k in ("stats", "generated_at", "profile", "source")}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return None


def development_checks(snapshot):
    """Group repeated data gaps, and rederive returns from the execution journal."""
    from .portfolio_evaluation import evaluate_snapshot
    stats = snapshot.get("statistical_report") or {}
    labels = {"ic": "IC 显著性", "net_return": "净收益显著性", "bonferroni": "Bonferroni",
              "fdr": "FDR", "dsr": "DSR", "pbo": "PBO", "reality_check": "Reality Check"}
    gaps = {}
    for key, label in labels.items():
        check = stats.get(key)
        if not isinstance(check, dict) or check.get("status") in ("pass", "computed"):
            continue
        reason = str(check.get("reason") or check.get("status") or "待核对")[:180]
        if reason.strip("'") == "candidate_ids":
            reason = "缺少本批次候选编号清单，无法核对完整搜索范围"
        gaps.setdefault(reason, []).append(label)
    result = {"gaps": [{"tests": names, "reason": reason} for reason, names in gaps.items()]}
    factor = snapshot.get("factor") or {}
    result["direction"] = explicit_sign(factor)
    from .trading_design import validate_design, VERSION
    design = (factor.get("params") or {}).get("trading_design") or factor.get("trading_design")
    if design:
        try:
            if validate_design(design)["schema"] == VERSION:
                result["design"] = design
        except (ValueError, TypeError):
            result["gaps"].append(dict(tests=["交易设计"], reason="原始参数不完整或无效"))
    registration = snapshot.get("search_registration") or {}
    if registration.get("candidate_ids"):
        result["search"] = dict(ids=registration["candidate_ids"], sha256=registration["sha256"])
        for key, metric in (("fdr", "q_value"), ("bonferroni", "p_adjusted"),
                            ("dsr", "probability"), ("pbo", "pbo")):
            test = stats.get(key) or {}
            if test.get("status") == "computed" and type(test.get(metric)) in (int, float):
                result["search"][key] = test[metric]
    if (snapshot.get("portfolio_execution") or {}).get("status") != "COMPUTED":
        return result
    try:
        evaluation = evaluate_snapshot(snapshot)
        if evaluation["status"] == "computed":
            returns = evaluation["groups"]["returns"]
            net = returns["cumulative_return"]
            if net["status"] == "computed" and math.isfinite(net["value"]):
                result["net"] = dict(value=net["value"], start=evaluation["sample"]["start"],
                                     end=evaluation["sample"]["end"],
                                     benchmark=returns["benchmark_return"]["status"] == "computed")
                if result["net"]["benchmark"]:
                    result["net"]["comparison"] = dict(evaluation["benchmark"],
                        value=returns["benchmark_return"]["value"], excess=returns["excess_return"]["value"])
                elif evaluation.get("benchmark_gap"):
                    result["gaps"].append(dict(tests=["基准"], reason=evaluation["benchmark_gap"]))
    except (ValueError, KeyError, TypeError, ArithmeticError, AttributeError):
        result["gaps"].append(dict(tests=["组合净收益"], reason="成交账本核验失败"))
    return result


def build_center(history, pending, *, repo_root: Path, workdir: Path):
    windows = forward.protected_windows()
    registry = repo_root / "certalpha_runs/hyp_registry.jsonl"
    candidates, confirmations = [], {}
    for row in history:
        if not isinstance(row, dict) or not isinstance(row.get("factor"), dict):
            continue
        if row.get("kind") == "confirm" and not row.get("demo"):
            try:
                ast = _canonical_ast_hash(row["factor"]["expression"])
            except (KeyError, TypeError, ValueError, SyntaxError):
                continue
            confirmations.setdefault(ast, []).append(row)
        if eligible(row):
            candidates.append(row)
    records = []
    for row in reversed(candidates):
        rid, factor = row.get("runId"), row["factor"]
        item = dict(runId=rid, name=factor.get("name") or factor.get("id") or rid,
                    expression=factor.get("expression"), level=0, issues=[], related=[], queued=False)
        records.append(item)
        try:
            snapshot, sha = forward.source(workdir, rid)
            ref = source_identity(snapshot, sha)
            if (factor.get("id") != ref["factor_id"] or factor.get("expression") != snapshot["factor"]["expression"]
                    or row.get("protocol_hash") != ref["protocol_hash"]
                    or row.get("ast_hash") and row["ast_hash"] != ref["ast_hash"]):
                raise ValueError("历史记录与原报告不一致")
            data = snapshot.get("data") or {}
            metrics = snapshot.get("metrics") or {}
            period = window_check(data, windows)
            item.update(level=1, ref=ref, window=period,
                        universe=data.get("universe") or factor.get("universe"),
                        provider=data.get("source"))
            item["checks"] = development_checks(snapshot)
            for key in ("rankic", "icir"):
                value = metrics.get(key)
                if type(value) in (int, float) and math.isfinite(value):
                    item[key] = value
            item["queued"] = any(q.get("ast_hash") == ref["ast_hash"] and q.get("factor_id") == ref["factor_id"]
                                 and q.get("protocol_hash") == ref["protocol_hash"]
                                 and q.get("expression") == factor.get("expression") for q in pending)
            if not ref.get("protocol_hash") or not ref.get("factor_id"):
                item["issues"].append("原记录缺少因子编号或研究协议指纹，需先补齐来源。")
            elif period.get("reaches_confirmation") is not False:
                item["issues"].append("开发日期缺失或触及默认封存段，无法沿用当前切点生成确认草稿。")
            elif not factor.get("data_source") or not item["universe"]:
                item["issues"].append("原研究缺少明确的数据源编号或股票池，无法生成同口径草稿。")
            else:
                item["draft"] = draft(snapshot, ref)
            try:
                forward.binding(snapshot, sha)
            except (ValueError, KeyError, TypeError, SyntaxError) as exc:
                item["issues"].append("前向验证：" + str(exc)[:180])
            for run in reversed(confirmations.get(ref["ast_hash"], [])):
                bound = False
                if run.get("contract_sha256") and run.get("hyp_id") and run.get("status") == "success":
                    try:
                        bound = published(run, registry, workdir, ref)
                    except (dual_track.GateBlocked, OSError, ValueError, KeyError, TypeError, AttributeError):
                        bound = False
                if bound:
                    item["level"] = 2
                missing = []
                try:
                    report, _ = forward.source(workdir, run["runId"])
                    if (report.get("kind") == "confirm" and report.get("status") == run.get("status")
                            and report["factor"]["expression"] == run["factor"]["expression"]):
                        missing = (report.get("statistical_report") or {}).get("missing_requirements") or []
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    pass
                item["related"].append(dict(runId=run.get("runId"), status=run.get("status"),
                                            reason=str(run.get("reason") or "")[:320], verified=bound,
                                            missing=[str(k)[:100] for k in missing] if isinstance(missing, list) else []))
        except (OSError, ValueError, KeyError, TypeError, SyntaxError, AttributeError):
            item["issues"].append("无法完整核验原始报告与台账，请检查公式、运行编号和协议指纹。")
    ready = [r for r in records if r.get("ref")]
    catalog = pending_catalog([dict(expression=r["expression"], prescreen_source=r["ref"],
                                    **r["ref"]) for r in ready],
                              repo_root=repo_root, workdir=workdir)
    for item, row in zip(ready, catalog):
        item["confirmation"] = row["confirmation"]
    records.sort(key=lambda r: not r["queued"])
    from .validation_study_metrics import studies
    from .next_hypotheses import next_round
    experiments = studies(repo_root)
    for study in experiments:
        if 'error' not in study:
            try:
                study['next_research'] = next_round(study)
            except (KeyError, TypeError, ValueError, AttributeError, ArithmeticError):
                study['hypothesis_error'] = '原实验缺少可核对的证据，未生成下一轮草案。'
    return dict(records=records, benchmark=benchmark(repo_root), studies=experiments, protected=windows,
                holdoutStart=DEFAULT_HOLDOUT_START)
