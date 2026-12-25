"""Separate exploratory research from an explicit audit of replication evidence.

Bindings are operator-maintained local configuration under profiles/paper_data_bindings;
there is deliberately no HTTP/model write endpoint. Scope semantics require review.
Physical files and the actual evaluation panel are independently checked at execution.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SCHEMA = "certalpha-paper-data-binding-v1"


def panel_fingerprint(panel):
    import pandas as pd
    digest = hashlib.sha256()
    digest.update(repr(list(panel.columns)).encode("utf-8"))
    digest.update(repr([str(x) for x in panel.dtypes]).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(panel, index=True).values.tobytes())
    return digest.hexdigest()


def _hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _refs(entry):
    return any(entry.get(k) for k in (
        "paper_sources", "paper_id", "kb_docs", "kbDocs", "knowledge_model",
        "paper_data_required", "paper_data_binding"))


def _history_references(expression, root, parent_run_id=""):
    from .orchestrator import canonical_ast_hash
    target = canonical_ast_hash(expression)
    path = root / "certalpha_runs/workspace/history.jsonl"
    if not path.exists():
        return []
    found = []
    # An exact known paper candidate cannot shed its provenance in a subsequent request.
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        factor = row.get("factor") or {}
        if not factor.get("expression") or not _refs(factor):
            continue
        try:
            if canonical_ast_hash(factor["expression"]) == target or (parent_run_id and row.get("runId") == parent_run_id):
                found.append(factor)
        except (SyntaxError, ValueError):
            continue
    return found


def source_references(entry):
    refs = set()
    for key in ("paper_sources", "kb_docs", "kbDocs"):
        value = entry.get(key) or []
        if not isinstance(value, list):
            raise ValueError("论文来源须为列表")
        refs.update(str(x) for x in value if x)
    if entry.get("paper_id"):
        refs.add(str(entry["paper_id"]))
    for claim in (entry.get("knowledge_model") or {}).get("claims", []):
        if claim.get("paper_id"):
            refs.add(str(claim["paper_id"]))
    return refs


def _inspired(entry, panel):
    """Describe what is testable here without claiming that the paper was replicated."""
    ds = entry.get("data_source") or "static"
    pool = "hs300" if ds == "static" else entry.get("universe") or "zz1000"
    universe = {"hs300": "沪深300", "zz1000": "中证1000", "zz500": "中证500",
                "a500": "中证A500", "all": "全市场"}.get(pool, pool)
    source = "CSMAR" if ds == "csmar" else "本地快照"
    scope = {"universe": pool, "data_source": ds, "frequency": "1d"}
    dates = ""
    if panel is not None:
        scope.update(first_session=str(panel.index[0])[:10], last_session=str(panel.index[-1])[:10])
        dates = f"（{scope['first_session']} 至 {scope['last_session']}）"
    limitations = [
        f"论文只提供经济假设。原文标的、样本、频率、预测目标和引文证据未逐项核对。"
        f"本次使用 {source} 的{universe}日线{dates}，结论限于本次设置。",
    ]
    import ast
    from .csmar_loader import FIN_CSMAR_FIELDS
    from .factor_contract import CSMAR_DERIVED_FIELDS
    tree = ast.parse(entry["expression"], mode="eval")
    nodes = list(ast.walk(tree))
    names = {n.id for n in nodes if isinstance(n, ast.Name)}
    if ds == "csmar" and names.intersection(set(FIN_CSMAR_FIELDS) | CSMAR_DERIVED_FIELDS):
        limitations.append("财务数据按已公开的版本使用，报告期末到披露日存在滞后。"
                           "修订值从自身公告日起可用，日线上的财务数值可能连续多日不变。")
    expr = tree.body
    if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
            and expr.func.id == "rank" and expr.args):
        expr = expr.args[0]
    if ((entry.get("params") or {}).get("direction") == -1
            and isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub)):
        limitations.append("公式已取负值，交易设置又选择低分买入，实际偏向取负前数值较大的股票。"
                           "请按这个方向解释结果。")
    delays = sorted({n.args[1].value for n in nodes if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Name) and n.func.id == "delay"
                     and len(n.args) >= 2 and isinstance(n.args[1], ast.Constant)
                     and type(n.args[1].value) is int})
    if delays:
        limitations.append("公式中的 delay 按交易日滞后 " + "、".join(map(str, delays)) +
                           " 日。窗口内需要预热，不能据此保证对齐自然年或同一财报季度。")
    return {"allowed": True, "status": "paper_inspired", "required": True,
            "binding_verified": False, "reason": "论文启发的探索性回测",
            "tested_scope": scope, "limitations": limitations}


def check_paper_data(entry, *, repo_root=None, panel=None, demo=False, exploratory=False):
    """Check before dispatch and again on the loaded panel, before IC/trial recording.

    No masks are synthesized, no missing values filled, no label availability used.
    A prescreen uses only the reference to label the experiment. It does not
    read an audit file, re-extract PDFs or validate a replication sample.
    The caller decides the mode, never a client-supplied entry field.
    """
    root = Path(repo_root or Path(__file__).resolve().parents[1])
    report = {"allowed": False, "status": "paper_data_unavailable",
              "reason": "论文标的数据尚未核验，不能预筛", "required": True}
    try:
        from .orchestrator import canonical_ast_hash
        expr = str(entry.get("expression") or "")
        ast_hash = canonical_ast_hash(expr)
        binding_path = root / "profiles/paper_data_bindings" / f"{ast_hash}.json"
        history = _history_references(expr, root, entry.get("parent_run_id"))
        required = _refs(entry) or binding_path.exists() or bool(history)
        if not required:
            return {"allowed": True, "status": "not_applicable", "required": False,
                    "reason": "未声明或登记论文来源；仅适用自主候选的数据检查"}
        if demo or entry.get("demo"):
            raise ValueError("论文候选不能使用合成数据或自动演示回退")
        if exploratory:
            if panel is not None:
                import pandas as pd
                if panel.empty or not isinstance(panel.columns, pd.MultiIndex):
                    raise ValueError("真实行情面板为空或结构无效")
            return _inspired(entry, panel)
        if not binding_path.is_file():
            raise ValueError("缺少本地核验的论文—标的—数据绑定；不能用日线代理或其他股票池替代")
        binding = json.loads(binding_path.read_text(encoding="utf-8"))
        if binding.get("schema") != SCHEMA or binding.get("ast_hash") != ast_hash:
            raise ValueError("数据绑定版本或公式指纹不一致")
        report["binding_sha256"] = _hash(binding_path)
        if binding.get("status") != "verified" or not binding.get("reviewer") or not binding.get("review_note"):
            raise ValueError("论文数据映射尚未完成核验")
        expected_refs = source_references(entry)
        for prior in history:
            expected_refs.update(source_references(prior))
        if not expected_refs.issubset(set(binding.get("source_references") or [])):
            raise ValueError("候选引用的论文未全部包含在核验的数据绑定中")
        scope = binding["scope"]
        for key in ("asset_class", "market", "universe", "frequency", "target", "start_date", "end_date", "data_source"):
            if not scope.get(key) or scope[key] in ("NOT_STATED", "unknown"):
                raise ValueError(f"论文数据范围未明确: {key}")
        # Existing workspace loaders provide CN equity daily data only.
        if (scope["asset_class"], scope["market"], scope["frequency"]) != ("equity", "CN", "1d"):
            raise ValueError("当前执行器不支持论文要求的资产、市场或频率")
        ds = entry.get("data_source") or "static"
        universe = "hs300" if ds == "static" else (entry.get("universe") or "zz1000")
        if ds != scope["data_source"] or universe != scope["universe"]:
            raise ValueError("所选数据源或股票池与核验的论文标的不一致")
        for key in ("start_date", "end_date"):
            if entry.get(key) != scope[key]:
                raise ValueError("论文预筛必须显式指定与数据绑定一致的日期范围")
        from datetime import date
        start, end = (date.fromisoformat(scope[k]) for k in ("start_date", "end_date"))
        if start > end or not (scope["start_date"] <= binding["first_session"] <= binding["last_session"] <= scope["end_date"]):
            raise ValueError("论文数据范围或交易日边界无效")
        from .evaluation_protocol import get_protocol, default_protocol_ref
        label = get_protocol(default_protocol_ref("prescreen"))["label"]
        if scope["target"] != label["name"] or scope.get("horizon") != label["horizon_trading_days"]:
            raise ValueError("论文预测目标或持有期与预筛协议不一致")
        from .holdout import DEFAULT_HOLDOUT_START
        from .evaluation_protocol import CHAT_HISTORY_REF, chat_history_window
        history_only = (entry.get("research_protocol") == CHAT_HISTORY_REF
                        and chat_history_window(ds, universe, scope["end_date"]))
        if scope["end_date"] >= DEFAULT_HOLDOUT_START and not history_only:
            raise ValueError("论文预筛数据范围不能进入封存区间")
        if not binding.get("papers") or not binding.get("data_files"):
            raise ValueError("缺少论文原文证据或可获取数据文件")
        from .knowledge_model import read_pdf_page_store
        for paper in binding["papers"]:
            store = read_pdf_page_store(paper["page_store_path"])
            if store["pdf_sha256"] != paper["pdf_sha256"]:
                raise ValueError("论文 PDF 版本已变化")
            # Source spans for scope and variable definitions, not a title/abstract match.
            for role in ("sample", "variables", "target"):
                span = paper["evidence"][role]
                number = int(span["page_number"])
                if not 1 <= number <= len(store["pages"]):
                    raise ValueError("论文数据需求引文页码无效")
                page = store["pages"][number - 1]
                start, end = span["offsets"]
                if start < 0 or end <= start or not span.get("quote") or page["text"][start:end] != span["quote"]:
                    raise ValueError(f"论文数据需求原文不匹配: {role}")
        for item in binding["data_files"]:
            if not item.get("provider_version") or _hash(item["path"]) != item["sha256"]:
                raise ValueError("数据文件不可获取或供应商版本/文件哈希不一致")
        fields, symbols = binding["required_fields"], binding["required_symbols"]
        if not fields or not symbols or len(set(fields)) != len(fields) or len(set(symbols)) != len(symbols):
            raise ValueError("必须列出无重复的论文所需字段与实际标的代码")
        from .hypothesis_evidence_gate import _expr_fields
        if not _expr_fields(expr).issubset(set(fields)):
            raise ValueError("表达式含未核验字段")
        if panel is not None:
            import numpy as np
            import pandas as pd
            if panel.empty or not isinstance(panel.columns, pd.MultiIndex):
                raise ValueError("真实行情面板为空或结构无效")
            if str(panel.index.min())[:10] != binding["first_session"] or str(panel.index.max())[:10] != binding["last_session"]:
                raise ValueError("实际数据日期覆盖与核验的交易日边界不一致")
            if len(panel) < int(binding["min_observations"]) or int(binding["min_observations"]) < 20:
                raise ValueError("真实行情观测数量不足")
            minimum = float(binding["min_nonmissing_fraction"])
            if not 0.8 <= minimum <= 1:
                raise ValueError("数据可用率核验门槛不得低于 80%")
            for field in fields:
                for symbol in symbols:
                    key = (field, symbol)
                    if key not in panel.columns:
                        raise ValueError(f"实际面板缺论文所需字段/标的: {field}/{symbol}")
                    if np.isfinite(pd.to_numeric(panel[key], errors="coerce")).mean() < minimum:
                        raise ValueError(f"论文所需数据有效覆盖不足: {field}/{symbol}")
            if panel_fingerprint(panel) != binding["panel_sha256"]:
                raise ValueError("实际加载面板与核验快照不一致，须重新核验数据绑定")
        report.update(allowed=True, status="panel_verified" if panel is not None else "files_verified",
                      reason="论文数据文件已核验" if panel is None else "论文标的及实际面板已核验",
                      scope=scope)
    except Exception as exc:
        report["reason"] = f"论文数据检查未通过: {type(exc).__name__}: {str(exc)[:240]}"
    return report


def require_paper_data(entry, **kwargs):
    report = check_paper_data(entry, **kwargs)
    if not report["allowed"]:
        raise ValueError(report["reason"])
    return report
