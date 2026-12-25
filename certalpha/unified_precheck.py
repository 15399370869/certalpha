"""候选级唯一执行前置检查(方案 §5.1/§5.3「统一预筛、确认和批量操作的检查入口」
——可信审计闭环升级 2026-10-15)。

聊天、单条确认、批量确认、脚本入口在启动前统一调用本函数; 只检查该候选
自己的身份/证据/方向(不拿无关旧证据阻止别的候选)。

检查顺序(fail-closed):
  1 参数完整性        → invalid_params
  2 候选身份一致性     → missing_authorization(修改候选后原授权作废, §5.3)
  3 证据门(confirm)   → evidence_stale / gate_error(门禁不可用不放行)
  4 假设-公式方向      → needs_revision(conflict 硬阻; needs_human 放行+注记)
  5 同阶段重复         → duplicate
  6 预算(若已接线)     → budget_exhausted
通过 → allowed=True(queued)。
"""
from __future__ import annotations

STATUSES = ("queued", "duplicate", "invalid_params", "missing_authorization",
            "evidence_stale", "needs_revision", "gate_error", "budget_exhausted", "paper_data_unavailable")


def _canonical_ast_hash(expression: str) -> str:
    # 与 scripts/_ws_run_factor._ast_hash / orchestrator 同源(语义归一化 AST 指纹)
    from certalpha.orchestrator import canonical_ast_hash
    return canonical_ast_hash(expression)


def _fail(status: str, reason: str, checks: dict) -> dict:
    checks["status"] = status
    return {"allowed": False, "status": status, "reason": reason, "checks": checks}


def precheck(entry: dict, operation: str, *, history_rows=None, evidence_gate=None,
             seen_hashes=None, authorization=None, budget_remaining=None,
             run_direction_check: bool = True) -> dict:
    """单候选前置检查。返回 {allowed, status, reason, checks}。"""
    entry = entry or {}
    checks: dict = {"operation": operation}

    # 1) 参数完整性
    expr = str(entry.get("expression") or "").strip()
    if not expr:
        return _fail("invalid_params", "参数不完整: expression 为空", checks)

    # 1.5) 授权在场(§5.1): confirm 必须携带调用方声明的授权(单条=UI 确认动作,
    #      批量=批量确认动作, 聊天=命名授权正则判定结果); prescreen 授权在对话层,
    #      HTTP 路径传 UI 动作即可。
    if operation == "confirm" and authorization is None:
        return _fail("missing_authorization", "确认操作未携带授权声明", checks)
    if authorization is not None:
        checks["authorization"] = {k: authorization[k]
                                   for k in list(authorization)[:4]}

    # 2) 身份一致性: 授权绑定候选版本(§5.3)。ast_hash(授权时的公式指纹) 与
    #    当前公式重算指纹不一致 → 公式被改过, 原授权作废。
    current_hash = ""
    try:
        current_hash = _canonical_ast_hash(expr)
    except Exception as e:  # noqa: BLE001 — 语法错: confirm 拦, prescreen 交编译期
        if operation == "confirm":
            return _fail("invalid_params", f"表达式无法解析: {type(e).__name__}", checks)
        checks["identity"] = "unparseable(交编译期判定)"
    checks["current_hash"] = current_hash
    entry_hash = str(entry.get("ast_hash") or "").strip()
    if entry_hash and current_hash and entry_hash != current_hash:
        return _fail("missing_authorization",
                     "候选版本与授权不一致(公式已修改, 须重新授权)", checks)
    if entry_hash and not current_hash:
        checks["identity"] = "unparseable(跳过比对)"
    elif entry_hash:
        checks["identity"] = "bound"
    else:
        checks["identity"] = "no_prior_authorization"

    # 3) 证据门(仅 confirm; 调用方传入 confirm_gate() 结果)
    if operation == "confirm":
        gate = evidence_gate if isinstance(evidence_gate, dict) else {}
        if not gate or "allowed" not in gate:
            return _fail("gate_error", "证据门不可用(fail-closed, 不放行)", checks)
        checks["evidence_gate"] = {"allowed": gate.get("allowed"),
                                   "n_expired": gate.get("n_expired")}
        if not gate.get("allowed"):
            return _fail("evidence_stale",
                         str(gate.get("reason") or "证据过期, 须重新核验"), checks)

    if operation == "prescreen":
        from .paper_data_gate import check_paper_data
        data_check = check_paper_data(entry, exploratory=True)
        checks["paper_data"] = data_check
        if not data_check["allowed"]:
            return _fail("paper_data_unavailable", data_check["reason"], checks)

    if operation == "prescreen":
        from .intent_probe import inspect_factor
        probe = inspect_factor(entry)
        checks["intent_probe"] = probe
        if not probe["allowed"]:
            return _fail("needs_revision",probe["reason"],checks)

    # 4) 假设-公式方向(§3.3): conflict 阻止晋级; needs_human 放行但注记
    if run_direction_check:
        from certalpha.direction_check import check_direction
        d = check_direction(expr,
                            mechanism=str(entry.get("mechanism") or ""),
                            hypothesis=str(entry.get("hypothesis") or ""),
                            expected_sign=entry.get("expected_sign"),
                            family=str(entry.get("family") or ""))
        checks["direction"] = {"verdict": d["verdict"], "reasons": d["reasons"]}
        if d["verdict"] == "conflict" and checks.get("intent_probe", {}).get("direction") != "pass":
            return _fail("needs_revision",
                         "假设与公式方向冲突: " + "; ".join(d["reasons"]), checks)

    # 5) 预筛按试验设置去重，确认仍按授权公式去重。
    if entry_hash or current_hash:
        h = entry_hash or current_hash
        if operation == "prescreen" and current_hash:
            from .research_campaign import historical_settings, settings_hash
            try:
                checks["settings_hash"] = settings_hash(entry)
            except (ValueError, TypeError, AttributeError, KeyError, SyntaxError):
                return _fail("invalid_params", "预筛设置无法识别，请核对公式和参数", checks)
        if seen_hashes is not None and (h in seen_hashes or checks.get("settings_hash") in seen_hashes):
            return _fail("duplicate", "同一操作重复提交(本批内已提交)", checks)
        for row in (history_rows or []):
            if str(row.get("kind") or "") != operation:
                continue
            if str(row.get("status") or "") not in ("success", "passed"):
                continue
            fexpr = str((row.get("factor") or {}).get("expression") or "")
            if not fexpr:
                continue
            try:
                if _canonical_ast_hash(fexpr) == h:
                    if operation == "prescreen":
                        if (row.get("demo") or row.get("evaluation_only") or row.get("evaluated") is False
                                or historical_settings(row) != checks.get("settings_hash")):
                            continue
                    return _fail("duplicate",
                                 f"同表达式已有 {operation} 成功记录"
                                 f"(runId={row.get('runId')}), 不重复计算", checks)
            except Exception:  # noqa: BLE001 — 历史行坏表达式不阻塞
                continue

    # 6) 预算(可选; 未接线时 None → 跳过并如实注记)
    if budget_remaining is None:
        checks["budget"] = "not_wired"
    else:
        checks["budget"] = budget_remaining
        if int(budget_remaining) <= 0:
            return _fail("budget_exhausted", "本阶段允许预算已耗尽", checks)

    checks["status"] = "queued"
    return {"allowed": True, "status": "queued",
            "reason": "前置检查通过, 可启动" +
                      ("(方向待人工确认)" if checks.get("direction", {}).get("verdict")
                       == "needs_human" else ""),
            "checks": checks}


def precheck_many(entries, operation: str, **kwargs) -> list[dict]:
    """批量入口: 与单条同一套检查, 另维护批内去重 seen 集。返回逐条结果。"""
    seen: set[str] = set()
    out: list[dict] = []
    for entry in entries or []:
        r = precheck(entry, operation, seen_hashes=seen, **kwargs)
        r["entry"] = {k: entry.get(k) for k in
                      ("ast_hash", "factor_id", "name", "expression") if isinstance(entry, dict)}
        if r["allowed"]:
            h = (r["checks"].get("settings_hash") or r["checks"]["current_hash"]
                 or str(entry.get("ast_hash") or "").strip())
            if h:
                seen.add(h)
        out.append(r)
    return out
