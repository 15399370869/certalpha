"""Implementation-only feedback. No provider text, securities, dates or P&L in shared memory."""
import hashlib
import json
from pathlib import Path
import sqlite3

GUIDE={
    "compile":"检查运算符、参数个数和 DSL 语法。",
    "field":"只使用本数据源合同明确提供的字段。",
    "window":"保留指定窗口，检查嵌套滞后及首个有效日。",
    "semantic":"对照参考排序，保持指定定义、归一化和方向。",
    "scale_and_lag":"按相对价格计算区间收益率，避免绝对价差与额外滞后。",
    "jump_and_oscillation":"按日收益率的滚动标准差计算，不能用最大绝对涨幅代替。",
    "missing_price":"缺价时保留缺失，不填入未来价格。",
    "future_dependence":"只使用当时及更早的行情。",
    "duplicate":"停止重复生成，重新检查原始假设。",
}


def failure(check):
    probe=check.get("intent_probe") or {}
    case=(probe.get("reference") or {}).get("failure_case")
    if case in GUIDE:
        return case
    if probe.get("window")=="fail" or "窗口" in check.get("reason",""):
        return "window"
    if probe:
        return "semantic"
    return "field" if "字段" in check.get("reason","") else "compile"


def fingerprint(expr):
    from .orchestrator import canonical_ast_hash
    try:
        return canonical_ast_hash(expr)
    except (ValueError,TypeError,SyntaxError,RecursionError):
        return hashlib.sha256(expr.strip().encode()).hexdigest()


def remember(root, source, intent, result=None):
    """Only count resolved implementation defects. Never replay a stored formula as trusted."""
    scope=hashlib.sha256(json.dumps([source,intent],sort_keys=True,ensure_ascii=False,
                                    default=str).encode()).hexdigest()
    db=Path(root)/"implementation_repairs_v1.sqlite"
    if result is None and not db.is_file():
        return []
    if result is not None and (not result["accepted"] or len(result["attempts"])<2):
        return []
    try:
        with sqlite3.connect(db,timeout=2) as con:
            con.execute("CREATE TABLE IF NOT EXISTS repairs (scope TEXT, issue TEXT, before_hash TEXT, after_hash TEXT, PRIMARY KEY(scope,issue,before_hash,after_hash))")
            if result is not None:
                for a in result["attempts"][:-1]:
                    if not a["ok"]:
                        con.execute("INSERT OR IGNORE INTO repairs VALUES (?,?,?,?)",
                                    (scope,failure(a),fingerprint(a["expression"]),fingerprint(result["expression"])))
            rows=con.execute("SELECT issue, count(*) FROM repairs WHERE scope=? GROUP BY issue ORDER BY count(*) DESC,issue LIMIT 3",(scope,)).fetchall()
            return [dict(issue=k,hint=GUIDE[k],repairs=n) for k,n in rows if k in GUIDE]
    except sqlite3.Error:
        return []


def assess(check, expression, seen):
    key=fingerprint(expression)
    if key in seen:
        check.update(ok=False,reason="本轮已验证相同的规范化表达式，停止重复修复。",stop="duplicate")
    seen.add(key)
    if not check["ok"]:
        code=check.get("stop") or failure(check)
        check.update(failure_type=code,repair_hint=GUIDE[code])
        if code=="future_dependence":
            check["stop"]=code
    return check
