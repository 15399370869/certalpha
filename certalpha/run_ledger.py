"""研究台账只读适配层 — 供对话工具 search_runs / get_run_detail / get_run_evaluation 使用。

设计约束(与 docs 中「对话研究助手只读闭环」一致):
1. **只读**: 不写 history.jsonl, 不创建/修改 run 目录, 不启动任何回测。
2. **缺失即缺失**: 台账没有的字段进 missing, 不用 0/空串/推断值填充;
   台账只记录一条最终 reason 文本, 没有逐项检查清单, 因此不伪造 failed_checks。
3. **来源可核对**: 每条回执带 history.jsonl 的真实路径 + runId + 实际读取的字段名,
   页面与用户都能回到同一行原始记录。
4. **路径安全**: run_id 必须通过字符白名单且必须命中台账, 不接受任意路径/通配符。
5. **无 PIT 版本**: 这里是台账当前快照, 不能声称受 as_of 约束;
   PIT 模式下这批工具仍由 ChatSession 默认阻断。

回执结构:
    {"status": "ok|error", "data": {...}|None, "sources": [...], "missing": [...],
     "notes": [...], "as_of": null}
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from ._paths import RUNS_DIR

# runId 允许字母/数字/下划线/连字符; 台账实际存在 ws_... 与 chat_... 两种前缀。
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,120}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DEFAULT_LIMIT = 10
MAX_LIMIT = 50

# 台账 metrics 的已知键(用于把「键缺失」与「键存在但为空」都准确报出来)。
KNOWN_METRICS = (
    "rankic", "icir", "coverage", "dsr", "pbo", "turnover",
    "monotonicity_pvalue", "signal_halflife_days", "trial_budget_ratio",
    "frozen_out_of_set_share", "plat_total_ret", "plat_ann_ret",
    "plat_sharpe", "plat_max_dd", "plat_win_rate", "sharpe", "max_dd",
)


# ── 基础读取 ────────────────────────────────────────────────────────────
def ledger_path() -> Path:
    """台账路径。CERTALPHA_HISTORY 覆盖与 workspace_server 保持同一口径。"""
    override = os.environ.get("CERTALPHA_HISTORY")
    if override:
        return Path(override)
    return Path(RUNS_DIR) / "workspace" / "history.jsonl"


def load_rows(path: str | Path | None = None) -> tuple[list[dict], int, Path]:
    """读取台账。返回 (rows, 坏行数, 路径); 坏行跳过并计数, 不阻塞其余记录。"""
    p = Path(path) if path else ledger_path()
    if not p.is_file():
        return [], 0, p
    rows: list[dict] = []
    bad = 0
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        if isinstance(obj, dict):
            rows.append(obj)
        else:
            bad += 1
    return rows, bad, p


def _blank(value: object) -> bool:
    """台账里的空值有三种形态: 缺失 / None / 空字符串或空容器。"""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, dict, tuple)):
        return not value
    return False


# ── 回执构造 ────────────────────────────────────────────────────────────
def _ok(data: dict, sources: list | None = None, missing: list | None = None,
        notes: list | None = None) -> dict:
    return {"status": "ok", "data": data, "sources": sources or [],
            "missing": missing or [], "notes": notes or [], "as_of": None}


def _err(code: str, message: str, **extra) -> dict:
    err = {"code": code, "message": message}
    err.update(extra)
    return {"status": "error", "error": err, "data": None, "sources": [],
            "missing": [], "notes": [], "as_of": None}


def _row_source(path: Path, run_id: str, fields: list[str]) -> dict:
    return {"type": "history_row", "file": str(path), "run_id": run_id,
            "fields": list(fields)}


def _verdict(rec: dict) -> dict:
    """台账原判 + pool_admission 派生视图(只读, 不改写记录)。"""
    out = {"recorded": str(rec.get("research_verdict") or ""),
           "recorded_zh": str(rec.get("research_verdict_zh") or ""),
           "derived": None}
    try:
        from .pool_admission import verdict_view
        out["derived"] = verdict_view(rec)
    except Exception as exc:  # noqa: BLE001 — 派生失败只标缺失, 不影响原判
        out["derived_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _find(rows: list[dict], run_id: str) -> dict | None:
    """按 runId 精确匹配；不接受前缀或模糊匹配。"""
    for rec in rows:
        if str(rec.get("runId") or "") == run_id:
            return rec
    return None


def _candidate(rec: dict) -> dict:
    f = rec.get("factor") or {}
    v = _verdict(rec)
    return {
        "run_id": str(rec.get("runId") or ""),
        "kind": str(rec.get("kind") or ""),
        "status": str(rec.get("status") or ""),
        "verdict": v["recorded"] or None,
        "verdict_zh": v["recorded_zh"] or None,
        "admissible": (v["derived"] or {}).get("admissible"),
        "factor_name": str(f.get("name") or ""),
        "expression": str(f.get("expression") or ""),
        "started_at": str(rec.get("startedAt") or ""),
        "reason": str(rec.get("reason") or ""),
    }


def _clamp_limit(limit: object) -> int:
    try:
        n = int(limit)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return DEFAULT_LIMIT
    return max(1, min(MAX_LIMIT, n))


# ── 工具 1: search_runs ─────────────────────────────────────────────────
def search_runs(keyword: str = "", status: str = "", since: str = "",
                until: str = "", limit: int = DEFAULT_LIMIT,
                path: str | Path | None = None) -> dict:
    """按因子名/表达式/机制/runId 关键词 + 状态 + 时间窗查找实验。

    命中多条时**原样列出候选**, 不替用户选; 调用方必须让用户确认具体 run_id。
    """
    rows, bad, p = load_rows(path)
    if not p.is_file():
        return _err("LEDGER_MISSING", "研究台账不存在, 尚无任何实验记录", ledger=str(p))
    if not rows:
        return _err("LEDGER_EMPTY", "研究台账为空, 尚无任何实验记录", ledger=str(p))

    kw = str(keyword or "").strip().lower()
    wanted = [s.strip().lower() for s in
              str(status or "").replace("，", ",").split(",") if s.strip()]
    # 时间参数只接受 YYYY-MM-DD; 模型给"上周"这类相对说法时忽略并标注,
    # 否则字符串比较会把全部记录误滤掉, 看起来像"查不到实验"。
    since_raw = str(since or "").strip()
    until_raw = str(until or "").strip()
    since_day = since_raw[:10] if _DATE_RE.match(since_raw[:10]) else ""
    until_day = until_raw[:10] if _DATE_RE.match(until_raw[:10]) else ""
    ignored_time: list[str] = []
    if since_raw and not since_day:
        ignored_time.append(f"since={since_raw}")
    if until_raw and not until_day:
        ignored_time.append(f"until={until_raw}")

    hits: list[dict] = []
    for rec in rows:
        if wanted and str(rec.get("status") or "").strip().lower() not in wanted:
            continue
        day = str(rec.get("startedAt") or "")[:10]   # 台账时间形如 '2026-10-16 10:44:26'
        if since_day and day and day < since_day:
            continue
        if until_day and day and day > until_day:
            continue
        if kw:
            f = rec.get("factor") or {}
            hay = " ".join(str(rec.get(k) or "") for k in
                           ("runId", "ast_hash", "reason", "kind", "status"))
            hay += " " + " ".join(str(f.get(k) or "") for k in
                                  ("name", "expression", "hypothesis", "mechanism"))
            if kw not in hay.lower():
                continue
        hits.append(rec)

    hits.sort(key=lambda r: str(r.get("startedAt") or ""), reverse=True)
    n_limit = _clamp_limit(limit)
    shown = hits[:n_limit]

    notes: list[str] = []
    if not hits:
        notes.append("未命中任何实验；不得据此断言「实验不存在」以外的结论，"
                     "可放宽时间窗或换关键词再查一次。")
    elif len(hits) > 1:
        notes.append(f"命中 {len(hits)} 条候选：必须由用户确认具体 run_id，"
                     "不得自行假定是哪一条。")
    if len(hits) > n_limit:
        notes.append(f"仅返回最近 {n_limit} 条（共 {len(hits)} 条）；如非用户所指，"
                     "请缩小时间窗或改用更具体的因子名。")
    if ignored_time:
        notes.append("时间参数不是 YYYY-MM-DD，已忽略：" + "、".join(ignored_time) +
                     "；相对时间请先换算成具体日期再查。")
    if bad:
        notes.append(f"台账有 {bad} 行无法解析，已跳过（不影响其余记录）。")

    return _ok({
        "query": {"keyword": keyword, "status": status, "since": since,
                  "until": until, "limit": n_limit, "ledger": str(p),
                  "since_effective": since_day, "until_effective": until_day},
        "total_matched": len(hits),
        "returned": len(shown),
        "candidates": [_candidate(r) for r in shown],
    }, sources=[_row_source(p, str(r.get("runId") or ""),
                            ["runId", "kind", "status", "startedAt", "factor.name",
                             "factor.expression", "reason", "research_verdict"])
                for r in shown],
       notes=notes)


# ── 工具 2: get_run_detail ──────────────────────────────────────────────
def get_run_detail(run_id: str, path: str | Path | None = None) -> dict:
    """读取单个实验的因子定义、参数、数据范围、运行状态与产出文件清单。"""
    rid = str(run_id or "").strip()
    if not RUN_ID_RE.fullmatch(rid):
        return _err("RUN_ID_INVALID",
                    "run_id 只能包含字母/数字/下划线/连字符；不接受路径、通配符或空值。"
                    "请先调用 search_runs 取得真实 run_id。", run_id=rid)
    rows, bad, p = load_rows(path)
    rec = _find(rows, rid)
    if rec is None:
        return _err("RUN_NOT_FOUND",
                    "台账中没有该 run_id；先用 search_runs 按因子名/时间/状态查找。",
                    run_id=rid, ledger=str(p))

    f = rec.get("factor") or {}
    run_dir = p.parent / rid
    artifacts: list[dict] = []
    if run_dir.is_dir():
        try:
            for item in sorted(run_dir.iterdir(), key=lambda x: x.name):
                artifacts.append({"name": item.name,
                                  "bytes": item.stat().st_size if item.is_file() else None,
                                  "kind": "file" if item.is_file() else "dir"})
        except OSError as exc:
            artifacts = []
            dir_error = f"{type(exc).__name__}: {exc}"
        else:
            dir_error = ""
    else:
        dir_error = "该实验没有留下产出目录"

    fields_read = ["runId", "kind", "status", "startedAt", "finishedAt", "reason",
                   "factor", "data_universe", "data_stocks", "dateRange",
                   "executionMode", "execution_state", "evaluated", "error_class",
                   "track", "ast_hash", "hyp_id", "contract_sha256"]
    missing = [k for k in ("finishedAt", "reason", "dataRange", "execution_state",
                           "evaluated", "error_class", "hyp_id", "contract_sha256")
               if _blank(rec.get(k))]
    missing += [f"factor.{k}" for k in ("name", "expression", "family", "hypothesis",
                                        "data_source", "universe")
                if _blank(f.get(k))]

    notes: list[str] = []
    if dir_error:
        notes.append(dir_error + "；产出文件清单为空不代表实验未运行。")
    if bad:
        notes.append(f"台账有 {bad} 行无法解析，已跳过。")

    return _ok({
        "run_id": rid,
        "kind": str(rec.get("kind") or ""),
        "status": str(rec.get("status") or ""),
        "started_at": str(rec.get("startedAt") or "") or None,
        "finished_at": str(rec.get("finishedAt") or "") or None,
        "reason": str(rec.get("reason") or "") or None,
        "factor": {k: f.get(k) for k in ("name", "expression", "family", "hypothesis",
                                         "mechanism", "data_source", "universe",
                                         "target_family", "subfamily", "generation_query")
                   if k in f},
        "data_scope": {k: rec.get(k) for k in ("data_universe", "data_stocks", "dateRange")},
        "execution": {k: rec.get(k) for k in
                      ("executionMode", "execution_state", "evaluated", "error_class",
                       "track", "demo", "read_only", "evaluation_only", "research_scope")},
        "identity": {k: rec.get(k) for k in ("ast_hash", "hyp_id", "contract_sha256",
                                             "sealed_result_sha256")},
        "verdict": _verdict(rec),
        "artifacts": artifacts,
        "artifacts_dir": str(run_dir) if run_dir.is_dir() else None,
    }, sources=[_row_source(p, rid, fields_read)]
               + ([{"type": "run_dir", "path": str(run_dir),
                    "entries": [a["name"] for a in artifacts]}]
                  if artifacts else []),
       missing=missing, notes=notes)


# ── 工具 3: get_run_evaluation ──────────────────────────────────────────
def get_run_evaluation(run_id: str, path: str | Path | None = None) -> dict:
    """读取单个实验的评价与准入证据: 记录内原判 / 读时派生 / 磁盘快照, 三块分开。"""
    rid = str(run_id or "").strip()
    if not RUN_ID_RE.fullmatch(rid):
        return _err("RUN_ID_INVALID",
                    "run_id 只能包含字母/数字/下划线/连字符；不接受路径、通配符或空值。"
                    "请先调用 search_runs 取得真实 run_id。", run_id=rid)
    rows, bad, p = load_rows(path)
    rec = _find(rows, rid)
    if rec is None:
        return _err("RUN_NOT_FOUND",
                    "台账中没有该 run_id；先用 search_runs 按因子名/时间/状态查找。",
                    run_id=rid, ledger=str(p))

    metrics_raw = rec.get("metrics") if isinstance(rec.get("metrics"), dict) else {}
    metrics = {k: v for k, v in metrics_raw.items() if not _blank(v)}
    missing: list[str] = []
    if not isinstance(rec.get("metrics"), dict):
        missing.append("metrics")
    missing += [f"metrics.{k}" for k in metrics_raw if _blank(metrics_raw[k])]
    missing += [f"metrics.{k}" for k in KNOWN_METRICS if k not in metrics_raw]
    for key in ("reason", "evaluated", "research_verdict"):
        if _blank(rec.get(key)):
            missing.append(key)

    verdict = _verdict(rec)

    # 磁盘快照: 只报存在性与顶层结构, 不把快照里的数字冒充成台账指标。
    snap_path = p.parent / rid / "report_snapshot.json"
    snapshot: dict = {"available": False, "file": str(snap_path)}
    if snap_path.is_file():
        try:
            snap = json.loads(snap_path.read_text(encoding="utf-8"))
            if isinstance(snap, dict):
                snapshot.update({
                    "available": True,
                    "status": snap.get("status"),
                    "kind": snap.get("kind"),
                    "metrics_keys": sorted(k for k in (snap.get("metrics") or {})
                                           if not _blank((snap.get("metrics") or {})[k])),
                    "has_series": bool(snap.get("series")),
                })
            else:
                snapshot["error"] = "快照不是 JSON 对象"
                missing.append("report_snapshot")
        except (OSError, json.JSONDecodeError) as exc:
            snapshot["error"] = f"{type(exc).__name__}: {exc}"
            missing.append("report_snapshot")
    else:
        missing.append("report_snapshot")

    notes = [
        "台账只记录一条最终 reason 文本，没有逐项检查清单；"
        "因此不提供 failed_checks，需逐项检查时应查看运行页或快照。",
        "本回执是台账当前快照，无 PIT(时点)版本，不能用于 as_of 时点回溯。",
    ]
    if bad:
        notes.append(f"台账有 {bad} 行无法解析，已跳过。")
    if verdict.get("derived_error"):
        notes.append("派生判定视图不可用：" + verdict["derived_error"])

    sources = [_row_source(p, rid,
                           ["runId", "status", "kind", "reason", "metrics",
                            "evaluated", "research_verdict", "research_verdict_zh",
                            "protocol_check", "prescreen_selection"])]
    if snapshot.get("available"):
        sources.append({"type": "report_snapshot", "file": str(snap_path),
                        "status": snapshot.get("status")})

    return _ok({
        "run_id": rid,
        "status": str(rec.get("status") or ""),
        "kind": str(rec.get("kind") or ""),
        "recorded": {
            "reason": str(rec.get("reason") or "") or None,
            "evaluated": rec.get("evaluated"),
            "verdict": verdict["recorded"] or None,
            "verdict_zh": verdict["recorded_zh"] or None,
            "metrics": metrics,
            "protocol_check": rec.get("protocol_check"),
            "prescreen_selection": rec.get("prescreen_selection"),
        },
        "derived": verdict["derived"],
        "snapshot": snapshot,
        "checks": {"available": False,
                   "note": "台账无逐项检查结果，仅有最终 reason 文本"},
    }, sources=sources, missing=missing, notes=notes)
