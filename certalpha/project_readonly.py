# -*- coding: utf-8 -*-
"""CertAlpha 只读项目查询工具.

给对话层提供可定位来源的事实读取能力：因子、实验、运行证据、数据清单、源码检索。
纪律：
- 只读：不写文件、不改配置、不启动回测、不访问网络。
- 路径限定在仓库根目录内；拒绝 .env/密钥类文件与二进制。
- 每次返回统一结构 {status, data, source, missing, error}，查不到就是 not_found，
  不得由调用方补默认值。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_TEXT_SUFFIX = {".py", ".md", ".json", ".yaml", ".yml", ".toml", ".txt", ".ini", ".cfg"}
_SKIP_DIRS = {".git", ".venv", "__pycache__", "node_modules", "dist", "data", "data_csmar",
              "external_data", ".pytest_cache", "catboost_info", "dt_cache", "Temp"}
_MAX_READ_BYTES = 2_000_000
# 只搜代码/文档目录：避开 data/、.venv/ 与历史运行目录，避免全仓描导致超时。
_SEARCH_DIRS = ("certalpha", "scripts", "tests", "docs", "skills", "profiles",
                "webapp-ui/src")
_MAX_SEARCH_FILES = 6000
_MAX_SEARCH_BYTES = 40_000_000
_MAX_SEARCH_FILE_BYTES = 500_000


def _pack(status: str, data=None, source=None, missing=None, error: str = "") -> str:
    return json.dumps({"status": status, "data": data if data is not None else [],
                       "source": source or [], "missing": missing or [],
                       "error": error}, ensure_ascii=False, default=str)


def _load_json(path: Path):
    if path.stat().st_size > _MAX_READ_BYTES:
        return None
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def _safe_root(root: Path | None) -> Path:
    return (Path(root) if root else ROOT).resolve()


# ---------------------------------------------------------------- 因子
_CARD_CACHE: dict[str, tuple[float, list]] = {}
_CARD_TTL_S = 120.0


def _iter_factor_cards(root: Path):
    """产出 (name, expression, source_path, extra)。带 120s 缓存，避免逐次重读卡片。"""
    key = str(root)
    now = time.time()
    cached = _CARD_CACHE.get(key)
    if cached and now - cached[0] < _CARD_TTL_S:
        yield from cached[1]
        return
    items = list(_scan_factor_cards(root))
    _CARD_CACHE[key] = (now, items)
    yield from items


def _scan_factor_cards(root: Path):
    """实际扫描：已登记索引 + 外部因子卡片 + 已跑表达式。"""
    index = root / "accepted_factor_library" / "index.json"
    if index.is_file():
        try:
            payload = _load_json(index) or {}
            for item in payload.get("factors") or []:
                if isinstance(item, dict):
                    yield (str(item.get("name") or item.get("id") or ""),
                           str(item.get("expression") or ""), str(index), item)
        except (OSError, ValueError):
            pass
    cards_dir = root / "external_factor_registry" / "source_cards"
    if cards_dir.is_dir():
        for path in sorted(cards_dir.glob("*.json"))[:2000]:
            try:
                payload = _load_json(path)
            except (OSError, ValueError):
                continue
            for item in (payload if isinstance(payload, list) else [payload]):
                if not isinstance(item, dict):
                    continue
                yield (str(item.get("name") or item.get("id") or path.stem),
                       str(item.get("expression") or item.get("formula") or ""),
                       str(path), item)
    runs = root / "certalpha_runs" / "expression_backtests"
    if runs.is_dir():
        for path in sorted(runs.glob("*/request.json")):
            try:
                payload = _load_json(path) or {}
            except (OSError, ValueError):
                continue
            for f in payload.get("factors") or []:
                if isinstance(f, dict):
                    yield (str(f.get("name") or path.parent.name),
                           str(f.get("expression") or ""), str(path),
                           {"universe": payload.get("universe"),
                            "start": payload.get("start"), "end": payload.get("end")})


def find_factors(query: str = "", limit: int = 10, root: Path | None = None) -> str:
    base = _safe_root(root)
    q = (query or "").strip().lower()
    hits, seen = [], set()
    for name, expr, src, extra in _iter_factor_cards(base):
        blob = f"{name} {expr}".lower()
        if q and q not in blob:
            continue
        key = (name, expr)
        if key in seen:
            continue
        seen.add(key)
        hits.append({"name": name, "expression": expr, "source": src,
                     "context": {k: v for k, v in extra.items() if k in
                                 ("universe", "start", "end", "status", "family", "hypothesis")}})
        if len(hits) >= max(1, int(limit)):
            break
    if not hits:
        return _pack("not_found", source=[str(base / "accepted_factor_library"),
                                          str(base / "external_factor_registry" / "source_cards")],
                     missing=["未找到匹配的因子卡片或已跑表达式"])
    return _pack("ok", hits, sorted({h["source"] for h in hits}))


def get_factor(name: str, root: Path | None = None) -> str:
    name = (name or "").strip()
    if not name:
        return _pack("error", error="必须提供因子名称或表达式")
    out = find_factors(name, limit=5, root=root)
    payload = json.loads(out)
    if payload["status"] != "ok":
        return out
    exact = [h for h in payload["data"] if name.lower() in (h["name"].lower(), h["expression"].lower())]
    payload["data"] = exact or payload["data"]
    return json.dumps(payload, ensure_ascii=False)


# ---------------------------------------------------------------- 实验
def _iter_run_dirs(root: Path, max_hits: int = 4000):
    runs_root = root / "certalpha_runs"
    if not runs_root.is_dir():
        return
    count = 0
    for dirpath, dirnames, filenames in os.walk(runs_root):
        depth = len(Path(dirpath).relative_to(runs_root).parts)
        if "status.json" in filenames and depth <= 3:
            yield Path(dirpath)
            count += 1
            if count >= max_hits:
                return
        if depth >= 3:
            dirnames[:] = []


def _run_summary(run_dir: Path) -> dict:
    info = {"run_id": run_dir.name, "dir": str(run_dir), "status": None,
            "stage": None, "finished_at": None, "expressions": [], "universe": None,
            "start": None, "end": None}
    try:
        st = _load_json(run_dir / "status.json") or {}
        info.update({k: st.get(k) for k in ("status", "stage", "finished_at") if k in st})
    except (OSError, ValueError):
        info["status"] = "unreadable"
    try:
        req = _load_json(run_dir / "request.json") or {}
        info["expressions"] = [f.get("expression") for f in req.get("factors") or []
                               if isinstance(f, dict) and f.get("expression")]
        for key in ("universe", "start", "end"):
            info[key] = req.get(key)
    except (OSError, ValueError):
        pass
    return info


def find_runs(query: str = "", limit: int = 10, root: Path | None = None) -> str:
    base = _safe_root(root)
    q = (query or "").strip().lower()
    hits = []
    for run_dir in _iter_run_dirs(base):
        summary = _run_summary(run_dir)
        blob = " ".join(str(summary.get(k) or "") for k in
                        ("run_id", "status", "stage", "universe", "start", "end")).lower()
        blob += " " + " ".join(str(e) for e in summary["expressions"]).lower()
        if q and q not in blob and q not in str(run_dir).lower():
            continue
        hits.append(summary)
        if len(hits) >= max(1, int(limit)):
            break
    if not hits:
        return _pack("not_found", source=[str(base / "certalpha_runs")],
                     missing=["未找到匹配的 status.json"])
    return _pack("ok", hits, [str(base / "certalpha_runs")])


def _resolve_run(run_id: str, root: Path) -> Path | None:
    run_id = (run_id or "").strip()
    if not run_id:
        return None
    for run_dir in _iter_run_dirs(root):
        if run_dir.name == run_id:
            return run_dir
    for candidate in root.glob(f"certalpha_runs/*/{run_id}"):
        if candidate.is_dir():
            return candidate
    return None


def get_run(run_id: str, root: Path | None = None) -> str:
    base = _safe_root(root)
    run_dir = _resolve_run(run_id, base)
    if run_dir is None:
        return _pack("not_found", missing=[f"未找到实验 {run_id!r}"],
                     source=[str(base / "certalpha_runs")])
    summary = _run_summary(run_dir)
    files = [str(p.relative_to(run_dir)) for p in sorted(run_dir.glob("*")) if p.is_file()][:40]
    summary["files"] = files
    return _pack("ok", summary, [str(run_dir)])


_EVIDENCE_KEYS = ("ic", "rank_ic", "icir", "sharpe", "return", "annual_return", "turnover",
                  "max_drawdown", "coverage", "cost", "cost_bps", "n_days", "n_stocks",
                  "protocol", "seed", "data_version", "code_version", "holdout", "dsr", "pbo")


def get_run_evidence(run_id: str, root: Path | None = None) -> str:
    base = _safe_root(root)
    run_dir = _resolve_run(run_id, base)
    if run_dir is None:
        return _pack("not_found", missing=[f"未找到实验 {run_id!r}"])
    found: dict = {}
    for name in ("status.json", "request.json", "result.json", "metrics.json",
                 "protocol.json", "manifest.json"):
        path = run_dir / name
        if not path.is_file():
            continue
        try:
            payload = _load_json(path)
        except (OSError, ValueError) as exc:
            found[name] = {"error": str(exc)}
            continue
        if isinstance(payload, dict):
            scalars = {k: v for k, v in payload.items()
                       if isinstance(v, (int, float, bool))
                       or (isinstance(v, str) and len(v) <= 80)}
            picked = {k: v for k, v in scalars.items() if k.lower() in _EVIDENCE_KEYS}
            for key, value in scalars.items():
                if len(picked) >= 40:
                    break
                picked.setdefault(key, value)
            found[name] = picked or {"keys": sorted(payload)[:15]}
        else:
            found[name] = payload
    logs = [p.name for p in run_dir.glob("*.log")]
    present = set(found)
    missing = [f"缺少 {name}" for name in ("status.json", "request.json")
               if name not in present]
    if not logs:
        missing.append("目录内无运行日志")
    if not any(k in json.dumps(found) for k in ("cost", "cost_bps")):
        missing.append("未找到交易成本记录")
    if not any(k in json.dumps(found) for k in ("protocol", "holdout", "dsr", "pbo")):
        missing.append("未找到验证协议/前视检查记录")
    return _pack("ok" if found else "not_found", {"evidence": found, "logs": logs},
                 [str(run_dir)], missing)


# ---------------------------------------------------------------- 数据
def get_data_manifest(query: str = "", limit: int = 5, root: Path | None = None) -> str:
    base = _safe_root(root)
    q = (query or "").strip().lower()
    manifest_dir = base / "data" / "manifests"
    hits = []
    if manifest_dir.is_dir():
        for path in sorted(manifest_dir.glob("*.json")):
            if path.stat().st_size > _MAX_READ_BYTES:
                continue
            if q and q not in path.name.lower():
                continue
            try:
                payload = _load_json(path)
            except (OSError, ValueError):
                continue
            summary = payload if not isinstance(payload, dict) else {
                k: payload[k] for k in list(payload)[:12]}
            hits.append({"file": path.name, "summary": summary})
            if len(hits) >= max(1, int(limit)):
                break
    csmar_dir = base / "data_csmar"
    tables = sorted(p.name for p in csmar_dir.glob("*"))[:30] if csmar_dir.is_dir() else []
    if not hits and not tables:
        return _pack("not_found", source=[str(manifest_dir), str(csmar_dir)],
                     missing=["未找到数据清单"])
    return _pack("ok", {"manifests": hits, "csmar_tables": tables},
                 [str(manifest_dir), str(csmar_dir)],
                 ["清单不含字段级可获得时间时需另行核对"])


# ---------------------------------------------------------------- 源码
def _search_targets(base: Path):
    """白名单目录 + 根目录代码/文档；逐个产出候选文件。"""
    for pattern in ("*.py", "*.md", "*.toml"):
        yield from sorted(base.glob(pattern))
    for rel in _SEARCH_DIRS:
        top = base / rel
        if not top.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(top):
            dirnames[:] = [d for d in dirnames
                           if d not in _SKIP_DIRS and not d.startswith(".")]
            for name in sorted(filenames):
                yield Path(dirpath) / name


def search_project(query: str, limit: int = 20, root: Path | None = None) -> str:
    base = _safe_root(root)
    q = (query or "").strip()
    if not q:
        return _pack("error", error="必须提供检索词")
    hits, scanned, total_bytes = [], 0, 0
    limit = max(1, int(limit))
    pattern = re.compile(re.escape(q), re.I)
    truncated = False
    for path in _search_targets(base):
        if len(hits) >= limit:
            break
        if scanned >= _MAX_SEARCH_FILES or total_bytes >= _MAX_SEARCH_BYTES:
            truncated = True
            break
        if path.suffix not in _TEXT_SUFFIX:
            continue
        try:
            size = path.stat().st_size
            if size > _MAX_SEARCH_FILE_BYTES:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        scanned += 1
        total_bytes += size
        for no, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                hits.append({"path": str(path.relative_to(base)), "line": no,
                             "text": line.strip()[:240]})
                break
    if not hits:
        return _pack("not_found", missing=[f"{q!r} 未命中（已扫描 {scanned} 个文本文件）"],
                     source=[str(base)])
    notes = [f"已扫描 {scanned} 个文本文件，命中 {len(hits)} 条"] if truncated else []
    return _pack("ok", hits, sorted({h["path"] for h in hits}), notes)


def read_project_source(path: str, start_line: int = 1, max_lines: int = 200,
                        root: Path | None = None) -> str:
    base = _safe_root(root)
    target = (base / path).resolve()
    if not target.is_relative_to(base):
        return _pack("error", error="路径越界，已拒绝")
    if target.suffix not in _TEXT_SUFFIX:
        return _pack("error", error=f"不允许读取 {target.suffix} 类型")
    if not target.is_file():
        return _pack("not_found", missing=[str(path)])
    if target.stat().st_size > _MAX_READ_BYTES:
        return _pack("error", error="文件过大，请改用 search_project 定位")
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(1, int(start_line))
    end = min(len(lines), start + max(1, int(max_lines)) - 1)
    body = [{"line": n, "text": lines[n - 1][:400]} for n in range(start, end + 1)]
    return _pack("ok", {"path": str(target.relative_to(base)), "start": start,
                        "end": end, "total_lines": len(lines), "lines": body},
                 [str(target)], [] if end >= len(lines) else ["内容未读完，用 start_line 续读"])


# ---------------------------------------------------------------- 运行态
_RUNTIME_FILES = ("certalpha/research_chat.py", "certalpha/hermes_bridge.py",
                  "certalpha/project_readonly.py", "certalpha/chat_workflow.py",
                  "scripts/workspace_server.py", "webapp-ui/dist/index.html")


def _listening_pid(port: int) -> int | None:
    """从 netstat 找监听指定端口的 PID（只读）。"""
    try:
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True,
                             text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[1].endswith(f":{port}") and parts[3].upper() == "LISTENING":
            try:
                return int(parts[4])
            except ValueError:
                continue
    return None


def _process_start(pid: int) -> tuple[datetime | None, str]:
    """取进程创建时间与命令行；取不到就返回 (None, '')，不猜。"""
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"$p=Get-CimInstance Win32_Process -Filter \"ProcessId={pid}\"; "
             "if($p){$p.CreationDate.ToString('yyyy-MM-dd HH:mm:ss'); $p.CommandLine}"],
            capture_output=True, text=True, timeout=25).stdout
    except (OSError, subprocess.SubprocessError):
        return None, ""
    lines = [x for x in out.splitlines() if x.strip()]
    if not lines:
        return None, ""
    start = None
    try:
        start = datetime.strptime(lines[0].strip()[:19], "%Y-%m-%d %H:%M:%S")
    except ValueError:
        pass
    return start, (lines[1].strip() if len(lines) > 1 else "")


def _runtime_verdict(start: datetime | None,
                     files: list[tuple[str, datetime | None]]) -> dict:
    stale, fresh, unknown = [], [], []
    for rel, mtime in files:
        if start is None or mtime is None:
            unknown.append(rel)
        elif mtime > start:
            stale.append(rel)
        else:
            fresh.append(rel)
    return {"stale": stale, "fresh": fresh, "unknown": unknown}


def get_runtime_evidence(port: int = 8600, root: Path | None = None) -> str:
    """当前服务进程的运行证据：监听 PID、启动时间与关键文件修改时间的对比。

    判定边界：mtime 晚于启动时间只能说明“启动后文件被改过”；若该模块在启动时
    已被导入，则运行进程用的是旧版本。本工具不声称一定已生效，只给出对比结果。
    """
    base = _safe_root(root)
    pid = _listening_pid(int(port))
    if pid is None:
        return _pack("not_found", missing=[f"端口 {port} 无监听进程"], source=[str(base)])
    start, command = _process_start(pid)
    files = []
    for rel in _RUNTIME_FILES:
        path = base / rel
        if path.is_file():
            files.append((rel, datetime.fromtimestamp(path.stat().st_mtime)))
    verdict = _runtime_verdict(start, files)
    missing = [] if start else ["无法读取进程创建时间，不能判定新旧"]
    if verdict["stale"]:
        missing.append("以下文件在启动后被修改，运行进程可能仍是旧版本：" +
                       "、".join(verdict["stale"]))
    return _pack("ok", {
        "port": int(port), "pid": pid,
        "start": start.isoformat(sep=" ") if start else None,
        "command": command[:300],
        "files": [{"path": rel, "mtime": mtime.isoformat(sep=" ")}
                  for rel, mtime in files],
        "verdict": verdict,
    }, [f"pid={pid}"], missing)
