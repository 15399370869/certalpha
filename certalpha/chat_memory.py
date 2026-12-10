"""长期记忆与对话摘要的本地存储。

两条原则:
1. 原文是依据, 记忆和摘要是索引。删除原文时, 由这里定位派生数据并处理,
   不能让页面显示已删除而后台继续引用。
2. 用户显式要求("记住/以后按这个来")才能直接生效; 模型推测只能以
   candidate 状态存在, 经用户确认后才 active。

存储为独立 JSON 文件(WORKDIR/chat_memory.json, chat_summaries.json),
写入使用 .tmp + replace, 与 chat_sessions.json 相同策略。
"""
from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

KINDS = ("preference", "agreement", "task_state")
STATUSES = ("active", "candidate", "disabled", "superseded", "expired")
SCOPE_PREFIXES = ("global", "session:", "task:")

# 明显凭据不进入长期记忆; 宁可拒绝并说明, 不能靠"稍后过滤"。
_SENSITIVE_RE = re.compile(
    r"(?i)(api[_-]?key|secret|password|passwd|token|密钥|口令|密码)\s*[:=：]"
    r"|\bsk-[A-Za-z0-9_\-]{12,}"
    r"|\bBearer\s+[A-Za-z0-9._\-]{12,}")
MAX_MEMORY_CHARS = 2000
MAX_ITEMS = 500


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _clean(text: str, limit: int) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()[:limit]


def _atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[CHAT] 记忆文件读取失败({path.name}): {type(exc).__name__}: {exc}")
        return {}
    return raw if isinstance(raw, dict) else {}


def _expired(item: dict) -> bool:
    expires = str(item.get("expires_at") or "")
    if not expires:
        return False
    try:
        return datetime.fromisoformat(expires) <= datetime.now(timezone.utc).astimezone()
    except ValueError:
        return False


class MemoryStore:
    """长期记忆: 稳定偏好、研究约定、任务状态。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.RLock()
        raw = _read_json(self.path)
        items = raw.get("items") if isinstance(raw, dict) else None
        self.items: list[dict] = [i for i in (items or []) if isinstance(i, dict) and i.get("id")]

    # -- 持久化 ---------------------------------------------------------
    def _save(self) -> None:
        with self.lock:
            _atomic_write(self.path, {"schema_version": 1, "saved_at": _now(),
                                      "items": self.items[-MAX_ITEMS:]})

    # -- 校验 -----------------------------------------------------------
    @staticmethod
    def validate(text: str, kind: str, scope: str) -> tuple[str, str, str]:
        text = _clean(text, MAX_MEMORY_CHARS)
        if not text:
            raise ValueError("记忆内容不能为空")
        if _SENSITIVE_RE.search(text):
            raise ValueError("内容疑似包含密钥/口令, 长期记忆拒绝保存")
        if kind not in KINDS:
            raise ValueError(f"记忆类型必须是 {KINDS} 之一")
        if not str(scope).startswith(SCOPE_PREFIXES):
            raise ValueError("记忆范围必须是 global / session:<id> / task:<id>")
        return text, kind, str(scope)

    # -- 写入 -----------------------------------------------------------
    def add(self, text: str, *, kind: str = "agreement", scope: str = "global",
            source: dict | None = None, status: str = "active",
            created_by: str = "user", expires_at: str = "",
            note: str = "") -> dict:
        text, kind, scope = self.validate(text, kind, scope)
        if status not in STATUSES:
            raise ValueError(f"状态必须是 {STATUSES} 之一")
        now = _now()
        item = {
            "id": "mem_" + uuid.uuid4().hex[:12],
            "text": text, "kind": kind, "scope": scope, "status": status,
            "created_at": now, "updated_at": now, "created_by": created_by,
            "expires_at": str(expires_at or ""), "note": _clean(note, 200),
            "superseded_by": "",
            "source": {
                "session_id": str((source or {}).get("session_id") or ""),
                "message_ids": [str(x) for x in (source or {}).get("message_ids") or []],
                "note": _clean((source or {}).get("note", ""), 200),
            },
        }
        with self.lock:
            self.items.append(item)
            self._save()
        return dict(item)

    def update(self, mid: str, **fields) -> dict | None:
        allowed = {"text", "kind", "scope", "status", "expires_at", "note"}
        with self.lock:
            for item in self.items:
                if item.get("id") != mid:
                    continue
                clean = {k: v for k, v in fields.items() if k in allowed}
                if "text" in clean or "kind" in clean or "scope" in clean:
                    text, kind, scope = self.validate(
                        clean.get("text", item["text"]),
                        clean.get("kind", item["kind"]),
                        clean.get("scope", item["scope"]))
                    clean.update(text=text, kind=kind, scope=scope)
                if "status" in clean and clean["status"] not in STATUSES:
                    raise ValueError(f"状态必须是 {STATUSES} 之一")
                item.update(clean)
                item["updated_at"] = _now()
                self._save()
                return dict(item)
        return None

    def supersede(self, old_id: str, new_id: str) -> bool:
        """新约定替代旧约定: 旧条目保留为历史, 不再作为当前规则。"""
        with self.lock:
            new = next((i for i in self.items if i.get("id") == new_id), None)
            old = next((i for i in self.items if i.get("id") == old_id), None)
            if new is None or old is None:
                return False
            old.update(status="superseded", superseded_by=new_id, updated_at=_now())
            new.update(supersedes=old_id, updated_at=_now())
            self._save()
            return True

    def set_status(self, mid: str, status: str) -> dict | None:
        return self.update(mid, status=status)

    def delete(self, mid: str) -> bool:
        with self.lock:
            before = len(self.items)
            self.items = [i for i in self.items if i.get("id") != mid]
            if len(self.items) == before:
                return False
            self._save()
            return True

    # -- 读取 -----------------------------------------------------------
    def list(self, *, session_id: str = "", include_inactive: bool = False) -> list[dict]:
        with self.lock:
            out = []
            for item in self.items:
                if not include_inactive and item.get("status") != "active":
                    continue
                if item.get("status") == "active" and _expired(item):
                    continue
                if session_id:
                    scope = str(item.get("scope") or "")
                    if scope.startswith("session:") and scope.split(":", 1)[1] != session_id:
                        continue
                    if scope.startswith("task:"):
                        continue
                out.append({**item, "source": dict(item.get("source") or {})})
            return out

    def relevant(self, session_id: str, query: str = "", *, task_id: str = "",
                 limit: int = 8) -> list[dict]:
        """与当前问题相关的记忆: 全局偏好优先, 其次按关键词命中; 跨会话不串用。"""
        from .chat_context import estimate_tokens  # 复用同一套计量
        with self.lock:
            candidates = []
            for item in self.items:
                if item.get("status") != "active" or _expired(item):
                    continue
                scope = str(item.get("scope") or "global")
                if scope.startswith("session:") and scope.split(":", 1)[1] != session_id:
                    continue
                if scope.startswith("task:") and scope.split(":", 1)[1] != task_id:
                    continue
                candidates.append(item)
            if not candidates:
                return []
            terms = _terms(query)
            ranked = []
            for item in candidates:
                score = len(terms & _terms(item.get("text", "")))
                if item.get("kind") == "preference":
                    score += 2      # 表达偏好默认带入, 但同样注明来源
                ranked.append((score, item))
            ranked.sort(key=lambda pair: (pair[0], str(pair[1].get("updated_at") or "")),
                        reverse=True)
            picked, used = [], 0
            for score, item in ranked:
                cost = estimate_tokens(item.get("text", "")) + 12
                if picked and used + cost > 1200:
                    break
                if score <= 0 and item.get("kind") != "preference":
                    continue
                picked.append(dict(item))
                used += cost
                if len(picked) >= limit:
                    break
            return picked

    # -- 级联 -----------------------------------------------------------
    def forget_session(self, session_id: str) -> list[str]:
        """删除某会话产生的记忆(用户显式选择删除长期记忆时调用)。"""
        removed = []
        with self.lock:
            keep = []
            for item in self.items:
                if str(item.get("source", {}).get("session_id") or "") == session_id:
                    removed.append(item.get("id"))
                else:
                    keep.append(item)
            if removed:
                self.items = keep
                self._save()
        return removed

    def mark_sources_missing(self, message_ids: list[str]) -> list[str]:
        """原文被删除后, 引用它的记忆标为失效(保留条目以便解释, 不再注入)。"""
        wanted = {str(i) for i in message_ids if i}
        touched = []
        if not wanted:
            return touched
        with self.lock:
            for item in self.items:
                refs = {str(x) for x in item.get("source", {}).get("message_ids") or []}
                if refs & wanted and item.get("status") == "active":
                    item["status"] = "disabled"
                    item["note"] = _clean((item.get("note") or "") +
                                          " 来源原文已删除, 自动停用", 200)
                    item["updated_at"] = _now()
                    touched.append(item.get("id"))
            if touched:
                self._save()
        return touched


def _terms(text: str) -> set[str]:
    from .chat_context import _terms as terms  # 共用分词, 避免两套口径
    return terms(text)


class SummaryStore:
    """会话摘要: 版本化保存, 支持回看与按原文失效。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.RLock()
        raw = _read_json(self.path)
        sessions = raw.get("sessions") if isinstance(raw, dict) else None
        self.sessions: dict[str, list[dict]] = {
            str(k): [s for s in (v or []) if isinstance(s, dict)]
            for k, v in (sessions or {}).items()}

    def _save(self) -> None:
        with self.lock:
            _atomic_write(self.path, {"schema_version": 1, "saved_at": _now(),
                                      "sessions": self.sessions})

    def add(self, session_id: str, summary: dict, *, model: str = "",
            task_id: str = "") -> dict:
        session_id = str(session_id)
        with self.lock:
            rows = self.sessions.setdefault(session_id, [])
            version = (max((int(r.get("version", 0)) for r in rows), default=0) + 1)
            item = {
                "id": "sum_" + uuid.uuid4().hex[:12],
                "version": version,
                "created_at": _now(),
                "model": str(model or ""),
                "task_id": str(task_id or ""),
                "sections": {k: str(v) for k, v in (summary.get("sections") or {}).items()},
                "refs": [str(x) for x in summary.get("refs") or []],
                "dropped_refs": [str(x) for x in summary.get("dropped_refs") or []],
                "covered_ids": [str(x) for x in summary.get("covered_ids") or []],
                "chars": int(summary.get("chars") or 0),
            }
            rows.append(item)
            self.sessions[session_id] = rows[-20:]
            self._save()
            return dict(item)

    def latest(self, session_id: str) -> dict | None:
        with self.lock:
            rows = self.sessions.get(str(session_id)) or []
            return dict(max(rows, key=lambda r: int(r.get("version", 0)))) if rows else None

    def list(self, session_id: str) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.sessions.get(str(session_id)) or []]

    def delete(self, session_id: str) -> int:
        with self.lock:
            rows = self.sessions.pop(str(session_id), [])
            if rows:
                self._save()
            return len(rows)

    def invalidate_for_messages(self, message_ids: list[str]) -> list[str]:
        """原文删除后, 覆盖这些消息的摘要整体作废; 返回被删除的摘要ID。"""
        wanted = {str(i) for i in message_ids if i}
        if not wanted:
            return []
        removed = []
        with self.lock:
            for sid, rows in list(self.sessions.items()):
                keep = []
                for row in rows:
                    if wanted & {str(x) for x in row.get("covered_ids") or []} or \
                            wanted & {str(x) for x in row.get("refs") or []}:
                        removed.append(str(row.get("id")))
                    else:
                        keep.append(row)
                if keep:
                    self.sessions[sid] = keep
                else:
                    self.sessions.pop(sid, None)
            if removed:
                self._save()
        return removed
