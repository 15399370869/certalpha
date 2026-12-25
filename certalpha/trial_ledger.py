"""跨进程试验台账。试验编号、尝试次数和观测条数分别核算。
历史行保持原样，旧冲突按原始行号区分。先同步事件，再更新可重建的计数检查点。
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
import math
import json
import os
import tempfile
import time
import uuid
from pathlib import Path

from .task_control import file_lock
from ._paths import LOCKS_DIR, TRIAL_LEDGER_FILE

TRIAL_EVENTS_FILE = os.path.join(LOCKS_DIR, "trial_events.jsonl")


class LedgerError(RuntimeError):
    """No research result may be published after an incomplete ledger operation."""


@contextmanager
def _locked():
    try:
        with file_lock(TRIAL_EVENTS_FILE, timeout=30) as acquired:
            if not acquired:
                raise LedgerError("试验台账锁超时，已停止写入")
            yield
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        raise LedgerError(f"试验台账读写失败，证据不完整：{exc}") from exc


def _atomic_write_json(p, payload):
    target = Path(p)
    target.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile("w", dir=target.parent, prefix=target.name + ".",
                                         encoding="utf-8", delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _stamp(path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def _rows(path):
    with path.open("rb") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.endswith(b"\n"):
                raise LedgerError(f"{path.name} 第 {line_no} 行未完整落盘，已停止追加")
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise LedgerError(f"{path.name} 第 {line_no} 行损坏") from exc
            if (not isinstance(row, dict) or type(row.get("trial_id")) is not int
                    or row["trial_id"] < 0 or not isinstance(row.get("event_type"), str)
                    or not row["event_type"]):
                raise LedgerError(f"{path.name} 第 {line_no} 行试验标识无效")
            yield line_no, row


@lru_cache(maxsize=16)
def _archive_max(path, stamp):
    # Cleanup backups reserve IDs, but never reintroduce removed trials into DSR.
    return max((r["trial_id"] for _, r in _rows(path)), default=0)


def _counter(path):
    if _stamp(path) is None:
        return {}
    try:
        obj = json.loads(path.read_bytes())
    except ValueError as exc:
        raise LedgerError("试验计数文件损坏，禁止归零或继续追加") from exc
    if not isinstance(obj, dict) or type(obj.get("count")) is not int or obj["count"] < 0:
        raise LedgerError("试验计数无效")
    for key in ("high_water", "attempts", "journal_bytes"):
        if key in obj and (type(obj[key]) is not int or obj[key] < 0):
            raise LedgerError("试验计数检查点无效")
    return obj


class _Journal:
    def __init__(self, path, stamp):
        self.path = path
        self.stamp = stamp
        self.events = []
        self.lines = []
        self.entries = {}
        self.observed = {}
        self.keys = set()
        self.high = self.attempts = 0
        self.unresolved = []
        if stamp:
            for line_no, event in _rows(path):
                self.add(event, line_no)

    def add(self, event, line_no):
        ident = event["trial_id"]
        self.high = max(self.high, ident)
        modern = event.get("ledger_version") == 2
        if modern and (not isinstance(event.get("trial_key"), str) or not event["trial_key"]
                       or type(event.get("attempt_count")) is not int or event["attempt_count"] < 1):
            raise LedgerError(f"试验 {ident} 缺少有效关联标识或计数")
        if event["event_type"] != "icir_observed":
            if ident in self.entries and (modern or self.entries[ident][0].get("ledger_version") == 2):
                raise LedgerError(f"新版试验编号 {ident} 重复")
            self.attempts += 1
            event.setdefault("trial_key", f"legacy:{ident}:{line_no}")
            if event["trial_key"] in self.keys:
                raise LedgerError(f"试验 {ident} 的关联标识重复")
            self.keys.add(event["trial_key"])
            self.entries.setdefault(ident, []).append(event)
        else:
            if modern and (type(event.get("icir")) not in (float, int) or not math.isfinite(event["icir"])):
                raise LedgerError(f"试验 {ident} 的 ICIR 无效")
            parents = self.matches(event)
            if len(parents) == 1:
                key = parents[0]["trial_key"]
                if event.get("trial_key", key) != key:
                    raise LedgerError(f"试验 {ident} 的观测绑定错误")
                if key in self.observed and (modern or self.observed[key].get("ledger_version") == 2):
                    raise LedgerError(f"试验 {ident} 的观测记录重复")
                event["trial_key"] = key
                self.observed[key] = event
            elif event.get("ledger_version") == 2:
                raise LedgerError(f"试验 {ident} 的观测没有唯一父记录")
            else:
                self.unresolved.append(dict(line=line_no, trial_id=ident,
                                            factor_id=event.get("factor_id"), ts=event.get("ts")))
                event["binding_status"] = "unresolved"
        self.lines.append(line_no)
        self.events.append(event)

    def matches(self, event):
        return [p for p in self.entries.get(event["trial_id"], ())
                if all(not p.get(k) or not event.get(k) or p[k] == event[k]
                       for k in ("factor_id", "ast_hash", "protocol_hash", "campaign_id"))]

    def append(self, event):
        data = (json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n").encode()
        with self.path.open("ab") as stream:
            if stream.write(data) != len(data):
                raise LedgerError("试验事件未完整写入")
            stream.flush()
            os.fsync(stream.fileno())
        self.add(deepcopy(event), (self.lines[-1] if self.lines else 0) + 1)
        self.stamp = _stamp(self.path)


_cached = None


def _state():
    """Called under the journal lock. A synced event survives a lost counter update."""
    global _cached
    path = Path(TRIAL_EVENTS_FILE).resolve()
    stamp = _stamp(path)
    if _cached is None or _cached.path != path or _cached.stamp != stamp:
        _cached = _Journal(path, stamp)
    journal = _cached
    saved = _counter(Path(TRIAL_LEDGER_FILE))
    if ((stamp[1] if stamp else 0) < saved.get("journal_bytes", 0)
            or journal.attempts < saved.get("attempts", 0)
            or (saved.get("count") and not journal.attempts)):
        raise LedgerError("试验事件缺失或被截断，需核对备份")
    archives = {p.name: _archive_max(p, _stamp(p))
                for p in path.parent.glob(path.stem + ".*.jsonl.bak")}
    high = max(journal.high, saved.get("high_water", 0), saved.get("count", 0),
               max(archives.values(), default=0))
    count = max(journal.attempts, saved.get("count", 0))
    if journal.events:
        count = max(count, journal.events[-1].get("attempt_count", 0))
    return journal, saved, archives, high, count


def audit(*, trace=False):
    """Read-only reconciliation, including a non-destructive legacy conflict index."""
    with _locked():
        journal, saved, archives, high, count = _state()
        conflicts = {str(k): [e["trial_key"] for e in rows]
                     for k, rows in journal.entries.items() if len(rows) > 1}
        stored = saved.get("count", 0)
        unresolved = journal.unresolved
        if trace and unresolved:
            from .ledger_review import trace_observations
            unresolved = trace_observations(journal)
        return dict(stored_count=stored, attempt_count=journal.attempts,
                    observation_count=len(journal.events)-journal.attempts,
                    effective_count=count, count_delta=journal.attempts-stored,
                    active_max_id=journal.high, archive_max_ids=archives, next_trial_id=high+1,
                    duplicate_ids=len(conflicts), conflicts=conflicts,
                    unbound_observations=len(journal.unresolved),
                    unresolved_observations=deepcopy(unresolved),
                    checkpoint_current=stored == count and saved.get("high_water", 0) >= high)


def reconcile_checkpoint():
    """Rebuild only the derived counter, never edit or renumber historical rows."""
    with _locked():
        journal, saved, _, high, count = _state()
        update = dict(saved, count=count, attempts=journal.attempts, high_water=high,
                      journal_bytes=journal.stamp[1] if journal.stamp else 0)
        if update != saved:
            _atomic_write_json(TRIAL_LEDGER_FILE, update)
        return update


def read_count() -> int:
    with _locked():
        return _state()[-1]


def read_events(limit: int | None = None) -> list[dict]:
    """Return independent copies in append order, including legacy row identities."""
    with _locked():
        rows = _state()[0].events
        return deepcopy(rows if limit is None else rows[-limit:] if limit > 0 else [])


def _protocol_hashes() -> dict:
    """尽力取 code/data manifest hash(失败不阻塞事件写入)。"""
    out = {"code_manifest_hash": "", "data_manifest_hash": ""}
    try:
        from ._paths import CACHE_DIR
        from .manifests import code_manifest_hash, data_manifest_hash
        out["code_manifest_hash"] = code_manifest_hash()
        out["data_manifest_hash"] = data_manifest_hash(CACHE_DIR)
    except Exception:  # noqa: BLE001
        pass
    return out


def current_manifest_hashes() -> tuple[str, str]:
    """P1-4: 当前 code/data manifest hash(code_hash, data_hash); 缺失为空串。"""
    h = _protocol_hashes()
    return h.get("code_manifest_hash", "") or "", h.get("data_manifest_hash", "") or ""


def increment(label: str = "", event_type: str = "trial",
              factor_id: str = "", family_id: str = "",
              parent_trial_id: int | None = None,
              seed: int | None = None,
              protocol_hash: str = "", campaign_id: str = "",
              ast_hash: str = "", model_meta: dict | None = None,
              trial_kind: str = "exploration",
              is_retry: bool = False, is_confirmatory: bool = False,
              selection_reason: str = "") -> int:
    """Append one attempt and return its unique ID. Use read_count() for budgets."""
    if not isinstance(event_type, str) or not event_type or event_type == "icir_observed":
        raise LedgerError("无效试验事件类型")
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    hashes = _protocol_hashes()
    event = {
        "ledger_version": 2, "trial_key": uuid.uuid4().hex,
        "event_type": event_type,
        "label": label,
        "factor_id": factor_id,
        "family_id": family_id,
        "parent_trial_id": parent_trial_id,
        "candidate_hash": uuid.uuid4().hex[:16],   # 该次候选实例指纹(演示级)
        "ast_hash": ast_hash,                       # R2: 候选规范 AST 指纹
        "protocol_hash": protocol_hash,             # R2: 研究协议指纹
        "campaign_id": campaign_id,                 # R2: campaign 标识
        "seed": seed,
        "workdir_hash": "",
        "ts": now,
        "model_meta": model_meta or {},             # R3: provider/model/temperature/prompt_hash 留痕
        "trial_kind": trial_kind,                   # P2-5: 研究预算构成
        "is_retry": is_retry,
        "is_confirmatory": is_confirmatory,
        "selection_reason": selection_reason,
        **hashes,
    }
    with _locked():
        journal, _, _, high, count = _state()
        ident = high + 1
        event.update(trial_id=ident, attempt_count=count+1)
        journal.append(event)
        try:
            _atomic_write_json(TRIAL_LEDGER_FILE, dict(
                count=count+1, attempts=journal.attempts, high_water=ident,
                journal_bytes=journal.stamp[1], last_incremented_at=now,
                last_incremented_by=label))
        except OSError as exc:
            raise LedgerError(f"试验 {ident} 已写入事件，但计数更新失败，禁止重复提交") from exc
        return ident


def sync_n_trials(current_n_trials: int) -> int:
    """把全局 ledger 同步到 n_trials_shared(取较大值, 防已用实例被新实例覆盖降低)。"""
    g = read_count()
    return max(int(current_n_trials), g)


def append_observation(factor_id: str, icir: float,
                       family_id: str = "", seed: int | None = None,
                       trial_id: int | None = None,
                       protocol_hash: str = "", campaign_id: str = "",
                       ast_hash: str = "",
                       model_meta: dict | None = None) -> None:
    """F1/R2: 把某候选的 ICIR 观测追加为 append-only 事件(供 DSR 横截面估计)。

    与 increment 的区别: **不增加 trial 计数**——icir_observed 是同一 trial
    的观测结果补充(该 trial 已在 process 入口 increment 过)。
    R2: 绑定 protocol_hash/campaign_id/ast_hash, 使 read_icir_series 可按
    协议/campaign 过滤, 避免跨 campaign 混用 SR/ICIR 分布。
    """
    if (type(trial_id) is not int or trial_id < 1 or isinstance(icir, bool)
            or not isinstance(icir, (int, float)) or not math.isfinite(icir)):
        raise LedgerError("观测必须提供有效试验编号及有限 ICIR")
    hashes = _protocol_hashes()
    event = {
        "trial_id": trial_id,
        "event_type": "icir_observed",
        "label": factor_id,
        "factor_id": factor_id,
        "family_id": family_id,
        "icir": float(icir),
        "ast_hash": ast_hash,
        "protocol_hash": protocol_hash,
        "campaign_id": campaign_id,
        "seed": seed,
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_meta": model_meta or {},             # R3: provider/model/temperature/prompt_hash 留痕
        **hashes,
    }
    with _locked():
        journal, _, _, _, count = _state()
        parents = journal.entries.get(trial_id, [])
        if len(parents) != 1 or not journal.matches(event):
            raise LedgerError(f"试验 {trial_id} 不存在、编号冲突或观测口径不符")
        parent = parents[0]
        for field in ("ast_hash", "protocol_hash", "campaign_id", "factor_id"):
            if not event[field]:
                event[field] = parent.get(field, "")
        key = parent["trial_key"]
        old = journal.observed.get(key)
        if old:
            if all(old.get(k) == event[k] for k in ("icir","factor_id","protocol_hash","campaign_id","ast_hash")):
                return
            raise LedgerError(f"试验 {trial_id} 已有不同的 ICIR 观测")
        event.update(trial_key=key, ledger_version=2, attempt_count=count)
        journal.append(event)


def prior_trials_for(ast_hash: str, protocol_hash: str = "") -> list[dict]:
    """按 ast_hash 查历史试验事件(最新在前), 供运行前去重判定。

    同一候选(表达式语义归一化后)重复运行会虚增 DSR 的 n_trials 并浪费算力,
    调用方在正式执行前应先用本函数判定是否命中历史试验。返回该候选的全部
    事件(process_entry / icir_observed / 各失败事件); protocol_hash 非空时
    进一步过滤到同一研究协议。
    """
    with _locked():
        return [deepcopy(e) for e in reversed(_state()[0].events)
                if e.get("binding_status") != "unresolved" and e.get("ast_hash") == ast_hash
                and (not protocol_hash or e.get("protocol_hash") == protocol_hash)]


def read_icir_series(protocol_hash: str | None = None,
                     campaign_id: str | None = None,
                     code_manifest_hash: str | None = None,
                     data_manifest_hash: str | None = None,
                     dedup_by_ast: bool = True) -> list[float]:
    """F1/R2/P1-4: 读 icir_observed 事件的 ICIR 横截面(DSR trials_sr_std 估计用)。

    P1-4: DSR 候选总体必须同时按 code_manifest_hash / data_manifest_hash /
    protocol_hash / campaign_id 四字段过滤 —— 不同代码版本、数据版本或研究
    协议的候选混入同一 DSR 总体会导致多重检验被过度惩罚或错误放宽。
    dedup_by_ast: 同一候选(ast_hash)重复运行只算一次 —— 否则重跑会高估
    DSR 横截面样本数(把同一候选的重复观测当多个独立试验)。
    """
    seen: set[str] = set()
    out: list[float] = []
    for e in read_events():
        if e.get("event_type") != "icir_observed":
            continue
        if e.get("binding_status") == "unresolved" or e.get("icir") is None:
            continue
        ic = float(e["icir"])
        if not math.isfinite(ic):
            continue
        if protocol_hash and e.get("protocol_hash") != protocol_hash:
            continue
        if campaign_id and e.get("campaign_id") != campaign_id:
            continue
        # V8 修复: 事件缺 code/data hash(ledger_backfill 导入的历史回填)时放行,
        # 仅当事件显式携带**不同**版本 hash 才排除。协议域(protocol_hash)仍是
        # 第一隔离单位; 此前"字段缺失即排除"使回填的 19k 观测对 DSR 不可见,
        # confirm 永远拿常数默认 0.5 → inconclusive。
        if code_manifest_hash and e.get("code_manifest_hash") not in (None, "", code_manifest_hash):
            continue
        if data_manifest_hash and e.get("data_manifest_hash") not in (None, "", data_manifest_hash):
            continue
        if dedup_by_ast and e.get("ast_hash"):
            if e["ast_hash"] in seen:
                continue
            seen.add(e["ast_hash"])
        out.append(ic)
    return out
