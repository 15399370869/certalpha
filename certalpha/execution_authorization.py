# -*- coding: utf-8 -*-
"""P9-9 能力级授权 (capability grants) + 一次性 token 账本 — E4 强化版.

E4 升级点 (用户推进序 2026-09-28, 不改协议字节):
  1) 能力拆分 A/B — outer scope = 两档独立能力:
       A) outer_manifest_attest       输入清单逐项哈希核证
       B) outer_execution_postprocess  执行结果事后加工
     互不推导: 持 A 不推 B、持 B 不推 A; 每档单独 token、单独钉值、单独烧录。
     多能力 scope 调 authorize_scope 必须显式 capability= (fail-closed),
     否则拒绝并列全部候选能力名。
  2) canonical token 全哈希:
       * 钉值字段 = gates_authorization.capability_token_sha256
         = {capability: sha256(token) 全 64 位 hex}; 比较用 hmac.compare_digest 全等;
       * 旧式 scope_token_sha256_prefix (前缀钉) 不再接受 — 出现即显式拒绝;
       * 账本指纹 = sha256(token) 全 64 位 (不再截断 16 位);
       * canonical_token_payload/canonical_token_string 提供规范化载荷
         (scope/capability/protocol_sha256/nonce): json sort_keys + 紧凑分隔符,
         token_sha256 对规范字节全哈希。
  3) 账本工程化 (锁/CAS/状态机/原子 append):
       * 文件锁 <ledger>.lock: O_CREAT|O_EXCL 独占; 超时 → AuthDenied (fail-closed);
         锁陈旧 (>LOCK_STALE_S, 持有者崩溃) 才可回收;
       * 状态机 ∅ → AUTHORIZED → STARTED → PUBLISHED → CONSUMED:
         AUTHORIZED 可重入 (崩溃后重新授权留痕), 其余非法转移 → AuthDenied;
         read_ledger 校验事件序, 乱序/损坏 fail-closed;
       * CAS: 状态读取-校验-写入在同一把锁内, 并发双 STARTED 只允许一个成功;
       * 原子 append: 锁内整行一次写入 (写全循环) + fsync, 无部分行。
  4) 回滚方案随之修订为「已发布结果不可删」(P0-6, 见
     docs/execution_candidate_rollback_plan_v1.md)。

安全约定 (不变):
  * 账本只存 token 的 sha256 全哈希指纹, 永不落 token 原文;
  * 账本行损坏 (非 JSON) → 拒绝 (fail-closed, 不静默跳过);
  * 协议无授权/无钉值 → 真实 scope 一律拒绝 (现状 gates_authorization=null → 全拒);
  * 全部路径由调用方注入, 模块零绝对路径、零网络 (M5/M8)。
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

# scope → 所需 capability 元组。名字本身就是授权语义的收窄:
# outer 双档 (A 核证 / B 事后加工) 显式拆开, 互不推导;
# holdout/final 读取是独立能力, 亦互不推导。
CAPABILITY_ATTEST = "outer_manifest_attest"
CAPABILITY_POSTPROCESS = "outer_execution_postprocess"

CAPABILITY_FOR_SCOPE: dict[str, tuple[str, ...]] = {
    "synthetic": ("synthetic_run",),
    "outer": (CAPABILITY_ATTEST, CAPABILITY_POSTPROCESS),
    "holdout": ("holdout_read",),
    "final": ("final_read",),
}

# 账本中一旦出现这些事件, token 即视为已消费, 再授权一律拒绝。
# AUTHORIZED 不在燃烧集合: 授权登记后进程崩溃可重新走授权 (审计留痕),
# 但 STARTED 之后不可重跑 — 一次性语义从"开始执行"起生效。
BURN_EVENTS: tuple[str, ...] = ("STARTED", "PUBLISHED", "CONSUMED")

LEDGER_EVENTS: tuple[str, ...] = ("AUTHORIZED", "STARTED", "PUBLISHED", "CONSUMED")

# 合法状态转移 (CAS 判据)。key = 当前状态 (None = 该 token 尚无事件)。
LEGAL_TRANSITIONS: dict[str | None, frozenset[str]] = {
    None: frozenset({"AUTHORIZED"}),
    "AUTHORIZED": frozenset({"AUTHORIZED", "STARTED"}),
    "STARTED": frozenset({"PUBLISHED"}),
    "PUBLISHED": frozenset({"CONSUMED"}),
    "CONSUMED": frozenset(),
}

LEDGER_NAME = "execution_score_once.jsonl"
LOCK_TIMEOUT_S = 10.0      # 默认锁等待上限 (秒), 超时 fail-closed
LOCK_STALE_S = 120.0       # 锁年龄超此值视为持有者崩溃, 可回收


class AuthDenied(Exception):
    """授权拒绝。消息以 G13 拒绝 开头, 调用方转译为 SystemExit。"""


def required_capability(kind: str, capability: str | None = None) -> str:
    """scope 所需 capability; 未知 kind / 多能力未显式指定 → AuthDenied。

    多能力 scope (outer) 必须显式 capability= — A/B 独立授权, 互不推导,
    不允许调用方"默认就当其中一个" (库层强制, CLI 层的默认映射在 resolve_scope)。
    """
    caps = CAPABILITY_FOR_SCOPE.get(kind)
    if caps is None:
        raise AuthDenied(f"G13 拒绝: scope 外 kind={kind!r}")
    if capability is None:
        if len(caps) == 1:
            return caps[0]
        raise AuthDenied(
            f"G13 拒绝: scope={kind} 为多能力独立授权 "
            f"({', '.join(caps)}) — 须显式指定 capability, 互不推导")
    if capability not in caps:
        raise AuthDenied(
            f"G13 拒绝: capability {capability!r} 不属 scope={kind} "
            f"(允许: {', '.join(caps)})")
    return capability


def canonical_token_payload(*, scope: str, capability: str,
                            protocol_sha256: str, nonce: str) -> dict[str, str]:
    """规范化 token 载荷 (授权侧构造用): 四字段缺一即 ValueError。"""
    payload = {"scope": scope, "capability": capability,
               "protocol_sha256": protocol_sha256, "nonce": nonce}
    for key, val in payload.items():
        if not isinstance(val, str) or not val:
            raise ValueError(f"canonical token 字段非法: {key}={val!r}")
    return payload


def canonical_token_bytes(payload: Mapping[str, Any]) -> bytes:
    """载荷 → 规范字节: json sort_keys + 紧凑分隔符 + ensure_ascii。"""
    return json.dumps(dict(payload), sort_keys=True,
                      separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def canonical_token_string(payload: Mapping[str, Any]) -> str:
    """规范 token 串 = 规范字节的 utf-8 文本 (sha256(该串) 即规范字节哈希)。"""
    return canonical_token_bytes(payload).decode("utf-8")


def token_sha256(token: str | None) -> str:
    """token 原文 → sha256 全 64 位 hex (钉值与账本指纹共用)。"""
    if not token:
        raise AuthDenied("G13 拒绝: 缺显式 scope token")
    return hashlib.sha256(str(token).encode("utf-8")).hexdigest()


def token_fingerprint(token: str | None) -> str:
    """账本指纹 = token 的 sha256 全 64 位 (E4: 不再截断; 兼容旧函数名)。"""
    return token_sha256(token)


def ledger_path_default(repo_root: Path) -> Path:
    """默认账本位置: <repo>/docs/execution_score_once.jsonl (入版本库, 可审计)。"""
    return Path(repo_root) / "docs" / LEDGER_NAME


# --------------------------------------------------------------------------- #
# 账本: 文件锁 → 读 (损坏 fail-closed) → 状态机校验 → CAS → 原子写
# --------------------------------------------------------------------------- #
def _parse_lines(p: Path) -> list[dict]:
    """整文件逐行解析: 任一行非 JSON → AuthDenied (fail-closed)。"""
    if not p.exists():
        return []
    out: list[dict] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except ValueError as exc:
            raise AuthDenied(
                f"G13 拒绝: 账本行损坏 fail-closed ({p.name}: {exc})") from exc
    return out


def _events_for(rows: list[dict], fingerprint: str) -> list[dict]:
    return [r for r in rows if str(r.get("token_fingerprint")) == fingerprint]


def _state_of(events: list[dict]) -> str | None:
    """按状态机走一遍事件序; 乱序 → AuthDenied (账本事件序损坏 fail-closed)。"""
    state: str | None = None
    for ev in events:
        name = ev.get("event")
        if name not in LEGAL_TRANSITIONS[state]:
            raise AuthDenied(
                f"G13 拒绝: 账本事件序损坏 fail-closed "
                f"(状态 {state or '∅'} 不可到 {name!r})")
        state = name
    return state


@contextmanager
def _ledger_lock(p: Path, timeout_s: float) -> Iterator[None]:
    """O_EXCL 独占锁: 超时 → AuthDenied; 陈旧锁 (崩溃) 超 LOCK_STALE_S 才回收。"""
    lock = Path(str(p) + ".lock")
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except (FileExistsError, PermissionError):
            # Windows: 持有者 open-close 窗口期共享违例 → EACCES (非 EEXIST);
            # 视同"他人持锁"轮询; 真 ACL 故障最终走锁超时 fail-closed。
            try:
                age = time.time() - lock.stat().st_mtime
                if age > LOCK_STALE_S:
                    lock.unlink()
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                raise AuthDenied(
                    f"G13 拒绝: 账本锁超时 ({timeout_s}s) — fail-closed, 未写入")
            time.sleep(0.02)
            continue
        try:
            os.write(fd, str(os.getpid()).encode("utf-8"))
        finally:
            os.close(fd)
        break
    try:
        yield
    finally:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def read_ledger(ledger_path: Path, fingerprint: str,
                *, lock_timeout_s: float = LOCK_TIMEOUT_S) -> list[dict]:
    """读取该 token 指纹的全部事件 (锁内读, 防撕裂)。

    文件不存在 → 空 (不建文件、不建锁); 行损坏 / 事件序非法 → AuthDenied。
    """
    p = Path(ledger_path)
    if not p.exists():
        return []
    with _ledger_lock(p, lock_timeout_s):
        events = _events_for(_parse_lines(p), fingerprint)
        _state_of(events)          # 乱序即拒 (fail-closed)
    return events


def append_ledger(ledger_path: Path, event: str, fingerprint: str,
                  *, lock_timeout_s: float = LOCK_TIMEOUT_S,
                  **extra) -> dict:
    """追加一条生命周期事件 (锁内 CAS + 整行原子写 + fsync)。返回写入记录。

    顺序: 事件名合法 (ValueError) → 锁 → 整文件解析 (损坏拒) →
    状态机转移校验 (非法 → AuthDenied, 不写) → 单次整行写入。
    并发下同一 token 的第二个 STARTED 在状态机处被拒 (单一胜者)。
    """
    if event not in LEDGER_EVENTS:
        raise ValueError(f"未知账本事件: {event!r}")
    p = Path(ledger_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with _ledger_lock(p, lock_timeout_s):
        state = _state_of(_events_for(_parse_lines(p), fingerprint))
        if event not in LEGAL_TRANSITIONS[state]:
            raise AuthDenied(
                f"G13 拒绝: 账本非法状态转移 {state or '∅'} → {event} "
                f"(一次性状态机: 该 token 不可重放/倒退)")
        rec = {
            "event": event,
            "token_fingerprint": fingerprint,
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **extra,
        }
        blob = (json.dumps(rec, sort_keys=True,
                           ensure_ascii=True) + "\n").encode("utf-8")
        fd = os.open(p, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            off = 0
            while off < len(blob):
                off += os.write(fd, blob[off:])
            os.fsync(fd)
        finally:
            os.close(fd)
    return rec


def authorize_scope(kind: str, token: str | None, protocol: dict,
                    *, capability: str | None = None,
                    ledger_path: Path | None = None,
                    lock_timeout_s: float = LOCK_TIMEOUT_S) -> dict:
    """能力级授权判定。通过 → 授权记录 dict; 拒绝 → AuthDenied (fail-closed)。

    顺序: kind 合法 + capability 解析 (多能力须显式) → synthetic 直放 →
          explicitly_denied 拒 → authorized_capabilities 缺/不含 → token 存在 →
          capability_token_sha256 全哈希钉值全等 → 账本未燃烧。
    A/B 互不推导: 每档能力用各自的 token 与钉值, 持其一不推其二。
    """
    cap = required_capability(kind, capability)
    if kind == "synthetic":
        return {"scope": kind, "capability": cap, "mode": "unrestricted-synthetic"}

    boundary = protocol.get("boundary") or {}
    denied = boundary.get("explicitly_denied") or []
    if cap in denied:
        raise AuthDenied(
            f"G13 拒绝: capability {cap} 在协议 boundary.explicitly_denied 中")

    granted = boundary.get("authorized_capabilities")
    if not isinstance(granted, list) or cap not in granted:
        raise AuthDenied(
            f"G13 拒绝: 协议 boundary 未授权 capability {cap} "
            f"(需 amendments 登记 boundary.authorized_capabilities + "
            f"gates_authorization.capability_token_sha256)")

    if not token:
        raise AuthDenied(f"G13 拒绝: {kind} 加载缺显式 scope token")

    gates = protocol.get("gates_authorization") or {}
    if gates.get("scope_token_sha256_prefix") is not None:
        raise AuthDenied(
            "G13 拒绝: 旧式前缀钉 gates_authorization."
            "scope_token_sha256_prefix 不再接受 — E4 起只认 "
            "capability_token_sha256 全哈希")
    pins = gates.get("capability_token_sha256")
    if not isinstance(pins, dict):
        raise AuthDenied(
            "G13 拒绝: 协议缺 gates_authorization.capability_token_sha256 "
            "(每 capability 一个 sha256(token) 全64位钉值)")
    pin = pins.get(cap)
    if not isinstance(pin, str) or len(pin) != 64 or \
            any(c not in "0123456789abcdef" for c in pin):
        raise AuthDenied(
            f"G13 拒绝: capability {cap} 钉值格式非法 (须 sha256 全64位hex)")
    if not hmac.compare_digest(token_sha256(token), pin):
        raise AuthDenied(
            f"G13 拒绝: scope token 与 capability {cap} 钉值不符 (全哈希全等比对)")

    fingerprint = token_sha256(token)
    if ledger_path is not None:
        for ev in read_ledger(ledger_path, fingerprint,
                              lock_timeout_s=lock_timeout_s):
            if ev.get("event") in BURN_EVENTS:
                raise AuthDenied(
                    f"G13 拒绝: token 已消费 (账本 {ev['event']} @ "
                    f"{ev.get('ts_utc', '?')}), 一次性不可重放")

    return {"scope": kind, "capability": cap, "token_fingerprint": fingerprint,
            "mode": "capability-granted"}


__all__ = ["CAPABILITY_FOR_SCOPE", "CAPABILITY_ATTEST", "CAPABILITY_POSTPROCESS",
           "BURN_EVENTS", "LEDGER_EVENTS", "LEGAL_TRANSITIONS", "LEDGER_NAME",
           "LOCK_TIMEOUT_S", "LOCK_STALE_S", "AuthDenied",
           "required_capability", "canonical_token_payload",
           "canonical_token_bytes", "canonical_token_string",
           "token_sha256", "token_fingerprint", "ledger_path_default",
           "read_ledger", "append_ledger", "authorize_scope"]
