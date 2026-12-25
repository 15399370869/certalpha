# -*- coding: utf-8 -*-
"""双轨制门禁 — 2026-10-17 裁定照准的 07 实施(探索轨 / 确证轨).

裁定要点(原文见 outputs/.../用户裁定_20261017_四项照准与P0台账先行.md §4):

探索轨 — 允许快速试验与候选生成, 必须:
  * 追加式留痕(hyp_registry.jsonl, 只 append 不改写);
  * 标记 ``exploratory``(不得称正式 OOS 成果);
  * 登记试验预算(exploration_budget) + 已查看数据区间(viewed_windows).

确证轨 — 开跑前必须有冻结合同, 含裁定 14 字段:
  1 假设及预测方向   2 因子表达式+canonical    3 股票池
  4 样本区间与折叠边界 5 数据版本               6 标签定义
  7 预处理规则       8 成本与可交易性规则      9 指标和阈值
 10 失败判据        11 代码/配置/协议/输入数据指纹  12 允许的人工操作
 13 run ID          14 随机种子
  没有合同 → 禁止标记确证 / OOS 成功 / 进入正式因子池(入池=晋升确证证据);
  合同或现场指纹不一致 → 自动阻断(fail-closed);
  改规则必须新合同版本 + 新 run ID, 不回写旧合同(追加式 supersede, 旧字节不变).

时间规则: registered_at 系统赋时(调用方不可指定), 晚于 started_at 一律
RETROSPECTIVE 拒绝(strict: 须 registered_at < started_at).

实现要点
--------
* 注册表 = 追加式 JSONL, 每条带 record_sha256 哈希链(prev 链接), 篡改可检出.
* ``assert_run_entry`` = 入口门禁(未登记/未冻结/迟到/指纹不符 → GateBlocked);
  成功时再追加一条 entry 事件(run 留痕), 入池要求该 entry 存在 —— 即使
  orchestrator 未接线, 未过入口也晋升不了(双保险).
* ``promotion_gate`` = 池侧晋升门禁(pool.try_admit 调用), 无合同 fail-closed 拒绝.
* 注册表路径: 显式参数 > 环境变量 CERTALPHA_HYP_REGISTRY > 主工程
  certalpha_runs/hyp_registry.jsonl(07 关闭条件①的"主工程落地").

坑位备忘
--------
* 时间戳按"朴素本地时间"比较(仓内 generated_at/startedAt 皆如此);
  兼容 'T' 分隔与 tz 后缀, tz-aware 先转本地再比.
* ``code_hash_live()`` 每进程缓存(合同在同进程内冻结/校验自洽; 跨进程
  = 代码变了 → 指纹不匹配 → 正确地 fail-closed).
* 本模块不 import spec/pool(避免环), pool 单向依赖本模块.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

SCHEMA = "dual-track/v1"
ENV_REGISTRY = "CERTALPHA_HYP_REGISTRY"
DEFAULT_REGISTRY = Path(__file__).resolve().parents[1] / "certalpha_runs" / "hyp_registry.jsonl"

TRACKS = ("exploratory", "confirm")

# 裁定 14 字段(键名 = 合同 JSON 键)
CONFIRM_REQUIRED: tuple[str, ...] = (
    "hypothesis",             # 1  假设及预测方向(expected_sign 单列)
    "expected_sign",          # 1  预测方向
    "expression",             # 2  因子表达式
    "canonical_expression",   # 2  canonical expression
    "universe",               # 3  股票池
    "sample_window",          # 4  样本区间与折叠边界
    "data_version",           # 5  数据版本
    "label_definition",       # 6  标签定义
    "preprocessing",          # 7  预处理规则(含拟合范围)
    "cost_tradability",       # 8  成本与可交易性规则
    "metrics_thresholds",     # 9  指标和阈值
    "failure_criteria",       # 10 失败判据
    "fingerprints",           # 11 指纹(4 子键, 见 FINGERPRINT_KEYS)
    "allowed_manual_ops",     # 12 允许的人工操作
    "run_id",                 # 13 run ID(新 run 须新 ID)
    "random_seed",            # 14 随机种子
)
FINGERPRINT_KEYS: tuple[str, ...] = (
    "code_sha256", "config_sha256", "protocol_sha256", "input_sha256",
)

# 探索轨登记必填
EXPLORATORY_REQUIRED: tuple[str, ...] = ("title", "hypothesis",
                                         "exploration_budget", "viewed_windows")
# 确证轨登记(草案)必填; expected_output 执行前冻结(07 §6-3)
CONFIRM_CARD_REQUIRED: tuple[str, ...] = ("title", "hypothesis", "expected_output")


class GateBlocked(RuntimeError):
    """入口/晋升门禁拒绝. code 为机器可读拒绝码, fail-closed."""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str)


def _now() -> str:
    # 秒级时间会让“先注册、随后立即启动”落在同一秒，从而无法证明严格的
    # registered_at < started_at。微秒由本进程赋值，调用方仍不能伪造。
    return datetime.now().isoformat(timespec="microseconds")


def _parse_ts(s: Any) -> datetime:
    """朴素本地时间字符串 → datetime; 兼容 'T' 分隔与 tz 后缀(转本地再比)."""
    if isinstance(s, datetime):
        dt = s
    else:
        text = str(s).strip()
        if not text:
            raise ValueError("空时间戳")
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            dt = datetime.fromisoformat(text.split(".")[0])
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt


def resolve_registry(path: Optional[str] = None) -> Path:
    if path:
        return Path(path)
    env = os.environ.get(ENV_REGISTRY, "").strip()
    if env:
        return Path(env)
    return Path(DEFAULT_REGISTRY)


def live_fingerprints() -> dict:
    """现场指纹. code = certalpha 包 live 哈希(V4-01 口径), 每进程缓存.

    跨进程/文件改动 → 哈希变 → 与冻结合同不匹配 → 门禁 fail-closed(预期行为).
    """
    global _LIVE_FP_CACHE
    if _LIVE_FP_CACHE is None:
        from .manifests import code_hash_live
        _LIVE_FP_CACHE = {"code_sha256": code_hash_live()}
    return dict(_LIVE_FP_CACHE)


_LIVE_FP_CACHE: Optional[dict] = None


# --------------------------------------------------------------------------- #
# 注册表(追加式 + 哈希链)
# --------------------------------------------------------------------------- #
def _read_lines(registry: Path) -> list[str]:
    if not registry.exists():
        return []
    return [ln for ln in registry.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _load_events(registry: Path) -> list[dict]:
    events = []
    for ln in _read_lines(registry):
        events.append(json.loads(ln))
    return events


def verified_events(registry: Path) -> list[dict]:
    """Verify one registry snapshot, without acquiring or creating a lock file."""
    lines = _read_lines(registry)
    events = []
    prev = "0" * 64
    for expected_seq, line in enumerate(lines, 1):
        old = json.loads(line)
        if not isinstance(old, dict):
            raise ValueError("双轨注册表记录无效")
        events.append(old)
        if old.get("seq") != expected_seq or old.get("prev_sha256") != prev:
            raise ValueError("双轨注册表链损坏; 拒绝续链")
        expected = hashlib.sha256(
            (prev + "|" + _canonical({k: v for k, v in old.items()
                                       if k != "record_sha256"})).encode("utf-8")
        ).hexdigest()
        if old.get("record_sha256") != expected:
            raise ValueError("双轨注册表内容被改; 拒绝续链")
        prev = expected
    return events


def _append_event(registry: Path, payload: dict, *,
                  guard_locked: Optional[Callable[[list[dict]], None]] = None) -> dict:
    """追加一条事件(不改写任何旧字节). 返回完整事件(含哈希链字段)."""
    registry.parent.mkdir(parents=True, exist_ok=True)
    from .task_control import file_lock
    with file_lock(registry, timeout=10.0) as locked:
        if not locked:
            raise TimeoutError("双轨注册表锁超时; 拒绝无审计追加")
        # 在锁内校验完整历史，不只信任末行。任一旧行被改均拒绝续链。
        events = verified_events(registry)
        prev = events[-1]["record_sha256"] if events else "0"*64
        if guard_locked is not None:
            # State-dependent admission and append share the same lock.  This
            # prevents two simultaneous callers from both winning a pre-lock
            # "not present" check for one run ID/result publication.
            guard_locked(events)
        seq = len(events) + 1
        record = dict(payload)
        record.update(schema=SCHEMA, seq=seq, prev_sha256=prev)
        record["record_sha256"] = hashlib.sha256(
            (prev + "|" + _canonical({k: v for k, v in record.items()
                                      if k != "record_sha256"})).encode("utf-8")
        ).hexdigest()
        blob = (_canonical(record) + "\n").encode("utf-8")
        fd = os.open(registry, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            offset = 0
            while offset < len(blob):
                offset += os.write(fd, blob[offset:])
            os.fsync(fd)
        finally:
            os.close(fd)
    return record


def validate_registry(path: Optional[str] = None) -> dict:
    """回读注册表并校验哈希链(篡改/缺行可检出). 07 关闭条件①的回读工具."""
    registry = resolve_registry(path)
    issues: list[str] = []
    events: list[dict] = []
    lines = _read_lines(registry)
    prev = "0" * 64
    for i, ln in enumerate(lines, start=1):
        try:
            rec = json.loads(ln)
        except json.JSONDecodeError as e:
            issues.append(f"line{i}: JSON 解析失败({e})")
            break
        if rec.get("seq") != i:
            issues.append(f"line{i}: seq={rec.get('seq')} 不连续")
        if rec.get("prev_sha256") != prev:
            issues.append(f"line{i}: prev_sha256 与上一行 record_sha256 不符")
        expect = hashlib.sha256(
            (rec.get("prev_sha256", "") + "|" + _canonical(
                {k: v for k, v in rec.items() if k != "record_sha256"})).encode("utf-8")
        ).hexdigest()
        if expect != rec.get("record_sha256"):
            issues.append(f"line{i}: record_sha256 自校验失败(内容被改)")
        prev = rec.get("record_sha256", "")
        events.append(rec)
    hyp_ids = sorted({e.get("hyp_id") for e in events
                      if e.get("kind") == "register" and e.get("hyp_id")})
    return {
        "ok": not issues and bool(events),
        "registry": str(registry),
        "exists": registry.exists(),
        "n_events": len(events),
        "hyp_ids": hyp_ids,
        "issues": issues,
    }


def _events_for(registry: Path, hyp_id: str) -> list[dict]:
    return [e for e in _load_events(registry) if e.get("hyp_id") == hyp_id]


def _require_not_exists(registry: Path, hyp_id: str) -> None:
    if any(e.get("kind") == "register" for e in _events_for(registry, hyp_id)):
        raise ValueError(f"duplicate_hyp_id: {hyp_id} 已登记, 追加式注册表禁止重复/回改")


# --------------------------------------------------------------------------- #
# 登记: 探索轨 / 确证轨草案
# --------------------------------------------------------------------------- #
def register_hypothesis(card: dict, *, track: str,
                        registry_path: Optional[str] = None,
                        hyp_id: Optional[str] = None) -> dict:
    """追加式登记. created_at/registered_at 系统赋时, 调用方不可指定(不可回改).

    track='exploratory' → 必须带试验预算 + 已看数据区间(裁定探索轨要求);
    track='confirm'     → 草案登记(title/hypothesis/expected_output),
                           14 字段合同在 freeze_contract 才校验.
    """
    if track not in TRACKS:
        raise ValueError(f"track 非法: {track}(须 {TRACKS})")
    if not isinstance(card, dict):
        raise ValueError("card 须为 dict")
    # 时间字段系统赋时, 调用方指定 = 时点伪造 → fail-closed 拒绝(A4 同款治理)
    _forged = [k for k in ("created_at", "registered_at", "started_at")
               if k in card]
    if _forged:
        raise ValueError(f"时间字段禁止调用方指定(系统赋时): {_forged}")
    registry = resolve_registry(registry_path)
    now = _now()
    hid = hyp_id or card.get("hyp_id") or \
        f"HYP-{now[:10].replace('-', '')}-{len(_read_lines(registry)) + 1:04d}"
    _require_not_exists(registry, hid)

    missing = [k for k in (EXPLORATORY_REQUIRED if track == "exploratory"
                           else CONFIRM_CARD_REQUIRED)
               if not str(card.get(k) or "").strip()
               or (isinstance(card.get(k), (list, dict)) and not card.get(k))]
    if missing:
        raise ValueError(f"card 缺必填字段 {missing}(track={track})")

    payload = {
        "kind": "register",
        "hyp_id": hid,
        "track": track,
        "created_at": now,
        "registered_at": now,          # 预注册时点(机器赋)
        "card": {k: v for k, v in card.items() if k != "hyp_id"},
    }
    return _append_event(registry, payload)


# --------------------------------------------------------------------------- #
# 确证轨: 冻结合同(14 字段)
# --------------------------------------------------------------------------- #
def _validate_contract(contract: dict) -> list[str]:
    missing: list[str] = []
    for k in CONFIRM_REQUIRED:
        v = contract.get(k)
        if v is None or (isinstance(v, str) and not v.strip()) \
                or (isinstance(v, (list, dict, tuple)) and not v):
            missing.append(k)
    fp = contract.get("fingerprints")
    if not isinstance(fp, dict):
        missing.append("fingerprints(须为 dict)")
    else:
        missing += [f"fingerprints.{k}" for k in FINGERPRINT_KEYS
                    if not str(fp.get(k) or "").strip()]
    # 证据注册表是当前结论的唯一资格来源。合同可以不引用既有证据；一旦
    # 引用，所有 evidence_refs 都必须仍为 ACTIVE。REVOKED/HISTORICAL/
    # SUPERSEDED 记录即使文件仍在，也不能借冻结合同恢复为当前证据。
    try:
        from .active_evidence import confirmation_evidence
        confirmation_evidence(contract)
    except (OSError, TypeError, ValueError) as exc:
        missing.append(f"evidence_refs({exc})")
    return missing


def contract_sha256(contract: dict) -> str:
    return hashlib.sha256(_canonical(contract).encode("utf-8")).hexdigest()


def freeze_contract(hyp_id: str, contract: dict, *,
                    registry_path: Optional[str] = None) -> dict:
    """冻结确证合同(追加事件). 14 字段缺一即拒绝; 改内容 = 新版本(不回写)."""
    if not isinstance(contract, dict):
        raise ValueError("contract 须为 dict")
    registry = resolve_registry(registry_path)
    regs = [e for e in _events_for(registry, hyp_id) if e.get("kind") == "register"]
    if not regs:
        raise GateBlocked("not_registered", f"{hyp_id} 未登记, 不得冻结合同")
    if regs[0].get("track") != "confirm":
        raise ValueError(f"track={regs[0].get('track')} 不是 confirm 轨, 不得冻结确证合同")
    missing = _validate_contract(contract)
    if missing:
        raise ValueError(f"冻结合同缺字段 {missing}(裁定 14 字段 fail-closed)")

    sha = contract_sha256(contract)
    freezes = [e for e in _events_for(registry, hyp_id) if e.get("kind") == "freeze"]
    latest = freezes[-1] if freezes else None
    if latest is not None and latest.get("contract_sha256") == sha:
        return latest                      # 同内容幂等, 不重复追加
    payload = {
        "kind": "freeze",
        "hyp_id": hyp_id,
        "contract_version": (latest.get("contract_version", 0) + 1) if latest else 1,
        "contract_sha256": sha,
        "contract": contract,
        "registered_at": _now(),           # 冻结时点(预注册时点之二)
    }
    return _append_event(registry, payload)


# --------------------------------------------------------------------------- #
# 门禁
# --------------------------------------------------------------------------- #
def _check_confirm(registry: Path, hyp_id: str, contract_sha: Optional[str],
                   started_at: Optional[str],
                   live_fp: Optional[dict]) -> tuple[dict, dict, dict]:
    """确证轨公共校验. 返回 (register, freeze, contract); 失败抛 GateBlocked."""
    regs = [e for e in _events_for(registry, hyp_id) if e.get("kind") == "register"]
    if not regs:
        raise GateBlocked("not_registered", f"{hyp_id} 不在注册表")
    if regs[0].get("track") != "confirm":
        raise GateBlocked("not_confirm_track", f"{hyp_id} 为探索轨登记, 不得走确证")
    freezes = [e for e in _events_for(registry, hyp_id) if e.get("kind") == "freeze"]
    if not freezes:
        raise GateBlocked("not_frozen", f"{hyp_id} 无冻结合同")
    latest = freezes[-1]
    if not contract_sha:
        raise GateBlocked("no_contract_cited", "run 未引用合同哈希(须显式钉住)")
    if contract_sha == latest.get("contract_sha256"):
        cite = latest
    else:
        match = [f for f in freezes if f.get("contract_sha256") == contract_sha]
        if not match:
            raise GateBlocked("unknown_contract", f"引用的合同不在注册表: {contract_sha}")
        raise GateBlocked("contract_superseded",
                          "引用已被新版本取代的旧合同(改规则须新版本+新 run ID)")
    # 冻结后到实际执行前，证据可能被撤销。每次入口都重新读取活动证据
    # 注册表，确保旧合同不能继续引用后来被撤销或替代的证据。
    try:
        from .active_evidence import confirmation_evidence
        confirmation_evidence(cite.get("contract", {}))
    except (OSError, TypeError, ValueError) as exc:
        raise GateBlocked("evidence_reference_ineligible", str(exc)) from None
    if started_at is not None:
        if _parse_ts(started_at) <= _parse_ts(cite.get("registered_at")):
            raise GateBlocked(
                "retrospective",
                f"started_at={started_at} <= 冻结时点 {cite.get('registered_at')}"
                " → 执行前未冻结, RETROSPECTIVE")
    if live_fp is not None:
        contracted = cite.get("contract", {}).get("fingerprints", {})
        for k, v in live_fp.items():
            if str(contracted.get(k) or "") != str(v or ""):
                raise GateBlocked("fingerprint_mismatch",
                                  f"{k}: 合同={contracted.get(k)} 现场={v}")
    return regs[0], cite, cite.get("contract", {})


def assert_run_entry(run_id: str, started_at: str, *, track: str,
                     hyp_id: str, contract_sha256: Optional[str] = None,
                     live_fingerprints_: Optional[dict] = None,
                     registry_path: Optional[str] = None) -> dict:
    """入口门禁. 失败抛 GateBlocked(fail-closed); 成功追加 entry 留痕并返回许可.

    确证轨: 登记 + 冻结(14 字段) + 冻结时点 < started_at + 现场指纹一致.
    探索轨: 登记(含预算+已看区间) + 登记时点 < started_at; 许可标记
            exploratory=True, 不授予确证/入池资格.
    """
    if not str(run_id or "").strip():
        raise ValueError("run_id 必填")
    registry = resolve_registry(registry_path)
    if track == "confirm":
        reg, cite, _contract = _check_confirm(
            registry, hyp_id, contract_sha256, started_at, live_fingerprints_)
        permit = {
            "track": "confirm", "exploratory": False, "run_id": run_id,
            "hyp_id": hyp_id, "contract_sha256": cite.get("contract_sha256"),
            "contract_version": cite.get("contract_version"),
            "started_at": str(started_at),
            "frozen_at": cite.get("registered_at"),
        }
    elif track == "exploratory":
        regs = [e for e in _events_for(registry, hyp_id) if e.get("kind") == "register"]
        if not regs:
            raise GateBlocked("not_registered", f"{hyp_id} 不在注册表")
        if regs[0].get("track") != "exploratory":
            raise GateBlocked("not_exploratory_track",
                              f"{hyp_id} 为确证轨登记, 不该走探索入口")
        if _parse_ts(started_at) <= _parse_ts(regs[0].get("registered_at")):
            raise GateBlocked("retrospective",
                              f"started_at={started_at} <= 登记时点 "
                              f"{regs[0].get('registered_at')} → 未执行前登记")
        permit = {
            "track": "exploratory", "exploratory": True, "run_id": run_id,
            "hyp_id": hyp_id, "started_at": str(started_at),
            "registered_at": regs[0].get("registered_at"),
        }
    else:
        raise ValueError(f"track 非法: {track}(须 {TRACKS})")

    def _unique_entry(events: list[dict]) -> None:
        if any(e.get("kind") == "entry" and e.get("run_id") == run_id
               for e in events):
            raise GateBlocked("run_id_reused",
                              f"run_id={run_id} 已启动过; 禁止原地重跑")

    _append_event(registry, {"kind": "entry", **permit},
                  guard_locked=_unique_entry)
    return permit


def frozen_contract(hyp_id: str, contract_sha: str, *,
                    registry_path: Optional[str] = None,
                    strict_run_id: bool = False) -> dict:
    """Return a frozen contract only after validating the registry and citation."""
    registry = resolve_registry(registry_path)
    check = validate_registry(str(registry))
    if not check["ok"]:
        raise GateBlocked("registry_invalid", "; ".join(check["issues"]) or "empty")
    _reg, freeze, contract = _check_confirm(
        registry, hyp_id, contract_sha, None, None)
    if strict_run_id:
        run_id = str(contract.get("run_id") or "").strip()
        collisions = [e for e in _load_events(registry)
                      if e.get("kind") == "freeze"
                      and e.get("contract_sha256") != freeze.get("contract_sha256")
                      and str(e.get("contract", {}).get("run_id") or "") == run_id]
        if collisions:
            raise GateBlocked(
                "run_id_reused_across_protocols",
                "合同内容变化后复用了旧 run_id；须生成新协议和新 run ID")
    return json.loads(json.dumps(contract, ensure_ascii=False))


def consume_exploration_trial(hyp_id: str, run_id: str, *, factor=None,
                              registry_path: Optional[str] = None) -> dict:
    """Atomically consume one declared exploratory trial budget unit.

    Every exploratory execution gets a separate event.  Manual renaming of an
    output cannot manufacture a confirm entry because track is derived from the
    hash-chained registry, never from the artifact filename or UI label.
    """
    registry = resolve_registry(registry_path)
    from .task_control import file_lock
    budget_lock = Path(str(registry) + ".exploration_budget")
    with file_lock(budget_lock, timeout=10.0) as locked:
        if not locked:
            raise GateBlocked("exploration_budget_lock_timeout")
        events = _events_for(registry, hyp_id)
        regs = [e for e in events if e.get("kind") == "register"]
        if not regs or regs[0].get("track") != "exploratory":
            raise GateBlocked("not_exploratory_track", hyp_id)
        budget = regs[0].get("card", {}).get("exploration_budget") or {}
        try:
            maximum = int(budget.get("max_trials"))
        except (TypeError, ValueError):
            raise GateBlocked("invalid_exploration_budget", "max_trials 须为正整数") from None
        if maximum <= 0:
            raise GateBlocked("invalid_exploration_budget", "max_trials 须为正整数")
        trials = [e for e in events if e.get("kind") == "exploration_trial"]
        if any(e.get("run_id") == run_id for e in trials):
            raise GateBlocked("run_id_reused", run_id)
        if len(trials) >= maximum:
            raise GateBlocked("exploration_budget_exhausted",
                              f"used={len(trials)}, max_trials={maximum}")
        campaign={}
        if factor is not None:
            from .research_campaign import reserve
            try:
                snapshot = verified_events(registry)
            except (ValueError, TypeError) as exc:
                raise GateBlocked("invalid_exploration_registry") from exc
            campaign["campaign"]=reserve(snapshot,regs[0]["card"],factor,GateBlocked)
        return _append_event(registry, {
            **campaign,
            "kind": "exploration_trial", "hyp_id": hyp_id, "run_id": run_id,
            "track": "exploratory", "exploratory": True,
            "trial_number": len(trials) + 1, "max_trials": maximum,
            "consumed_at": _now(),
        })


def confirmation_entry(run_id: str, *, registry_path: Optional[str] = None) -> dict:
    """Resolve authoritative track from the registry; filenames are irrelevant."""
    registry = resolve_registry(registry_path)
    entries = [e for e in _load_events(registry)
               if e.get("kind") == "entry" and e.get("run_id") == run_id]
    if len(entries) != 1 or entries[0].get("track") != "confirm":
        raise GateBlocked("no_confirm_entry", run_id)
    return entries[0]


def publish_confirmation_result(run_id: str, *, hyp_id: str,
                                contract_sha256: str, result_sha256: str,
                                status: str,
                                registry_path: Optional[str] = None) -> dict:
    """Append the immutable result identity exactly once."""
    if len(str(result_sha256)) != 64:
        raise ValueError("result_sha256 须为完整 64 位 SHA-256")
    registry = resolve_registry(registry_path)
    def _publish_once(events: list[dict]) -> None:
        entries = [e for e in events
                   if e.get("kind") == "entry" and e.get("run_id") == run_id]
        if len(entries) != 1 or entries[0].get("track") != "confirm":
            raise GateBlocked("no_confirm_entry", run_id)
        if (entries[0].get("hyp_id") != hyp_id
                or entries[0].get("contract_sha256") != contract_sha256):
            raise GateBlocked("result_binding_mismatch", run_id)
        if any(e.get("kind") == "result_published" and e.get("run_id") == run_id
               for e in events):
            raise GateBlocked("result_already_published", run_id)

    return _append_event(registry, {
        "kind": "result_published", "track": "confirm", "run_id": run_id,
        "hyp_id": hyp_id, "contract_sha256": contract_sha256,
        "result_sha256": result_sha256, "status": str(status),
        "published_at": _now(), "read_only": True,
    }, guard_locked=_publish_once)


def evidence_track(run_id: str, *, registry_path: Optional[str] = None) -> str:
    """Authoritative evidence label; never infer OOS from a file or status string."""
    registry = resolve_registry(registry_path)
    entries = [e for e in _load_events(registry)
               if e.get("kind") == "entry" and e.get("run_id") == run_id]
    if len(entries) != 1:
        return "unregistered"
    if entries[0].get("track") == "exploratory":
        return "exploratory"
    published = [e for e in _load_events(registry)
                 if e.get("kind") == "result_published" and e.get("run_id") == run_id]
    return "confirmed_read_only" if len(published) == 1 else "confirm_incomplete"


def promotion_gate(*, hyp_id: Optional[str],
                   contract_sha256: Optional[str],
                   registry_path: Optional[str] = None,
                   live_fingerprints_: Optional[dict] = None,
                   require_entry: bool = True) -> tuple[bool, str]:
    """池侧晋升门禁(pool.try_admit). 返回 (是否放行, 机器可读原因).

    无合同/未冻结/引用旧版/指纹不符/未走过入口 → (False, confirm_gate:*)
    —— 裁定: 合同缺失不得进入正式因子池; 现场不一致自动阻断.
    """
    if not hyp_id or not contract_sha256:
        return False, "confirm_gate:no_contract"
    registry = resolve_registry(registry_path)
    try:
        reg, cite, _contract = _check_confirm(
            registry, hyp_id, contract_sha256, None, live_fingerprints_)
    except GateBlocked as e:
        return False, f"confirm_gate:{e.code}"
    if require_entry:
        entries = [e for e in _events_for(registry, hyp_id)
                   if e.get("kind") == "entry"
                   and e.get("contract_sha256") == contract_sha256]
        if not entries:
            return False, "confirm_gate:no_entry"
    return True, "confirm_gate:ok"


def diversity_draft_gate(diversity_report: dict, *, calibrated_gate: dict) -> tuple[bool, str]:
    """Diversity can create draft eligibility only; it can never admit a factor.

    The caller must still register and freeze a complete confirmation contract,
    pass ``assert_run_entry`` and separately report independent-history or
    forward evidence.
    """
    output = dict(diversity_report.get("output") or {})
    selected = dict(calibrated_gate.get("selected") or {})
    if output.get("status") != "computed" or output.get("novelty") is None:
        return False, "diversity_gate:insufficient"
    if "threshold" not in selected or not calibrated_gate.get("calibration_sha256"):
        return False, "diversity_gate:uncalibrated"
    if float(output["novelty"]) < float(selected["threshold"]):
        return False, "diversity_gate:duplicate"
    return True, "diversity_gate:confirmation_draft_only"
