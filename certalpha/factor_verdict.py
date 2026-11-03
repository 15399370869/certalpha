"""factor_verdict_v1 — 六类终审判定引擎（协议/活动双哈希门 + 三态合成）。

五要素（设计时登记，先于任何真实读数）:
- 设计决策: 协议(规则+阈值, 共享) 与 活动快照(候选/方向/日期/成本/资金/尝试范围, 每次研究一份)
  两层各自 SHA256 sidecar(O_EXCL 不可覆盖)；run_final_verdict 双门全过才允许开终检数据。
  方向只从冻结活动读，evidence 携带的 direction 字段一律忽略 → 结构性杜绝看完终检翻方向。
- 接口: freeze_protocol / verify_protocol / write_activity_snapshot / verify_activity /
  assert_final_data_allowed / 六个 check_*(protocol, activity, evidence) -> CheckResult /
  compose_verdict(results) -> 三态 / run_final_verdict(protocol_path, activity_path, evidence)。
  evidence 全部内存传入（真实工件适配属真实因子实施阶段）。
- 数学: HAC=Newey-West Bartlett 自动滞后(复用 holdout._hac_se)；FDR=Benjamini-Hochberg step-up；
  DSR=fullcheck.deflated_sharpe(LdP 期望最大SR零界+高阶矩修正)；净多空 CI=mean±z0.975*se_hac；
  年化 Sharpe=mean/std*sqrt(252), rf=0；稳健有效性=方向化IC>0 且 >= ratio×原参数探索期IC。
- 坑: pandas3 只用对齐 Series/numpy 运算；IC 证据是"未定方向原始值"，方向一律由引擎乘；
  DSR 的 sr_std 无横截面估计时按 fullcheck E-11 语义映射证据不足，不冒充精确；
  三态优先级 fail > insufficient > pass，"不适用"必须带证明否则降为证据不足。
- 预注册验收判据: 见 docs/factor_verdict_v1.md §验收 与 tests/test_factor_verdict.py
  （阳性→通过 / 阴性→失败 / 稀疏→证据不足 / 阳性前视对照没被抓到→失败 / 篡改哈希→拒绝）。
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .fullcheck import deflated_sharpe
from .holdout import _hac_se

# --------------------------------------------------------------------------- 三态常量
PASS = "pass"
FAIL = "fail"
INSUFFICIENT = "insufficient"

_Z_975 = 1.959963984540054          # 标准正态 97.5% 分位（HAC 95% 双侧 CI 用）
_CATEGORIES = ("statistical", "economic", "robustness",
               "lookahead", "reproducibility", "multiplicity")
_ZH = {PASS: "通过", FAIL: "失败", INSUFFICIENT: "证据不足"}


class ProtocolGateError(RuntimeError):
    """哈希门失败：协议/活动 sidecar 缺失、不匹配、或被改动（fail-closed）。"""


# --------------------------------------------------------------------------- 通用小工具
def _series(value: Any, *, preserve_time: bool = False) -> Optional[pd.Series]:
    """证据值 → 干净 float Series（NaN 剔除）。None/空 → None（= 缺证据）。"""
    if value is None:
        return None
    if isinstance(value, pd.Series):
        s = value
    elif isinstance(value, Mapping):
        s = pd.Series({k: v for k, v in value.items()}, dtype=float)
    elif isinstance(value, (list, tuple, np.ndarray, range)):
        s = pd.Series(list(value), dtype=float)
    else:
        return None
    s = pd.to_numeric(s, errors="coerce").astype(float)
    if not preserve_time:
        s = s.dropna()
    return s if len(s) else None


def _as_mean_n(item: Any) -> tuple[Optional[float], Optional[int]]:
    """稳健类条目 → (方向化前的原始均值, 有效天数)。支持两种给法:
    - {"ic_series": [...]} 或直接序列 → 引擎自算均值/长度
    - {"mean_ic_raw": float, "valid_days": int} → 调用方已聚合
    """
    if item is None:
        return None, None
    if isinstance(item, Mapping) and "ic_series" in item:
        s = _series(item.get("ic_series"))
        if s is None:
            return None, None
        return float(s.mean()), int(len(s))
    if isinstance(item, Mapping) and "mean_ic_raw" in item:
        m = item.get("mean_ic_raw")
        d = item.get("valid_days")
        if m is None or d is None:
            return None, None
        try:
            return float(m), int(d)
        except (TypeError, ValueError):
            return None, None
    s = _series(item)
    if s is None:
        return None, None
    return float(s.mean()), int(len(s))


def _combine(states: Sequence[str]) -> str:
    """条件级三态 → 类级三态（fail > insufficient > pass）。"""
    st = [s if s in (PASS, FAIL, INSUFFICIENT) else INSUFFICIENT for s in states]
    if not st:
        return INSUFFICIENT
    if FAIL in st:
        return FAIL
    if INSUFFICIENT in st:
        return INSUFFICIENT
    return PASS


def _cond(cid: str, state: str, detail: str, **metrics) -> dict:
    return {"id": cid, "state": state, "detail": detail, "metrics": metrics}


@dataclass
class CheckResult:
    category: str
    state: str
    conditions: list = field(default_factory=list)
    applicable: bool = True
    na_reason: str = ""

    def to_dict(self) -> dict:
        return {"category": self.category, "state": self.state,
                "applicable": self.applicable, "na_reason": self.na_reason,
                "conditions": self.conditions}


# --------------------------------------------------------------------------- 哈希门
def sha256_bytes(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: os.PathLike | str) -> str:
    with open(path, "rb") as f:
        return sha256_bytes(f.read())


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":")).encode("utf-8")


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def _sidecar_for(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".sha256")


def _read_sidecar(sha_path: Path) -> str:
    txt = sha_path.read_text(encoding="utf-8").split()
    if not txt:
        raise ProtocolGateError(f"哈希 sidecar 为空: {sha_path}")
    return txt[0].lower()


def _write_sidecar_excl(sha_path: Path, digest: str, name: str) -> None:
    payload = f"{digest}  {name}\n"
    try:
        fd = os.open(str(sha_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        existing = _read_sidecar(sha_path)
        if existing != digest:
            raise ProtocolGateError(
                f"已冻结 sidecar 与现文件不匹配: {sha_path}\n"
                f"  sidecar={existing}\n  现算={digest}\n"
                "  → 冻结件被改动：必须升版本并新建活动，禁止就地改写")
        return
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(payload)


def freeze_protocol(protocol_path: os.PathLike | str,
                    sha_path: os.PathLike | str | None = None) -> str:
    """计算协议哈希并落盘 sidecar（O_EXCL，幂等：已存在且一致则通过）。"""
    p = Path(protocol_path)
    if not p.is_file():
        raise ProtocolGateError(f"协议文件不存在: {p}")
    json.loads(p.read_text(encoding="utf-8"))          # 先保证是合法 JSON
    digest = sha256_file(p)
    s = Path(sha_path) if sha_path else _sidecar_for(p)
    _write_sidecar_excl(s, digest, p.name)
    return digest


def verify_protocol(protocol_path: os.PathLike | str,
                    sha_path: os.PathLike | str | None = None) -> tuple[dict, str]:
    """校验协议 sidecar；返回 (协议 dict, sha256)。缺失/不匹配一律抛错。"""
    p = Path(protocol_path)
    s = Path(sha_path) if sha_path else _sidecar_for(p)
    if not p.is_file():
        raise ProtocolGateError(f"协议文件不存在: {p}")
    if not s.is_file():
        raise ProtocolGateError(
            f"协议未签定（无哈希 sidecar）: {s}\n→ 先 freeze_protocol 计算协议哈希，才允许开终检数据")
    side = _read_sidecar(s)
    now = sha256_file(p)
    if side != now:
        raise ProtocolGateError(
            f"协议哈希不匹配: sidecar={side} 现算={now} → 冻结件被改动，须升版本新建活动")
    proto = json.loads(p.read_text(encoding="utf-8"))
    if proto.get("protocol_id") != "factor_verdict_v1":
        raise ProtocolGateError(f"protocol_id 非 factor_verdict_v1: {proto.get('protocol_id')}")
    return proto, now


def build_activity_snapshot(activity: Mapping, protocol: Mapping,
                            protocol_sha256: str) -> dict:
    """活动快照 = 用户活动 + 内嵌协议阈值副本 + 协议哈希（自包含，可离线对账）。"""
    snap = dict(activity)
    snap["protocol_id"] = protocol.get("protocol_id")
    snap["protocol_version"] = protocol.get("version")
    snap["protocol_sha256"] = protocol_sha256
    snap["thresholds_embedded"] = json.loads(json.dumps(protocol.get("thresholds")))
    return snap


def write_activity_snapshot(activity: Mapping, protocol_path: os.PathLike | str,
                            activity_path: os.PathLike | str,
                            sha_path: os.PathLike | str | None = None) -> str:
    """冻结活动快照：写 JSON（已存在且不同 → 拒绝）+ O_EXCL sidecar。返回活动 sha。"""
    proto, psha = verify_protocol(protocol_path)
    snap = build_activity_snapshot(activity, proto, psha)
    a = Path(activity_path)
    payload = json.dumps(snap, ensure_ascii=False, indent=1, sort_keys=True)
    if a.exists():
        if a.read_text(encoding="utf-8") != payload:
            raise ProtocolGateError(f"活动快照已存在且内容不同，禁止覆盖: {a} → 新建活动文件")
    else:
        a.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.with_suffix(a.suffix + ".tmp")
        # 必须按字节写（write_text 在 Windows 会 \n→\r\n，使文件哈希与载荷哈希恒不匹配）
        tmp.write_bytes(payload.encode("utf-8"))
        os.replace(tmp, a)
    digest = sha256_bytes(payload.encode("utf-8"))
    s = Path(sha_path) if sha_path else _sidecar_for(a)
    _write_sidecar_excl(s, digest, a.name)
    return digest


def verify_activity(activity_path: os.PathLike | str, protocol: Mapping,
                    protocol_sha256: str,
                    sha_path: os.PathLike | str | None = None) -> tuple[dict, str]:
    a = Path(activity_path)
    s = Path(sha_path) if sha_path else _sidecar_for(a)
    if not a.is_file():
        raise ProtocolGateError(f"活动快照不存在: {a}")
    if not s.is_file():
        raise ProtocolGateError(f"活动未冻结（无哈希 sidecar）: {s}")
    side = _read_sidecar(s)
    payload = a.read_bytes()
    now = sha256_bytes(payload)
    if side != now:
        raise ProtocolGateError(f"活动哈希不匹配: sidecar={side} 现算={now} → 活动被改动")
    act = json.loads(payload.decode("utf-8"))
    if act.get("protocol_sha256") != protocol_sha256:
        raise ProtocolGateError(
            "活动绑定的协议哈希与当前协议不一致 → 协议已升版，活动必须重建")
    if act.get("thresholds_embedded") != protocol.get("thresholds"):
        raise ProtocolGateError(
            "活动内嵌阈值副本与协议现值不一致 → 阈值已改，活动必须重建（改阈值=新活动）")
    return act, side


def assert_final_data_allowed(protocol_path: os.PathLike | str,
                              activity_path: os.PathLike | str,
                              protocol_sha_path: os.PathLike | str | None = None,
                              activity_sha_path: os.PathLike | str | None = None) -> dict:
    """终检数据硬门：协议哈希 + 活动哈希双验通过，才允许打开最终检验数据。"""
    proto, psha = verify_protocol(protocol_path, protocol_sha_path)
    act, asha = verify_activity(activity_path, proto, psha, activity_sha_path)
    return {"final_data_open_allowed": True, "protocol_sha256": psha,
            "activity_sha256": asha, "activity": act}


# --------------------------------------------------------------------------- FDR (BH)
def benjamini_hochberg(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Benjamini-Hochberg step-up 校正（Benjamini & Hochberg 1995）。
    q_(i) = min_{j>=i} (m/j) * p_(j)，上限 1.0。缺值/非有限值剔除。"""
    items = []
    for k, v in (pvalues or {}).items():
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv) and 0.0 <= fv <= 1.0:
            items.append((str(k), fv))
    m = len(items)
    if m == 0:
        return {}
    items.sort(key=lambda kv: kv[1])
    q: dict[str, float] = {}
    running = 1.0
    for i in range(m - 1, -1, -1):
        key, p = items[i]
        running = min(running, p * m / (i + 1))
        q[key] = min(1.0, running)
    return q


# --------------------------------------------------------------------------- 方向/探索锚
def _frozen_direction(activity: Mapping, target: Optional[str] = None) -> Optional[int]:
    """只从冻结活动取方向。evidence 里即使有 direction 也不经过这里（结构性禁翻转）。"""
    d = activity.get("direction_per_candidate", activity.get("direction"))
    if isinstance(d, Mapping):
        if target is None:
            if len(d) == 1:
                target = next(iter(d))
            else:
                return None
        if target not in d:
            return None
        v = d[target]
    else:
        v = d
    try:
        v = int(v)
    except (TypeError, ValueError):
        return None
    return v if v in (1, -1) else None


def _explore_ic_raw(activity: Mapping, target: Optional[str] = None) -> Optional[float]:
    e = activity.get("explore_ic_original")
    if isinstance(e, Mapping):
        if target is None:
            if len(e) == 1:
                target = next(iter(e))
            else:
                return None
        if target not in e:
            return None
        v = e[target]
    else:
        v = e
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _target_candidate(evidence: Mapping, activity: Mapping) -> Optional[str]:
    t = evidence.get("target_candidate")
    if isinstance(t, str) and t:
        return t
    d = activity.get("direction_per_candidate", {}) or {}
    if isinstance(d, Mapping) and len(d) == 1:
        return next(iter(d))
    return None


def _valid_ic(signed_mean: Optional[float], explore_signed: Optional[float],
              ratio: float) -> Optional[bool]:
    """稳健有效性规则（冻结原样）: 方向化 IC > 0 且 >= ratio × 原参数探索期方向化 IC。
    探索锚缺失 → None（证据不足）。已登记软肋 L-1：探索锚近 0 时该规则退化。"""
    if signed_mean is None or explore_signed is None:
        return None
    if not (signed_mean > 0.0):
        return False
    return bool(signed_mean >= ratio * explore_signed)


# --------------------------------------------------------------------------- 六类检查
def check_statistical(protocol: Mapping, activity: Mapping, evidence: Mapping) -> CheckResult:
    """统计类: 按冻结方向最终检验平均 RankIC > 0；HAC 统计量 >= 2；FDR q <= 0.05。"""
    th = protocol["thresholds"]["statistical"]
    conds = []
    target = _target_candidate(evidence, activity)
    direction = _frozen_direction(activity, target)

    raw = _series(evidence.get("ic_series_final"), preserve_time=True)
    if raw is None:
        conds.append(_cond("mean_rankic_gt0", INSUFFICIENT, "缺 ic_series_final 证据"))
        conds.append(_cond("hac_z_min", INSUFFICIENT, "缺 ic_series_final 证据"))
    elif direction is None:
        conds.append(_cond("mean_rankic_gt0", INSUFFICIENT,
                           "活动冻结方向缺失/非法（direction_per_candidate）"))
        conds.append(_cond("hac_z_min", INSUFFICIENT, "活动冻结方向缺失/非法"))
    elif int(raw.notna().sum()) < th["min_valid_days"]:
        conds.append(_cond("mean_rankic_gt0", INSUFFICIENT,
                           f"有效天数不足({len(raw)}<{th['min_valid_days']})",
                           n=len(raw)))
        conds.append(_cond("hac_z_min", INSUFFICIENT,
                           f"有效天数不足({len(raw)}<{th['min_valid_days']})", n=len(raw)))
    else:
        signed = raw * float(direction)
        mean_ic = float(signed.mean())
        from .statistical_validation import InferencePolicy, hac_mean
        label = activity.get("label_spec") or {}
        horizon = label.get("horizon_days")
        try:
            stat = hac_mean(raw, direction=direction, policy=InferencePolicy(
                horizon=horizon, min_obs=int(th["min_valid_days"]),
                lag=(activity.get("inference_policy") or {}).get("lag")))
        except (TypeError, ValueError):
            stat = {}
        se = stat.get("se_hac", float("nan"))
        z = mean_ic / se if (se is not None and np.isfinite(se) and se > 0) else float("nan")
        c1 = mean_ic > th["signed_mean_rankic_gt"]
        conds.append(_cond("mean_rankic_gt0", PASS if c1 else FAIL,
                           f"方向化均值 RankIC={mean_ic:.5f}"
                           f"（阈值 >{th['signed_mean_rankic_gt']}，方向 {direction:+d} 冻结自活动）",
                           mean_ic=mean_ic, direction=direction, n=int(len(raw))))
        if not np.isfinite(z):
            conds.append(_cond("hac_z_min", INSUFFICIENT, "HAC 标准误不可估（序列方差为零/过短）"))
        else:
            conds.append(_cond("hac_z_min", PASS if z >= th["hac_z_min"] else FAIL,
                               f"HAC z={z:.3f}（阈值 >={th['hac_z_min']}）",
                               z_hac=round(float(z), 4)))

    uni = evidence.get("candidate_universe")
    if not isinstance(uni, Mapping):
        conds.append(_cond("fdr_q_max", INSUFFICIENT,
                           "缺候选全集证据（FDR 校正范围必须含失败及未入选尝试）"))
    else:
        complete = bool(uni.get("universe_complete"))
        incl_fail = bool(uni.get("includes_failures"))
        pvals = uni.get("pvalues")
        if not complete or not incl_fail or not isinstance(pvals, Mapping) or not pvals:
            conds.append(_cond("fdr_q_max", INSUFFICIENT,
                               "候选全集不完整（universe_complete=%s, includes_failures=%s）"
                               % (complete, incl_fail)))
        elif target is None or target not in pvals:
            conds.append(_cond("fdr_q_max", INSUFFICIENT, "目标候选不在候选全集 p 值表内"))
        else:
            q = benjamini_hochberg(pvals)
            qt = float(q[target])
            c3 = qt <= th["fdr_q_max"]
            conds.append(_cond("fdr_q_max", PASS if c3 else FAIL,
                               f"目标候选 FDR q={qt:.4f}（阈值 <={th['fdr_q_max']}, "
                               f"BH 校正 m={len(pvals)}）",
                               q_target=qt, m=len(pvals)))
    return CheckResult("statistical", _combine([c["state"] for c in conds]), conds)


def check_economic(protocol: Mapping, activity: Mapping, evidence: Mapping) -> CheckResult:
    """经济类: 扣费后多空 HAC 95% CI 下界 > 0；年化净 Sharpe >= 0.5；参与率/成交率不破冻结上限。"""
    th = protocol["thresholds"]["economic"]
    conds = []
    net = _series(evidence.get("net_ls_returns"))
    if net is None or len(net) < th["min_valid_days"]:
        n = 0 if net is None else len(net)
        conds.append(_cond("net_ls_ci_lower_gt0", INSUFFICIENT,
                           f"缺扣费后多空日收益或有效天数不足({n}<{th['min_valid_days']})",
                           n=n))
        conds.append(_cond("net_sharpe_min", INSUFFICIENT, "同上：无净收益序列无法算 Sharpe"))
    else:
        mean = float(net.mean())
        sd = float(net.std(ddof=1)) if len(net) > 1 else float("nan")
        se = _hac_se(net)
        if se is not None and np.isfinite(se) and se > 0:
            lo = mean - _Z_975 * se
            conds.append(_cond("net_ls_ci_lower_gt0", PASS if lo > th["hac_ci_lower_gt"] else FAIL,
                               f"净多空 HAC 95% CI 下界={lo:.6f}（要求 >{th['hac_ci_lower_gt']}）",
                               ci_lower=lo, mean_daily=mean, se_hac=se, n=int(len(net))))
        else:
            conds.append(_cond("net_ls_ci_lower_gt0", INSUFFICIENT, "HAC 标准误不可估"))
        if not np.isfinite(sd) or sd <= 0:
            conds.append(_cond("net_sharpe_min", INSUFFICIENT, "净收益波动为零/不可估"))
        else:
            rf_daily = (1 + th["risk_free_rate_annual"]) ** (1 / th["annualization"]) - 1
            sharpe = (mean - rf_daily) / sd * math.sqrt(th["annualization"])
            conds.append(_cond("net_sharpe_min", PASS if sharpe >= th["net_sharpe_annual_min"] else FAIL,
                               f"年化净 Sharpe={sharpe:.3f}（阈值 >={th['net_sharpe_annual_min']}）",
                               sharpe_annual=round(sharpe, 4)))

    cap = activity.get("target_capital") or {}
    part = evidence.get("participation_pct")
    fill = evidence.get("fill_rate_pct")
    cap_part = cap.get("participation_cap_pct")
    cap_fill = cap.get("fill_rate_cap_pct")
    if cap_part is None or cap_fill is None:
        conds.append(_cond("participation_fill_caps", INSUFFICIENT,
                           "活动未预填 target_capital 参与率/成交率上限（方案要求目标资金规模先冻结）"))
    elif part is None or fill is None:
        conds.append(_cond("participation_fill_caps", INSUFFICIENT,
                           "缺订单规模/成交数据（participation_pct/fill_rate_pct）"))
    else:
        ok = (float(part) <= float(cap_part)) and (float(fill) <= float(cap_fill))
        conds.append(_cond("participation_fill_caps", PASS if ok else FAIL,
                           f"参与率 {part}% <= 上限 {cap_part}% 且成交率 {fill}% <= 上限 {cap_fill}%"
                           if ok else
                           f"破冻结上限: 参与率 {part}% vs {cap_part}%, 成交率 {fill}% vs {cap_fill}%",
                           participation_pct=float(part), fill_rate_pct=float(fill)))
    return CheckResult("economic", _combine([c["state"] for c in conds]), conds)


def check_robustness(protocol: Mapping, activity: Mapping, evidence: Mapping) -> CheckResult:
    """稳健类: 4 子段 >=3 有效；参数 0.8/0.9/1.1/1.2 至多 1 个失效；行业+市值分组 >=2/3 同向且无显著反向大组。"""
    th = protocol["thresholds"]["robustness"]
    conds = []
    target = _target_candidate(evidence, activity)
    direction = _frozen_direction(activity, target)
    explore_raw = _explore_ic_raw(activity, target)
    ratio = float(th["validity_ratio_vs_explore_original"])

    if direction is None:
        return CheckResult("robustness", INSUFFICIENT,
                           [_cond("subsegments", INSUFFICIENT, "活动冻结方向缺失/非法"),
                            _cond("param_neighborhood", INSUFFICIENT, "同上"),
                            _cond("groups", INSUFFICIENT, "同上")])
    explore_signed = explore_raw * float(direction) if explore_raw is not None else None
    if explore_signed is None:
        conds.append(_cond("subsegments", INSUFFICIENT, "活动缺原参数探索期 IC 锚（explore_ic_original）"))
        conds.append(_cond("param_neighborhood", INSUFFICIENT, "同上（0.5× 探索锚缺失）"))
        # 分组判据不依赖探索锚，继续独立判
    else:
        # --- 4 个连续时间子段 >=3 有效 ---
        segs = evidence.get("subsegment_ics")
        if not isinstance(segs, (list, tuple)) or len(segs) != int(th["n_subsegments"]):
            need = int(th["n_subsegments"])
            got = 0 if not isinstance(segs, (list, tuple)) else len(segs)
            conds.append(_cond("subsegments", INSUFFICIENT,
                               f"子段数不符（需连续 {need} 段, 实到 {got}）——子段证据不足", got=got))
            conds.append(_cond("param_neighborhood", INSUFFICIENT, "子段证据缺失时不推定参数邻域通过"))
        else:
            valid_n = 0
            details = []
            for i, seg in enumerate(segs):
                m, n = _as_mean_n(seg)
                if m is None or n is None:
                    continue
                ok = _valid_ic(m * float(direction), explore_signed, ratio)
                if ok:
                    valid_n += 1
                details.append(f"seg{i}:signed={m * float(direction):+.4f},n={n},valid={ok}")
            enough = valid_n >= int(th["min_valid_subsegments"])
            conds.append(_cond("subsegments", PASS if enough else FAIL,
                               f"有效子段 {valid_n}/{len(segs)}（需 >= {th['min_valid_subsegments']}）; "
                               + "; ".join(details),
                               valid=valid_n, total=len(segs)))
            # --- 参数邻域 ---
            pv = evidence.get("param_ics") or {}
            na = evidence.get("param_not_applicable") or {}
            need_keys = [f"{m:g}" for m in th["param_multipliers"]]
            norm = {}
            if isinstance(pv, Mapping):
                for k, v in pv.items():
                    norm[f"{float(k):g}"] = v
            missing = [k for k in need_keys if k not in norm]
            if na.get("claimed"):
                proof = str(na.get("proof") or "").strip()
                if len(proof) >= 10:
                    conds.append(_cond("param_neighborhood", PASS,
                                       f"参数不可扰动，已出示不适用证明（豁免, 记录在案）: {proof[:120]}"))
                else:
                    conds.append(_cond("param_neighborhood", INSUFFICIENT,
                                       "声称参数不适用但证明不足（不能伪造一个参数族，也不得无证明豁免）"))
            elif missing:
                conds.append(_cond("param_neighborhood", INSUFFICIENT,
                                   f"参数族缺 {missing} 档（或未提供不适用证明）"))
            else:
                fails = []
                for k in need_keys:
                    m, n = _as_mean_n(norm[k])
                    if m is None or n is None:
                        fails.append(k + "(无读数)")
                        continue
                    ok = _valid_ic(m * float(direction), explore_signed, ratio)
                    if not ok:
                        fails.append(k)
                nf = len(fails)
                conds.append(_cond("param_neighborhood",
                                   PASS if nf <= int(th["max_param_failures"]) else FAIL,
                                   f"参数失效 {nf} 档 <= 上限 {th['max_param_failures']}"
                                   + (f"；失效: {fails}" if fails else ""),
                                   failures=fails, max_allowed=int(th["max_param_failures"])))

    # --- 行业与市值分组 ---
    groups = evidence.get("group_ics")
    min_days = int(th["group_min_valid_days"])
    share_need = float(th["min_group_share_same_direction"])
    if not isinstance(groups, Mapping) or not all(d in groups for d in ("industry", "size")):
        conds.append(_cond("groups", INSUFFICIENT, "缺行业或市值分组证据（两维都要）"))
    else:
        valid_groups: list[dict] = []
        for dim in ("industry", "size"):
            g = groups.get(dim)
            if not isinstance(g, Mapping):
                continue
            for name, item in g.items():
                m, n = _as_mean_n(item)
                if m is None or n is None or n < min_days:
                    continue
                s = _series(item.get("ic_series") if isinstance(item, Mapping) else item)
                signed_mean = m * float(direction)
                rec = {"dim": dim, "name": name, "signed_mean": signed_mean, "n": n}
                if s is not None:
                    se = _hac_se(s * float(direction))
                    rec["z"] = (signed_mean / se) if (se and np.isfinite(se) and se > 0) else float("nan")
                valid_groups.append(rec)
        if not valid_groups:
            conds.append(_cond("group_share", INSUFFICIENT,
                               f"无有效分组（有效天数 >= {min_days} 的组为 0）"))
        else:
            # --- 条件1: 行业与市值有效分组同向占比 >= 2/3（两维合池, OP-5）---
            same = sum(1 for r in valid_groups if r["signed_mean"] > 0)
            share = same / len(valid_groups)
            conds.append(_cond("group_share",
                               PASS if share >= share_need else FAIL,
                               f"同向占比 {same}/{len(valid_groups)}={share:.3f}"
                               f"（需 >= {share_need:.3f}）",
                               share=round(share, 4), n_groups=len(valid_groups)))
            # --- 条件2: 无统计显著的反向大组（大组 = 该维度有效组天数 >= 中位数, OP-4）---
            big_opposite, unresolved = [], []
            for dim in ("industry", "size"):
                dim_valid = [r for r in valid_groups if r["dim"] == dim]
                if not dim_valid:
                    continue
                med = float(np.median([r["n"] for r in dim_valid]))
                for r in dim_valid:
                    if r["n"] >= med and r["signed_mean"] < 0:
                        z = r.get("z")
                        if z is None or not np.isfinite(z):
                            # 反向大组但只给了聚合均值 → 显著性判不了, 不放行也不误杀
                            unresolved.append(f"{dim}:{r['name']}")
                        elif z <= -float(th["opposite_group_z_min"]):
                            big_opposite.append(f"{dim}:{r['name']}(z={z:.2f})")
            if big_opposite:
                conds.append(_cond("group_large_opposite", FAIL,
                                   f"存在统计显著的反向大组: {big_opposite}",
                                   big_opposite=big_opposite))
            elif unresolved:
                conds.append(_cond("group_large_opposite", INSUFFICIENT,
                                   f"反向大组缺逐日序列, 无法核显著性: {unresolved}",
                                   unresolved=unresolved))
            else:
                conds.append(_cond("group_large_opposite", PASS,
                                   "无统计显著的反向大组", big_opposite=[]))
    return CheckResult("robustness", _combine([c["state"] for c in conds]), conds)


def check_lookahead(protocol: Mapping, activity: Mapping, evidence: Mapping) -> CheckResult:
    """前视类: 截断重算一致；原始字段与股票池 as-of 可用；阳性前视对照必须被抓到。"""
    th = protocol["thresholds"]["lookahead"]
    conds = []
    tr = evidence.get("truncation")
    if not isinstance(tr, Mapping):
        conds.append(_cond("truncation_recompute", INSUFFICIENT, "缺因子截断重算一致性证据"))
    else:
        if tr.get("consistent") is False:
            conds.append(_cond("truncation_recompute", FAIL,
                               f"截断重算不一致: {tr.get('note', '')}", **{}))
        else:
            diff = tr.get("max_abs_diff")
            try:
                dv = float(diff)
            except (TypeError, ValueError):
                dv = None
            if dv is None or not math.isfinite(dv) or dv < 0:
                conds.append(_cond("truncation_recompute", INSUFFICIENT,
                                   "截断重算证据缺有效非负 max_abs_diff"))
            else:
                tol = float(th["truncation_max_abs_diff_max"])
                ok = dv <= tol
                conds.append(_cond("truncation_recompute", PASS if ok else FAIL,
                                   f"截断重算 max|diff|={dv:.3e}（容差 {tol:.0e}）",
                                   max_abs_diff=dv))

    asof = evidence.get("asof")
    if not isinstance(asof, Mapping):
        conds.append(_cond("asof_availability", INSUFFICIENT, "缺历史 as-of 可用性核对证据"))
    else:
        fields = asof.get("fields_audited")
        flag = asof.get("all_available_asof")
        if not isinstance(fields, list) or not fields or type(flag) is not bool:
            conds.append(_cond("asof_availability", INSUFFICIENT,
                               "as-of 核对未列字段清单或无结论"))
        elif flag is False:
            conds.append(_cond("asof_availability", FAIL,
                               f"明确前视: 字段/股票池非 as-of 可用: {asof.get('violations', [])}",
                               violations=asof.get("violations", [])))
        else:
            conds.append(_cond("asof_availability", PASS,
                               f"字段与股票池 as-of 可用性核对通过（{len(fields)} 项）"))

    pc = evidence.get("positive_control")
    if not isinstance(pc, Mapping) and bool(th.get("require_positive_control", True)):
        conds.append(_cond("positive_control", INSUFFICIENT,
                           "缺同版本检测器的已知前视阳性对照运行"))
    elif isinstance(pc, Mapping):
        dv = pc.get("detector_version")
        if not dv:
            conds.append(_cond("positive_control", INSUFFICIENT,
                               "阳性对照未记录检测器版本（须同版本可核）"))
        elif type(pc.get("injected")) is not bool or type(pc.get("detected")) is not bool:
            conds.append(_cond("positive_control", INSUFFICIENT,
                               "阳性对照 injected 和 detected 必须为布尔值"))
        elif pc["injected"] and not pc["detected"]:
            conds.append(_cond("positive_control", FAIL,
                               "阳性前视对照未被检测器抓到 → 检测器失败（没被抓到=失败）",
                               detector_version=dv))
        elif pc["injected"] and pc["detected"]:
            conds.append(_cond("positive_control", PASS,
                               f"阳性前视对照被抓到（检测器通过, version={dv}）",
                               detector_version=dv))
        else:
            conds.append(_cond("positive_control", INSUFFICIENT,
                               "未注入阳性对照（injected=False），无法证明检测器有效"))
    return CheckResult("lookahead", _combine([c["state"] for c in conds]), conds)


def check_reproducibility(protocol: Mapping, activity: Mapping,
                          evidence: Mapping) -> CheckResult:
    """可复现类: 版本齐全且与活动一致；干净环境重跑逐日输出在容差内且最终判定一致。"""
    th = protocol["thresholds"]["reproducibility"]
    conds = []
    versions = evidence.get("versions")
    if not isinstance(versions, Mapping):
        conds.append(_cond("versions_match", INSUFFICIENT, "缺数据/代码/依赖/种子版本证据"))
        conds.append(_cond("rerun_match", INSUFFICIENT, "无版本证据时重跑结果不可采信"))
        return CheckResult("reproducibility", INSUFFICIENT, conds)

    missing = [k for k in th["require_versions"] if not versions.get(k)]
    if missing:
        conds.append(_cond("versions_match", INSUFFICIENT, f"版本证据不全: 缺 {missing}"))
        conds.append(_cond("rerun_match", INSUFFICIENT, "版本不全 → 重跑一致性不判"))
    else:
        mism = []
        for key in ("code_version", "data_version"):
            if activity.get(key) is not None and versions.get(key) != activity.get(key):
                mism.append(key)
        seeds_act = activity.get("seeds")
        seed_ev = versions.get("seed")
        if isinstance(seeds_act, list) and seeds_act and seed_ev not in seeds_act:
            mism.append("seed")
        if mism:
            conds.append(_cond("versions_match", FAIL,
                               f"版本与冻结活动不符: {mism}（版本不符=失败）", mismatches=mism))
            conds.append(_cond("rerun_match", INSUFFICIENT, "版本已不符，重跑一致性不推定"))
        else:
            conds.append(_cond("versions_match", PASS,
                               "数据/代码/依赖/种子版本与冻结活动一致"))
            rr = evidence.get("rerun")
            if not isinstance(rr, Mapping):
                conds.append(_cond("rerun_match", INSUFFICIENT, "缺干净环境重跑证据"))
            else:
                tol = float(th["output_abs_tol"])
                diff = rr.get("max_abs_diff")
                vmatch = rr.get("verdict_match")
                if diff is None or vmatch is None:
                    conds.append(_cond("rerun_match", INSUFFICIENT,
                                       "重跑证据缺 max_abs_diff 或 verdict_match"))
                else:
                    dv = float(diff)
                    ok = (dv <= tol) and bool(vmatch) if th["final_verdict_must_match_exactly"] \
                        else (dv <= tol)
                    conds.append(_cond("rerun_match", PASS if ok else FAIL,
                                       f"重跑 max|diff|={dv:.3e}（容差 {tol:.0e}）, "
                                       f"最终判定一致={bool(vmatch)}",
                                       max_abs_diff=dv, verdict_match=bool(vmatch)))
    return CheckResult("reproducibility", _combine([c["state"] for c in conds]), conds)


def check_multiplicity(protocol: Mapping, activity: Mapping, evidence: Mapping) -> CheckResult:
    """多重检验类: 扣费后策略日收益 DSR >= 0.95；试验数来自跨会话完整台账。"""
    th = protocol["thresholds"]["multiplicity"]
    conds = []
    source = evidence.get("source")
    if source != th["required_source"]:
        conds.append(_cond("dsr_net_returns", INSUFFICIENT,
                           f"DSR 输入源={source!r} ≠ {th['required_source']!r}: "
                           "IC 序列 DSR 只能作因子诊断，不得冒称净策略收益 DSR"))
        return CheckResult("multiplicity", INSUFFICIENT, conds)

    net = _series(evidence.get("net_strategy_returns"))
    if net is None or len(net) < th["min_valid_days"]:
        n = 0 if net is None else len(net)
        conds.append(_cond("dsr_net_returns", INSUFFICIENT,
                           f"缺扣费后策略日收益或有效天数不足({n}<{th['min_valid_days']})", n=n))
        return CheckResult("multiplicity", INSUFFICIENT, conds)

    if not bool(evidence.get("ledger_complete")):
        conds.append(_cond("dsr_net_returns", INSUFFICIENT,
                           "跨会话尝试台账不完整 → 试验数不可信（不推定通过）"))
        return CheckResult("multiplicity", INSUFFICIENT, conds)

    n_trials = evidence.get("n_trials")
    try:
        nt = int(n_trials)
    except (TypeError, ValueError):
        nt = 0
    if nt < int(th["min_trials"]):
        conds.append(_cond("dsr_net_returns", INSUFFICIENT,
                           f"试验数缺失/非法(n_trials={n_trials!r})"))
        return CheckResult("multiplicity", INSUFFICIENT, conds)

    # 裁定②（2026-10-16，协议 v1.1.0/AMD-1，独立复验 v4 V4-03）: σ_SR 必须由真实
    # 同批试验 Sharpe 横截面估计; 候选 ICIR 横截面与被代理对象非同一统计对象,
    # 不得作可通过输入。真实横截面暂不可得 → 标条件不足、不出有效 DSR 裁决
    # （选项①: 逐试验净收益数据链建成后启用真实供给, 届时另行升版）。
    sharpe_xs = evidence.get("trials_sharpe_series")
    xs = [float(v) for v in (sharpe_xs or [])
          if isinstance(v, (int, float)) and np.isfinite(v)]
    if len(xs) < int(th["sr_std_min_cross_section"]):
        icir_xs = evidence.get("trials_icir_series") or []
        n_icir = len([v for v in icir_xs
                      if isinstance(v, (int, float)) and np.isfinite(v)])
        conds.append(_cond("dsr_net_returns", INSUFFICIENT,
                           f"缺真实 Sharpe 横截面（有效 trials_sharpe_series={len(xs)}"
                           f"<{th['sr_std_min_cross_section']}，逐试验净收益链未建）→ 裁定②"
                           f"标条件不足、不出 DSR 裁决；候选 ICIR 横截面（{n_icir} 个）"
                           "与被代理对象非同一统计对象，不作替代（复核 v4 V4-03）"))
        return CheckResult("multiplicity", INSUFFICIENT, conds)

    # trials_icir_series 形参=日频试验统计序列换算口径（std×√252 → 年化 σ_SR）;
    # 此处传入语义为真实 per-trial 日频 Sharpe（协议 v1.1.0 OP-8 字段契约）。
    if len(xs) != nt or len(xs) != len(sharpe_xs):
        return CheckResult("multiplicity", INSUFFICIENT,
            [_cond("dsr_net_returns", INSUFFICIENT, "完整 Sharpe 横截面与试验数不一致，禁止丢弃无效试验")])
    dsr = deflated_sharpe(net, nt, trials_sharpe_series=xs, min_obs=th["min_valid_days"])
    if not dsr.sr_std_estimated:
        return CheckResult("multiplicity", INSUFFICIENT,
            [_cond("dsr_net_returns", INSUFFICIENT, "Sharpe 横截面方差不可估")])
    prob = float(dsr.dsr_probability)
    conds.append(_cond("dsr_net_returns", PASS if prob >= th["dsr_probability_min"] else FAIL,
                       f"DSR={prob:.4f}（阈值 >= {th['dsr_probability_min']}）；"
                       f"SR_ann={dsr.sr_annualized}, SR0={dsr.sr0_threshold}, "
                       f"n_trials={dsr.n_trials_used}, sr_std源={dsr.sr_std_source}"
                       "（真实 trials_sharpe_series 横截面）",
                       dsr_probability=prob, n_trials=dsr.n_trials_used,
                       sr_annualized=dsr.sr_annualized, sr0=dsr.sr0_threshold))
    return CheckResult("multiplicity", _combine([c["state"] for c in conds]), conds)


_CHECKS = {
    "statistical": check_statistical,
    "economic": check_economic,
    "robustness": check_robustness,
    "lookahead": check_lookahead,
    "reproducibility": check_reproducibility,
    "multiplicity": check_multiplicity,
}


# --------------------------------------------------------------------------- 三态合成
def compose_verdict(results: Sequence[CheckResult]) -> dict:
    applicable = [r for r in results if r.applicable]
    skipped = [r.category for r in results if not r.applicable]
    invalid_exemptions = [r.category for r in results if not r.applicable
                          and len(str(r.na_reason).strip()) < 10]
    if any(r.state == FAIL for r in applicable):
        overall = FAIL
    elif invalid_exemptions or any(r.state not in (PASS, FAIL) for r in applicable):
        overall = INSUFFICIENT
    elif applicable and all(r.state == PASS for r in applicable):
        overall = PASS
    else:
        overall = INSUFFICIENT          # 防御：无适用检查不推定通过
    return {"verdict": overall, "verdict_zh": _ZH[overall],
            "n_applicable": len(applicable), "exempt_categories": skipped,
            "invalid_exemptions": invalid_exemptions}


def run_final_verdict(protocol_path: os.PathLike | str,
                      activity_path: os.PathLike | str,
                      evidence: Mapping,
                      *, protocol_sha_path: os.PathLike | str | None = None,
                      activity_sha_path: os.PathLike | str | None = None) -> dict:
    """终检入口：双哈希门 → 六类检查 → 三态结论。任一哈希不过即抛 ProtocolGateError。"""
    gate = assert_final_data_allowed(protocol_path, activity_path,
                                     protocol_sha_path, activity_sha_path)
    proto = verify_protocol(protocol_path, protocol_sha_path)[0]
    act = gate["activity"]
    results = [_CHECKS[cat](proto, act, evidence) for cat in _CATEGORIES]
    # Frozen numerical rules alone cannot admit untraceable statistics.
    # This separate versioned input gate leaves archived protocol bytes intact.
    from .statistical_validation import InferencePolicy, evaluate_campaign
    try:
        policy = InferencePolicy(horizon=(act.get("label_spec") or {}).get("horizon_days"))
        campaign = evaluate_campaign(evidence.get("campaign_roster") or {},
            evidence.get("campaign_records") or {}, target=_target_candidate(evidence, act), policy=policy)
    except (TypeError, ValueError):
        campaign = {}
    complete = all((campaign.get(k) or {}).get("status") == "computed"
                   for k in ("fdr", "dsr", "pbo", "reality_check"))
    try:
        target_record = evidence['campaign_records'][_target_candidate(evidence, act)]
        complete = complete and np.array_equal(np.asarray(evidence['ic_series_final']),
            np.asarray(target_record['ic_series']), equal_nan=True)
        complete = complete and np.array_equal(np.asarray(evidence['net_strategy_returns']),
            np.asarray(target_record['net_returns']), equal_nan=True)
        complete = complete and target_record.get('direction') == _frozen_direction(act, _target_candidate(evidence, act))
        # Scalar verdict inputs must agree with the raw campaign recomputation;
        # a second, hand-picked p-value/Sharpe population cannot replace it.
        if complete:
            supplied_p = evidence['candidate_universe']['pvalues']
            actual_p = campaign['fdr']['pvalues']
            complete = set(supplied_p) == set(actual_p) and all(
                np.isclose(float(supplied_p[k]), actual_p[k], rtol=0, atol=1e-12)
                for k in actual_p)
            ids = evidence['campaign_roster']['candidate_ids']
            actual_sr = [float(np.mean(evidence['campaign_records'][k]['net_returns']) /
                               np.std(evidence['campaign_records'][k]['net_returns'], ddof=1))
                         for k in ids]
            supplied_sr = evidence['trials_sharpe_series']
            complete = complete and evidence['n_trials'] == len(ids)
            complete = complete and len(supplied_sr) == len(actual_sr) and np.allclose(
                supplied_sr, actual_sr, rtol=0, atol=1e-12)
    except (KeyError, TypeError, ValueError):
        complete = False
    # This version's economic rule explicitly concerns long-short returns.
    # Our cash-equity long-only journal must not masquerade as a short ledger.
    ls_bound = False
    try:
        ls_bound = (target_record['journal']['return_kind'] == 'long_short_simulated_net'
                    and np.array_equal(np.asarray(evidence['net_ls_returns']),
                                       np.asarray(target_record['net_returns']), equal_nan=True))
    except (KeyError, TypeError, ValueError, UnboundLocalError):
        pass
    results[1].conditions.append(_cond('economic_return_identity_v1', PASS if ls_bound else INSUFFICIENT,
        '多空收益已绑定对应账本' if ls_bound else '缺多空两腿及成本账本；不可用多头收益替代净多空收益'))
    results[1].state = _combine([c['state'] for c in results[1].conditions])
    # Registered search evidence is required, but by itself does not establish
    # an unused evaluation window or a verified opening execution world.
    input_gate = _cond("raw_statistical_evidence_v1", PASS if complete else INSUFFICIENT,
        "完整候选集合和逐笔账本可重算" if complete else "缺完整原始候选集合、同口径净收益账本及可计算统计量")
    results[0].conditions.append(input_gate)
    results[0].state = _combine([c['state'] for c in results[0].conditions])
    comp = compose_verdict(results)
    return {
        "protocol_id": proto.get("protocol_id"),
        "protocol_version": proto.get("version"),
        "protocol_sha256": gate["protocol_sha256"],
        "activity_sha256": gate["activity_sha256"],
        "verdict": comp["verdict"],
        "verdict_zh": comp["verdict_zh"],
        "n_applicable": comp["n_applicable"],
        "exempt_categories": comp["exempt_categories"],
        "invalid_exemptions": comp["invalid_exemptions"],
        "checks": [r.to_dict() for r in results],
        "statistical_input_gate_version": "raw-statistical-evidence/1.0.0",
        "campaign_statistics": campaign,
        "note": "合成对照仅验证判定器语义；本结论不构成真实因子业绩证据（L-5）",
    }
