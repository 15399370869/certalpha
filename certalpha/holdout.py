"""holdout 一次性封存 — 样本外终审闸 (P0-3).

设计目标
--------
fullcheck 的 walk-forward 分段只是「分段稳健性检查」, 不是真正的封存测试段
(其 docstring 早已声明「终评仍须以一次性封存的 holdout 为准」)。本模块把这条
承诺落地:

  1. 按日期把面板切成 train / holdout 两段。
  2. 全部闸门(预筛/DSR/分段/PBO)只在 train 段标定——holdout 段全程不可见。
  3. 因子过了 train 侧闸门后, 才在 holdout 段做**一次**终审: IC 方向须与
     train 一致, 且 |IC| 高于地板阈值。这是 DSR 长样本钝化之后真正兜底的闸。

一次性封存纪律 (评审铁律「测试区间封存」):
  * holdout 起点一旦写入 seal 文件即锁定; 后续任何改起点的重跑会直接抛错,
    防止「换一个切点再试一次」的选择性数据挖掘。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .prescreen import daily_rank_ic
from ._paths import ORIGIN_DIR

DEFAULT_HOLDOUT_START = "2023-09-01"    # 2026-09-08 时间轴切割: 挖掘段硬截断
                                        # 2015-01~2023-08, 确认段 2023-09~2026-09
MINING_END = "2023-08-31"               # 挖掘段终点(硬约束, 预筛/全检不得越界)
DEFAULT_MIN_ABS_IC = 0.005              # holdout 段 IC 地板(比预筛 0.01 更松, 只看方向+非零)

# 一次性封存 seal 落在稳定目录(不在 workdir 内), 这样运行脚本清空 workdir
# (重跑即重置)不会误删 seal —— 防止"换切点重跑"的选择性数据挖掘。
# 按 workdir 路径哈希命名, 不同实验可各有封存, 但同一实验不可改切点。
SEAL_DIR = os.path.join(ORIGIN_DIR, ".holdout_seals")


def seal_path_for(workdir: str | Path,
                  campaign_key: str | None = None) -> str:
    """返回某 workdir 对应的稳定 seal 路径(不在 workdir 内)。

    E-04 修正: 传 campaign_key 时用「协议指纹」命名(见 seal_key_for),
    同一协议(切点+代码+数据)在任何 workdir 下都命中同一 seal ——
    换目录重跑无法绕过封存。无 campaign_key 时保留旧 workdir 哈希命名
    (兼容历史 seal 与直接调用)。
    """
    os.makedirs(SEAL_DIR, exist_ok=True)
    if campaign_key:
        return os.path.join(SEAL_DIR, f"campaign_{campaign_key}.json")
    h = hashlib.sha1(str(workdir).encode("utf-8")).hexdigest()[:16]
    return os.path.join(SEAL_DIR, f"{h}.json")


def seal_key_for(holdout_start: str, code_hash: str = "",
                 data_hash: str = "", protocol_hash: str = "",
                 frozen_shortlist_hash: str = "") -> str:
    """E-04 + R1: campaign 封存键 = sha256(切点 + 代码 + 数据 + 协议 + 冻结候选集)。

    R1 修正: 键纳入 protocol_hash(评价开关/阈值/标签/种子)与
    frozen_shortlist_hash(封存前冻结的候选清单), 使 seal 从"切点锁"升级为
    "campaign 消耗锁"——改协议、改候选集都会产生新 campaign, 不能再读同一
    holdout 段当作独立最终证据。
    """
    proto = json.dumps(
        {"holdout_start": str(holdout_start),
         "code_manifest_hash": str(code_hash or ""),
         "data_manifest_hash": str(data_hash or ""),
         "protocol_hash": str(protocol_hash or ""),
         "frozen_shortlist_hash": str(frozen_shortlist_hash or "")},
        sort_keys=True)
    return hashlib.sha256(proto.encode("utf-8")).hexdigest()[:16]


def frozen_shortlist_path(protocol_hash: str) -> str:
    """R1: 某研究协议下已冻结候选集(FrozenSelectionSet)的持久化路径。"""
    os.makedirs(SEAL_DIR, exist_ok=True)
    return os.path.join(SEAL_DIR, f"frozen_{protocol_hash}.json")


def read_frozen_shortlist_hash(protocol_hash: str) -> str:
    """R1: 读已冻结候选集的 hash(未冻结 → 空串)。

    空集冻结(n_candidates=0)视为无效(旧时序 bug 产物) → 返回空串触发重新冻结,
    否则首个候选过预筛时会因"读到空集 hash"而跳过冻结。
    """
    p = Path(frozen_shortlist_path(protocol_hash))
    if not p.exists():
        return ""
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if int(d.get("n_candidates", 0)) <= 0:
            return ""                     # 空集冻结无效 → 重新冻结
        return str(d.get("hash", ""))
    except (json.JSONDecodeError, OSError, ValueError):
        return ""


def read_frozen_shortlist_candidates(protocol_hash: str) -> set[str] | None:
    """P0-②: 读已冻结候选集的成员(ast_hash 集合)。未冻结/空集/损坏 → None。

    供 holdout 终审前校验: 冻结集已锁定时, 冻结集外的新候选不得复用旧 holdout 段
    (那是"换候选集"的选择性数据挖掘通道)。
    """
    p = Path(frozen_shortlist_path(protocol_hash))
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if int(d.get("n_candidates", 0)) <= 0:
            return None
        return set(d.get("candidates", []))
    except (json.JSONDecodeError, OSError, ValueError):
        return None


def write_frozen_shortlist(protocol_hash: str,
                           candidate_ast_hashes: list[str]) -> str:
    """R1: 首次 holdout 前持久化 FrozenSelectionSet(冻结当前候选清单)。

    返回其 hash。后续同协议运行复用此冻结集, 任何新候选/修改都会因
    frozen_shortlist_hash 变化而生成新 campaign(旧 holdout 已被消耗)。
    """
    cands = sorted({c for c in candidate_ast_hashes if c})
    h = hashlib.sha256(json.dumps(cands, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    payload = {
        "protocol_hash": protocol_hash,
        "hash": h,
        "n_candidates": len(cands),
        "candidates": cands,
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "R1: 冻结候选集 — 首次 holdout 前锁定; 新候选需新 campaign",
    }
    Path(frozen_shortlist_path(protocol_hash)).write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return h


@dataclass
class HoldoutSplit:
    """train / holdout 分割结果。"""
    holdout_start: str
    train_mask: np.ndarray               # 布尔掩码(与日期轴等长)
    holdout_mask: np.ndarray
    n_train: int
    n_holdout: int
    train_eval_mask: np.ndarray          # 去掉边界 embargo 天的 train 评估掩码
    n_train_eval: int

    def train_dates(self, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        return index[self.train_mask]

    def train_eval_dates(self, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        return index[self.train_eval_mask]

    def holdout_dates(self, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        return index[self.holdout_mask]


def split_dates(index: pd.DatetimeIndex,
                holdout_start: str | None = None,
                holdout_frac: float | None = None,
                embargo: int = 0) -> HoldoutSplit:
    """按日期起点(或尾部占比)切 train / holdout。

    优先 holdout_start(日期字符串, 如 "2024-01-01"); 未给则用 holdout_frac(尾部占比)。

    embargo: 边界隔离天数。train 段最靠近切点的 ``embargo`` 天, 其前向标签
    (horizon 日)会跨入 holdout 段, 造成标签泄漏。这些天从 *评估* 掩码
    (train_eval_mask) 中剔除——预筛/全检/DSR 只用 train_eval, 而 holdout
    终审仍用完整 holdout 段。这是 Lopez de Prado 的 purge/embargo 纪律在
    日期切分上的落地(LabelSpec.purge/horizon 即为此而设)。
    """
    idx = pd.DatetimeIndex(index)
    # 掩码必须与调用方原轴同序；静默排序会将 train_mask 套到错误的日期上。
    if idx.hasnans or not idx.is_unique or not idx.is_monotonic_increasing:
        raise ValueError("holdout dates must be valid, unique and increasing")
    if isinstance(embargo, bool) or not isinstance(embargo, (int, np.integer)) or embargo < 0:
        raise ValueError("holdout embargo must be a nonnegative integer")
    if holdout_start is not None:
        cutoff = pd.Timestamp(holdout_start)
        holdout_mask = np.asarray(idx >= cutoff, dtype=bool)
        start_str = str(cutoff.date())
    elif holdout_frac is not None:
        n = len(idx)
        k = max(1, min(n - 1, int(round(n * holdout_frac))))
        holdout_mask = np.zeros(n, dtype=bool)
        holdout_mask[-k:] = True
        start_str = str(idx[-k].date())
    else:
        cutoff = pd.Timestamp(DEFAULT_HOLDOUT_START)
        holdout_mask = np.asarray(idx >= cutoff, dtype=bool)
        start_str = str(cutoff.date())

    n_hold = int(holdout_mask.sum())
    n_train = len(idx) - n_hold
    if n_hold == 0 or n_train == 0:
        raise ValueError(
            f"holdout 切分无效: holdout={n_hold}, train={n_train}; "
            "检查 holdout_start 是否落在面板区间内")
    train_mask = ~holdout_mask
    # 边界隔离: train 段末尾 embargo 天(其标签跨入 holdout)从评估中剔除
    train_eval_mask = train_mask.copy()
    if embargo > 0 and n_train <= embargo:
        raise ValueError("holdout train segment is too short for label embargo")
    if embargo > 0:
        train_eval_mask[np.where(train_mask)[0][-embargo:]] = False
    return HoldoutSplit(
        holdout_start=start_str,
        train_mask=train_mask,
        holdout_mask=holdout_mask,
        n_train=n_train,
        n_holdout=n_hold,
        train_eval_mask=train_eval_mask,
        n_train_eval=int(train_eval_mask.sum()),
    )


def _hac_se(ic_series: pd.Series, lag: int | None = None) -> float:
    """Newey-West HAC 自相关稳健标准误(单序列)。

    重叠标签(horizon>1)使逐日 IC 自相关, i.i.d. se=std/sqrt(n) 低估标准误、
    高估 |z|。HAC 用 Bartlett 核把滞后 L 以内的自协方差计入:
        σ²_HAC = γ₀ + 2 Σ_{k=1..L} (1 - k/(L+1)) γ_k
        se = sqrt(σ²_HAC / n)
    lag 缺省: L = floor(4 * (n/100)^(2/9)) (Newey-West 自动滞后选择)。
    """
    from .statistical_validation import InferencePolicy, hac_mean
    result = hac_mean(ic_series, direction=1,
                     policy=InferencePolicy(horizon=1, min_obs=3, lag=lag))
    return float(result.get("se_hac", float("nan")))


def _legacy_holdout_ic_check(factor: pd.DataFrame, forward_returns: pd.DataFrame,
                     min_stocks: int = 10,
                     min_abs_ic: float = DEFAULT_MIN_ABS_IC,
                     hac_lag: int | None = None,
                     three_level: bool = True) -> dict:
    """封存段终审: 在 holdout 段算 RankIC, 校验 |IC| 地板 + 统计显著性。

    E-05 修正: 重叠标签(horizon>1)使逐日 IC 序列自相关, i.i.d. 标准误
    低估噪声 → 假阳性。现以 Newey-West HAC 稳健标准误(默认自动滞后)的
    z_hac 作为**主判定**, i.i.d. z 保留作诊断(两者差距即自相关证据)。

    输入已是 holdout 段切片(date × stock)。判定:
      pass        : |mean_ic| >= min_abs_ic 且 |z_hac| >= 2.0
      fail        : IC 方向为负(与 train 一致性另判) 或 |mean_ic| 近零
      watch       : (three_level) IC 同号为正但证据不足(低于地板或 z 不显著)
                    → 不发布不入库, 进观察名单, 用未来全新数据一次性终裁
      inconclusive: 有效截面日过少(无法稳健估计)
    方向一致性由调用方(编排壳)与 train 侧 IC 符号对读后给出。
    附带 F4 解析力读数: 本段判定力(MDE/功效曲线), 阈值不再是未校准教条。
    """
    ics = daily_rank_ic(factor, forward_returns, min_stocks=min_stocks)
    n = len(ics)
    valid = ics.dropna()
    if n < 20:
        return {"passed": False, "status": "inconclusive",
                "reason": f"holdout 有效截面日不足({n}<20)",
                "mean_ic": None, "icir": None, "z": None, "z_hac": None,
                "n": n}
    mean_ic = float(valid.mean())
    std_ic = float(valid.std(ddof=1)) if len(valid) > 1 else 0.0
    icir = mean_ic / std_ic if std_ic > 1e-12 else 0.0
    z_iiid = None
    if std_ic > 1e-12:
        z_iiid = float(mean_ic / (std_ic / np.sqrt(len(valid))))
    else:
        z_iiid = 99.0 if abs(mean_ic) > 1e-12 else 0.0
    se_hac = _hac_se(valid, lag=hac_lag)
    if np.isnan(se_hac) or se_hac <= 0:
        z_hac = z_iiid            # 序列太短退 i.i.d.(此时 inconclusive 由下方 n 阈值兜底)
        se_used = std_ic / np.sqrt(len(valid)) if std_ic > 0 else np.nan
    else:
        z_hac = float(mean_ic / se_hac)
        se_used = se_hac
    non_zero = abs(mean_ic) >= min_abs_ic
    significant_hac = abs(z_hac) >= 2.0
    # F4: 解析力 (HAC 膨胀率 = se_hac/se_iid, 由实测给出)
    infl = 1.0
    if std_ic > 1e-12 and np.isfinite(se_used):
        infl = max(1.0, float(se_used / (std_ic / np.sqrt(len(valid)))))
    power = holdout_power_analysis(len(valid), std_ic, min_abs_ic=min_abs_ic,
                                   se_inflation=infl)
    if n < 60:
        status = "inconclusive"
        passed = False
        reason = (f"holdout 样本过短({n}<60), HAC 稳健判定不充分"
                  f"(i.i.d.|z|={abs(z_iiid):.2f}, HAC|z|={abs(z_hac):.2f})")
    elif mean_ic < 0 and abs(mean_ic) >= min_abs_ic and significant_hac:
        status, passed = "fail", False
        reason = f"holdout IC 显著为负(|{mean_ic:.4f}|, HAC|z|={abs(z_hac):.2f})"
    elif not non_zero:
        if three_level and mean_ic > 0:
            status, passed = "watch", False
            reason = (f"holdout IC 为正({mean_ic:.4f})但低于地板({min_abs_ic})"
                      f" → 观察名单, 待全新数据终裁; 本段MDE={power.get('mde_ic_at_z2')}")
        else:
            status, passed = "fail", False
            reason = f"holdout IC 衰减到近零(|{mean_ic:.4f}|<{min_abs_ic})"
    elif not significant_hac:
        if three_level and mean_ic > 0:
            # 方向对但证据不足 → watch (软着陆), 判定力不足时更应 watch 而非杀
            status, passed = "watch", False
            reason = (f"holdout IC 为正({mean_ic:.4f})但证据不足"
                      f"(HAC|z|={abs(z_hac):.2f}<2) → 观察名单, 待全新数据终裁"
                      f"; 本段MDE={power.get('mde_ic_at_z2')}")
        else:
            status, passed = "fail", False
            reason = (f"holdout IC 不显著(HAC|z|={abs(z_hac):.2f}<2; "
                      f"i.i.d.|z|={abs(z_iiid):.2f} 若>2 则为重叠标签自相关导致)"
                      if abs(z_iiid) >= 2.0
                      else f"holdout IC 不显著(HAC|z|={abs(z_hac):.2f}<2)")
    else:
        status, passed = "pass", True
        reason = ""
    return {
        "passed": passed,
        "status": status,
        "reason": reason,
        "mean_ic": round(mean_ic, 5),
        "icir": round(icir, 4),
        "z": round(z_iiid, 3),
        "z_hac": round(z_hac, 3),
        "hac_lag": None if np.isnan(se_hac) else _hac_lag_used(len(valid), hac_lag),
        "n": n,
        "min_abs_ic": min_abs_ic,
        "power": power,
    }


def _hac_lag_used(n: int, lag: int | None) -> int:
    if lag is not None:
        return min(lag, max(1, n - 2))
    return max(1, min(int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))), n - 2))


def holdout_ic_check(factor, forward_returns, min_stocks=10,
                     min_abs_ic=DEFAULT_MIN_ABS_IC, hac_lag=None, three_level=True,
                     *, direction=None, horizon=5, min_obs=60):
    """Shared, directional HAC contract. Missing preregistered direction fails closed.

    Insignificance is insufficient evidence, not evidence of no effect.
    This calculation cannot establish that the supplied window is independent.
    """
    from .statistical_validation import InferencePolicy, hac_mean
    policy = InferencePolicy(horizon=horizon, min_obs=min_obs, lag=hac_lag)
    ics = daily_rank_ic(factor, forward_returns, min_stocks=min_stocks).reindex(factor.index)
    stat = hac_mean(ics, direction=direction, policy=policy)
    passed = stat['status'] == 'pass' and stat['mean'] >= min_abs_ic
    status = 'pass' if passed else ('fail' if stat['status'] == 'fail' else 'inconclusive')
    sd = float(ics.std(ddof=1))
    mean = float(ics.mean()) if ics.notna().any() else None
    return {'passed': passed, 'status': status, 'tri_state': 'pass' if passed else
            ('fail' if status == 'fail' else 'insufficient'),
            'reason': stat.get('reason') or ('' if passed else '未达到冻结效应地板或证据不足'),
            'mean_ic': mean, 'icir': mean / sd if mean is not None and sd > 0 else None,
            'z': None, 'z_hac': stat.get('z_hac'), 'hac_lag': stat.get('hac_lag'),
            'n': int(ics.notna().sum()), 'min_abs_ic': min_abs_ic, 'inference': stat,
            'power': holdout_power_analysis(int(ics.notna().sum()), sd, min_abs_ic=min_abs_ic),
            'independent_confirmation': 'not_established'}


# ---------------------------------------------------------------------------
# F4: 解析力分析 (power analysis) —— 第五层阈值的"仪表盘"
# ---------------------------------------------------------------------------
def holdout_power_analysis(n_obs: int, ic_std: float, z_threshold: float = 2.0,
                           min_abs_ic: float = DEFAULT_MIN_ABS_IC,
                           ic_grid: tuple[float, ...] = (0.005, 0.01, 0.015, 0.02, 0.03, 0.05),
                           se_inflation: float = 1.0) -> dict:
    """把"阈值是不是盲调"变成闭式可答: 判定力 = f(封存段长度, IC噪声)。

    最小可检出 IC (MDE): 真实 |IC| 至少多大才有 50% 概率过 z 闸:
        MDE(z闸) = z_threshold * se,  se = ic_std/sqrt(n) * se_inflation(HAC膨胀)
    功效曲线: power(IC*) = Φ(IC*/se - z_threshold) (单边正态近似)
    地板 binding 判定: 若 MDE(z闸) > min_abs_ic, 则实际门槛由显著性决定,
    IC 地板不 binding —— 阈值不是教条而是封存段长度的显式函数。

    se_inflation: HAC 相对 i.i.d. 的标准误膨胀率(重叠标签/自相关),
    可由实测 z_iid/z_hac 比值给出; 默认 1.0 为保守下界。
    """
    from scipy import stats
    if n_obs < 2 or ic_std <= 0:
        return {"available": False, "reason": "n/IC噪声不足, 无法估计判定力"}
    se = ic_std / np.sqrt(n_obs) * se_inflation
    mde = z_threshold * se
    power = {str(t): round(float(stats.norm.cdf(t / se - z_threshold)), 3)
             for t in ic_grid}
    # 50% 功效所需封存段长度: n = (z*se_infl*σ/IC*)²
    n_for_50 = {str(t): int(np.ceil((z_threshold * se_inflation * ic_std / t) ** 2))
                for t in ic_grid if t > 0}
    binding = "z_gate" if mde > min_abs_ic else "ic_floor"
    return {"available": True, "n_obs": n_obs, "ic_std": round(ic_std, 4),
            "se": round(se, 5), "mde_ic_at_z2": round(mde, 5),
            "floor_binding": binding, "min_abs_ic": min_abs_ic,
            "power_curve": power, "n_days_for_50pct_power": n_for_50,
            "note": ("实际门槛由显著性闸决定(MDE>地板): 阈值非教条, "
                     "是封存段长度×IC噪声的显式函数; IC整体萎缩时应报告"
                     "'判定力不足'而非机械拒绝")}


# ---------------------------------------------------------------------------
# F2: watch 观察名单 —— 三级判定 + 名单封存 (软着陆)
# ---------------------------------------------------------------------------
WATCH_FILE = os.path.join(SEAL_DIR, "watchlist.jsonl")


def append_watch_entry(entry: dict) -> dict:
    """观察名单条目落盘(append-only, 带内容哈希链)。

    纪律: watch 因子已消费过一次封存段 → 最终裁决只能用 seal 起点之后的
    全新数据; 裁决时点由调用方预注册(verdict_due), 不允许反复重判。
    """
    import hashlib
    import json as _json
    global WATCH_FILE
    WATCH_FILE = os.path.join(SEAL_DIR, "watchlist.jsonl")  # 支持测试patch SEAL_DIR
    os.makedirs(SEAL_DIR, exist_ok=True)
    prev_hash = ""
    if os.path.exists(WATCH_FILE):
        with open(WATCH_FILE, "r", encoding="utf-8") as f:
            lines = [ln for ln in f if ln.strip()]
        if lines:
            # N4 修正(2026-09-08 审计): prev 应取上一条的 entry_hash 字段,
            # 原实现对"整行字节"哈希, 与 verify_watchlist_chain 的逐字段链语义错位
            try:
                prev_hash = _json.loads(lines[-1]).get("entry_hash", "")
            except _json.JSONDecodeError:
                prev_hash = hashlib.sha256(lines[-1].encode()).hexdigest()[:16]
    e = dict(entry)
    e["prev_hash"] = prev_hash
    body = _json.dumps(e, ensure_ascii=False, sort_keys=True)
    e["entry_hash"] = hashlib.sha256(body.encode()).hexdigest()[:16]
    with open(WATCH_FILE, "a", encoding="utf-8") as f:
        f.write(_json.dumps(e, ensure_ascii=False) + "\n")
    return e


def read_watchlist() -> list[dict]:
    import json as _json
    path = os.path.join(SEAL_DIR, "watchlist.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [_json.loads(ln) for ln in f if ln.strip()]


def verify_watchlist_chain() -> dict:
    """审计读取(2026-09-08 N4): 校验 watch 名单哈希链完整性。

    append_watch_entry 写入 entry_hash = sha256(body 含 prev_hash), 逐条构成链。
    本函数重算全链并报告第一条断链位置——防篡改此前只"声称"、无强制校验路径。
    返回 {ok, n_entries, broken_at(1-based), detail}。
    """
    import hashlib
    import json as _json
    entries = read_watchlist()
    prev = ""
    for i, e in enumerate(entries, 1):
        body = {k: v for k, v in e.items() if k != "entry_hash"}
        expect = hashlib.sha256(
            _json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
        if e.get("prev_hash") != prev or e.get("entry_hash") != expect:
            return {"ok": False, "n_entries": len(entries), "broken_at": i,
                    "detail": f"第{i}条 prev_hash/entry_hash 校验失败"}
        prev = e.get("entry_hash", "")
    return {"ok": True, "n_entries": len(entries), "broken_at": None, "detail": ""}


def sign_consistency(train_ic: float, holdout_ic: float) -> bool:
    """train 与 holdout 的 IC 方向一致(符号相同)。"""
    return bool(np.sign(train_ic) == np.sign(holdout_ic)) and holdout_ic != 0.0


# ---------------------------------------------------------------------------
# F3: 市场微观结构差异度 —— 区分"过拟合失效"与"制度切换不适用"
# ---------------------------------------------------------------------------

def regime_shift_report(close: pd.DataFrame, amount: pd.DataFrame | None,
                        train_mask: np.ndarray, holdout_mask: np.ndarray,
                        limit_pct_main: float = 0.095,
                        limit_pct_gem: float = 0.19) -> dict:
    """对比训练段/封存段的组合级市场结构指标, 输出差异度读数.

    动机(2026-09-07 审计): 封存切点固定 2024-01-01, 期间印花税下调(2023-08)、
    量化监管收紧(2024)等制度变化可能使因子"因不适用而失效", 与"因背答案而
    失效"是两种结论——前者应标记 re-evaluate, 不应记为过拟合。
    指标: 日收益横截面波动、日均换手代理(amount/市值缺位时用 amount 分位数)、
    涨跌停触及家数占比(主板/GEM 分板块阈值代理)。
    """
    ret = close.pct_change()

    def _seg_stats(mask):
        r = ret.iloc[mask]
        a = amount.iloc[mask] if amount is not None else None
        cs_vol = float(r.std(axis=1).mean())          # 横截面日波动
        ts_vol = float(r.mean(axis=1).std())          # 市场日收益时序波动
        # 触及涨跌停: 主板阈值/GEM(30x/68x)阈值, 按代码前缀分板块
        codes = r.columns
        gem = np.array([str(c).startswith(("30", "68")) for c in codes])
        thr = np.where(gem, limit_pct_gem, limit_pct_main)
        hit = (r.abs() >= thr).sum(axis=1) / max(len(codes), 1)
        out = {"cs_vol": cs_vol, "ts_vol": ts_vol,
               "limit_hit_share": float(hit.mean()), "n_days": int(mask.sum())}
        if a is not None:
            out["amount_median"] = float(a.median(axis=1).mean())
        return out

    tr, ho = _seg_stats(train_mask), _seg_stats(holdout_mask)

    def _ratio(k):
        base = tr.get(k)
        if base is None or k not in ho or abs(base) < 1e-12:
            return None
        return round(ho[k] / base, 3)

    shifts = {k: _ratio(k) for k in ("cs_vol", "ts_vol", "limit_hit_share", "amount_median")
              if _ratio(k) is not None}
    # 差异巨大判据: 任一核心指标偏离 >40% 或 涨跌停占比翻倍
    big = any(abs(v - 1.0) > 0.4 for v in shifts.values())
    return {"train": {k: (round(v, 5) if isinstance(v, float) else v)
                      for k, v in tr.items()},
            "holdout": {k: (round(v, 5) if isinstance(v, float) else v)
                        for k, v in ho.items()},
            "shift_ratios": shifts,
            "regime_shift_detected": bool(big),
            "note": ("封存段失效且 regime_shift_detected=True 时, 证书应标注"
                     "'因市场结构切换导致的不适用(待重估)', 与过拟合区分; "
                     "阈值: 任一结构指标偏离>40%")}


# ---------------------------------------------------------------------------
# 一次性封存 seal — 防止换切点重跑
# ---------------------------------------------------------------------------

def read_seal(seal_path: str | Path) -> dict | None:
    """读封存; E-04 fail-closed: 损坏/不可解析 → 抛错(不可当未封存重写)。

    文件不存在 → None(未封存, 可写入)。存在但 JSON 损坏 → RuntimeError,
    防止「删掉/写坏 seal 再重跑一次」的选择性数据挖掘。
    """
    p = Path(seal_path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise RuntimeError(
            f"holdout seal 损坏(fail-closed, 不可重写): {p} — {e}") from e


def write_seal(seal_path: str | Path, holdout_start: str, workdir: str,
               protocol_tag: str = "") -> dict:
    """写封存; 交叉链 code/data manifest hash(若已配置), 防"旧数据+旧代码+新切点"重评分。

    E-04 fail-closed: code/data manifest hash 为空 → 抛错(无指纹的封存无意义,
    无法证明未换代码/数据)。
    protocol_tag: 人类可读的研究协议标签(随 protocol_hash 一并绑定到 campaign)。
    """
    from ._paths import CACHE_DIR
    from .manifests import code_manifest_hash, data_manifest_hash
    code_h = code_manifest_hash()
    data_h = data_manifest_hash(CACHE_DIR)
    if not code_h:
        raise RuntimeError(
            "write_seal 失败: code_manifest_hash 为空(fail-closed)。"
            "请先运行 scripts/make_code_manifest.py 生成代码指纹")
    if not data_h:
        raise RuntimeError(
            "write_seal 失败: data_manifest_hash 为空(fail-closed)。"
            "请先运行 scripts/make_data_manifest.py 生成数据指纹")
    payload = {
        "holdout_start": holdout_start,
        "first_used_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "workdir": str(workdir),
        "code_manifest_hash": code_h,
        "data_manifest_hash": data_h,
        "seal_kind": "campaign",
        "protocol_tag": str(protocol_tag or ""),
        "note": "一次性封存: 切点+代码版本+数据版本+研究协议同时锁定, 任一变化即重跑失败",
    }
    Path(seal_path).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                               encoding="utf-8")
    return payload


def enforce_seal(seal_path: str | Path, holdout_start: str) -> None:
    """若 seal 已存在: 校验 (1) 切点一致 (2) code/data manifest hash 与当前一致。

    E-04 fail-closed: seal 或当前 code/data hash 任一为空 → 终止
    (旧协议 seal 无法证明未换数据, 不静默跳过)。
    """
    seal = read_seal(seal_path)
    if seal is None:
        return
    if seal.get("holdout_start") != holdout_start:
        raise ValueError(
            f"holdout 已封存于 {seal.get('holdout_start')}, 本次请求 {holdout_start} —— "
            "一次性封存不可换切点重跑(选择性数据挖掘)")
    # P0 任务4: 交叉链 —— 若 seal 和当前都记录了 code/data hash 且不一致, 拒绝
    from ._paths import CACHE_DIR
    from .manifests import code_manifest_hash, data_manifest_hash
    cur_code = code_manifest_hash()
    cur_data = data_manifest_hash(CACHE_DIR)
    seal_code = str(seal.get("code_manifest_hash") or "")
    seal_data = str(seal.get("data_manifest_hash") or "")
    if not seal_code or not cur_code:
        raise RuntimeError(
            f"holdout seal 缺 code_manifest_hash(fail-closed): {seal_path} —— "
            "旧协议 seal 无法证明代码版本; 请显式人工确认后删除该 seal 再重跑")
    if not seal_data or not cur_data:
        raise RuntimeError(
            f"holdout seal 缺 data_manifest_hash(fail-closed): {seal_path} —— "
            "旧协议 seal 无法证明数据版本; 请显式人工确认后删除该 seal 再重跑")
    if seal_code != cur_code:
        raise RuntimeError(
            f"holdout seal 的 code_manifest_hash={seal_code[:16]}.. 与当前={cur_code[:16]}.. 不一致 —— "
            "代码版本已变化, 封存结果不可复现(请用新 workdir 或显式删除 seal)")
    if seal_data != cur_data:
        raise RuntimeError(
            f"holdout seal 的 data_manifest_hash={seal_data[:16]}.. 与当前={cur_data[:16]}.. 不一致 —— "
            "数据版本已变化, 封存结果不可复现(请用新 workdir 或显式删除 seal)")


def ensure_seal(seal_path: str | Path, holdout_start: str, workdir: str,
                protocol_tag: str = "", protocol_hash: str = "",
                holdout_end: str = "", data_hash: str = "") -> dict:
    """返回 seal(已存在则校验, 不存在则写入)。

    F4 修复(2026-09-07 实验者偏差审计): 旧设计 seal 键含 protocol_hash ——
    改阈值/开关即得新 campaign key、新 seal, 封存段可被"换协议"反复查看,
    0.35% 错杀审计只防误杀不防故意放行。现加全局消耗登记:
    (data_hash, holdout_start) 一经首次使用即登记; 新协议再碰同一封存段
    必须显式声明 reproduction_of(复现旧结论)才放行, 否则拒绝。
    """
    # G1/G5 修复(2026-09-08 第三轮审计): 首用判定改为返回值直传, 不再走
    # os.environ 握手(ThreadingHTTPServer 并发下 B 可抢走 A 的 FIRST_USE 标志,
    # 且 write_seal 抛错后标志残留进程环境被无关运行误消费)。
    # holdout_end: 面板末日, 供重叠度判定(缺省=开区间尾巴)。
    is_first = _enforce_global_holdout_registry(holdout_start, protocol_hash,
                                                data_hash=data_hash,
                                                holdout_end=holdout_end)
    enforce_seal(seal_path, holdout_start)
    seal = read_seal(seal_path)
    if seal is None:
        seal = write_seal(seal_path, holdout_start, workdir, protocol_tag=protocol_tag)
    if is_first and protocol_hash:
        register_holdout_consumption(holdout_start, protocol_hash,
                                     data_hash=data_hash,
                                     holdout_end=holdout_end)
    return seal


REGISTRY_FP = os.path.join(SEAL_DIR, "holdout_consumption_registry.json")

# G1(2026-09-08 第三轮审计): 切点重叠度阈值 —— 新切点封存段与已消耗段重叠
# ≥50%(按较短段计)即视为同段消耗。阈值在看数据前固化, 与 F4 同纪律。
OVERLAP_SHARE = 0.5


def _seg_days(start: str, end: str) -> float:
    """[start, end) 的自然日跨度; end 空 = 开区间尾巴(用哨兵 2100-01-01)."""
    import datetime as _dt
    s = _dt.date.fromisoformat(str(start)[:10])
    e = _dt.date.fromisoformat(str(end)[:10]) if end else _dt.date(2100, 1, 1)
    return max((e - s).days, 0)


def _read_registry(path: str | Path | None = None) -> tuple[dict, list]:
    """读封存消耗登记, 兼容两种落盘格式 → (entries_by_key, regimes).

    旧(生产默认, 历史落盘): flat {data_hash|holdout_start: entry}
    新(可注入测试/带制度标注): {"entries": [entry...], "regimes": [mig...]}
    同键多条 entries 自动合并 protocol。
    """
    fp = Path(path or REGISTRY_FP)
    try:
        raw = json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}, []
    if isinstance(raw, dict) and "entries" in raw:
        by: dict[str, dict] = {}
        for e in raw.get("entries", []) or []:
            k = f"{e.get('data_hash', '')}|{e.get('holdout_start', '')}"
            ent = by.setdefault(k, {"first_used_at": "", "protocol_hashes": [],
                                    "holdout_end": "", "regime": ""})
            if not ent["first_used_at"]:
                ent["first_used_at"] = (e.get("consumed_at")
                                        or e.get("first_used_at", ""))
            phs = ([e["protocol_hash"]] if e.get("protocol_hash")
                   else list(e.get("protocol_hashes", [])))
            ent["protocol_hashes"] = list(
                dict.fromkeys(ent["protocol_hashes"] + phs))
            ent["holdout_end"] = ent["holdout_end"] or e.get("holdout_end", "")
            ent["regime"] = ent["regime"] or e.get("regime", "")
        return by, list(raw.get("regimes", []) or [])
    return (raw if isinstance(raw, dict) else {}), []


def _write_registry(path: str | Path, reg_entries: list,
                    regimes: list) -> None:
    """新格式落盘(entries+regimes) —— 仅注入路径使用, 生产保持旧 flat."""
    os.makedirs(Path(path).parent, exist_ok=True)
    Path(path).write_text(
        json.dumps({"entries": reg_entries, "regimes": regimes},
                   ensure_ascii=False, indent=1), encoding="utf-8")


def migrate_holdout_regime(registry_or_start=None, reason: str = "",
                           authorized_by_env: bool = False, *,
                           new_start: str = "",
                           registry_path: str | Path | None = None) -> dict:
    """协议级时间轴迁移: 显式建立新封存段制度(留痕, 不静默绕过 G1).

    背景(2026-09-08 时间轴切割): 挖掘段硬性截断为 2015-01~2023-08,
    确认段 2023-09~2026-09 —— 新切点与旧已消耗段日历重叠是**协议重构**
    的必然结果, 不是"换切点重看"的作弊通道。两者必须可区分:
      · 作弊通道: 同一协议下滑切点 → G1 拒绝(不变)
      · 协议重构: 显式迁移, 需 reason + 环境变量授权, 永久落盘审计

    诚实约束(写入登记, 报告层必须披露): 新封存段中与旧消耗段重叠的
    子窗口**不再是未看过的数据**, 只有"从未被任何已登记段覆盖"的部分
    才算一次性封存证据。
    """
    # 参数归一: 首参可为 registry 路径(测试注入)或 new_start(生产调用)
    if isinstance(registry_or_start, Path) or (
            isinstance(registry_or_start, str)
            and str(registry_or_start).lower().endswith(".json")):
        registry_path = registry_or_start
        if not new_start:
            raise ValueError("注入模式迁移须显式给出 new_start=")
    else:
        if registry_or_start:
            new_start = str(registry_or_start)
    reason = (reason or "").strip()
    if len(reason) < 10:
        raise ValueError("迁移必须给出 ≥10 字理由(协议重构依据), 拒绝静默绕过 G1")
    if not authorized_by_env:
        raise RuntimeError(
            "封存制度迁移需显式授权: 设 CERTALPHA_HOLDOUT_MIGRATION=<理由> 后重试")
    mig_fp = Path(SEAL_DIR) / "holdout_regime_migrations.json"
    _inj = registry_path is not None
    try:
        if _inj:
            # 注入模式(测试/迁移工具): regimes 内嵌在 registry JSON 里
            _, _regs = _read_registry(registry_path)
            migs = _regs
        else:
            migs = json.loads(mig_fp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        migs = []
    for m in migs:
        if m.get("new_start") == str(new_start)[:10]:
            return m  # 幂等: 同一新切点重复迁移返回既有记录
    if _inj:
        reg, _ = _read_registry(registry_path)
        consumed = [{"key": k, "first_used_at": e.get("first_used_at"),
                     "holdout_end": e.get("holdout_end", ""),
                     "protocols": len(e.get("protocol_hashes", []))}
                    for k, e in reg.items() if "|" in k]
    else:
        try:
            reg = json.loads(Path(REGISTRY_FP).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            reg = {}
        consumed = [{"key": k, "first_used_at": e.get("first_used_at"),
                     "holdout_end": e.get("holdout_end", ""),
                     "protocols": len(e.get("protocol_hashes", []))}
                    for k, e in reg.items() if "|" in k]
    rec = {"migration_id": f"MIG{len(migs)+1:03d}",
           "new_start": str(new_start)[:10],
           "reason": reason,
           "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "supersedes": consumed}
    migs.append(rec)
    if _inj:
        # 注入模式: regimes 与 entries 同文件落盘, 生产语义不变
        reg_now, regs_now = _read_registry(registry_path)
        entries = [{"holdout_start": k.split("|", 1)[1],
                    "data_hash": k.split("|", 1)[0],
                    "protocol_hashes": e.get("protocol_hashes", []),
                    "first_used_at": e.get("first_used_at", ""),
                    "holdout_end": e.get("holdout_end", ""),
                    "regime": e.get("regime", "")}
                   for k, e in reg_now.items() if "|" in k]
        _write_registry(registry_path, entries, regs_now + [rec])
    else:
        os.makedirs(SEAL_DIR, exist_ok=True)
        mig_fp.write_text(json.dumps(migs, ensure_ascii=False, indent=1),
                          encoding="utf-8")
    return rec


def _load_regime_migrations() -> list[dict]:
    try:
        return json.loads((Path(SEAL_DIR) / "holdout_regime_migrations.json"
                           ).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []


def _overlap_share(a_start, a_end, b_start, b_end) -> float:
    """两段 [start,end) 的重叠占较短段比例(0~1)."""
    import datetime as _dt
    D = lambda x, default: (_dt.date.fromisoformat(str(x)[:10]) if x
                            else default)
    FAR = _dt.date(2100, 1, 1)
    s1, e1 = D(a_start, None), D(a_end, FAR)
    s2, e2 = D(b_start, None), D(b_end, FAR)
    ov = (min(e1, e2) - max(s1, s2)).days
    if ov <= 0:
        return 0.0
    shorter = min((e1 - s1).days, (e2 - s2).days)
    return ov / max(shorter, 1)


def _enforce_global_holdout_registry(*args, holdout_start: str = "",
                                     protocol_hash: str = "",
                                     data_hash: str = "",
                                     holdout_end: str = "",
                                     registry_path: str | Path | None = None,
                                     campaign: str = "") -> bool:
    """封存段全局一次性: 与已消耗段重叠≥50% 的切点视为同段.

    G1 修复: 旧设计按切点精确字符串判"同段" —— 切点滑一天(封存段 99% 重叠)
    即得新 key 放行; 工作台 _dynamic_holdout 每次换区间切点必变, F4 形同虚设。
    现按重叠度归并: 与任一已登记段重叠≥OVERLAP_SHARE 即命中该段。
    命中后语义:
      · 同切点+同协议 → 放行(确定性复跑, 无新信息)
      · 切点不同(哪怕同协议) → 拒绝 —— 滑切点=对几乎同一段数据取新读数,
        正是"换切点重看"通道; 显式 CERTALPHA_HOLDOUT_REPRODUCTION 才放行
      · 新协议+同切点 → 拒绝(F4 原语义)
    未命中 → 返回 True(首用, 由调用方在 write_seal 成功后登记)。

    协议级时间轴迁移(2026-09-08)语义: migrate_holdout_regime 只豁免它
    **声明的那个新切点**(如 2023-09-01)不被旧制度消耗段拦截 —— 协议重构
    必然覆盖旧段; 其他切点(如滑到 2024-01-01)与旧段重叠仍拒, 否则迁移
    就成了"一次授权、无限滑切点"的新作弊通道。诚实披露: 新封存段与旧
    消耗段重叠的子窗口不是"未看过的数据", 报告层必须标注。

    registry_path 注入(测试/迁移工具用): 指定登记文件(新格式 entries+
    regimes); 缺省读生产 flat 登记。位置参数兼容两种调用式:
      (holdout_start, protocol_hash, data_hash=..., holdout_end=...)      生产
      (registry_path, holdout_start, data_hash, protocol_hash, campaign)  注入
    """
    if args:
        first = args[0]
        if isinstance(first, (Path,)) or (isinstance(first, str)
                                          and first.endswith(".json")):
            registry_path = first
            rest = args[1:]
            if len(rest) > 0:
                holdout_start = rest[0]
            if len(rest) > 1:
                data_hash = rest[1]
            if len(rest) > 2:
                protocol_hash = rest[2]
            if len(rest) > 3:
                campaign = rest[3]
        else:
            if not holdout_start:
                holdout_start = first
            if len(args) > 1 and not protocol_hash:
                protocol_hash = args[1]
            if len(args) > 2 and not data_hash:
                data_hash = args[2]
            if len(args) > 3 and not holdout_end:
                holdout_end = args[3]
    if not data_hash:
        from ._paths import CACHE_DIR
        from .manifests import data_manifest_hash
        data_hash = data_manifest_hash(CACHE_DIR)
    if not data_hash:
        return False  # 无数据指纹的旧路径不阻塞(enforce_seal 自有 fail-closed)
    reg, embedded_migs = _read_registry(registry_path)
    migs = embedded_migs if registry_path is not None else _load_regime_migrations()
    declared_starts = {str(m.get("new_start", ""))[:10] for m in migs}
    exempt_old_regime = holdout_start in declared_starts
    key = f"{data_hash}|{holdout_start}"
    entry = reg.get(key)
    if entry is not None:
        declared = os.environ.get("CERTALPHA_HOLDOUT_REPRODUCTION", "")
        if protocol_hash and protocol_hash in entry.get("protocol_hashes", []):
            return False  # 同切点同协议正常复跑 —— 放行
        if declared and declared in entry.get("protocol_hashes", []):
            return False  # 显式复现已登记协议 —— 放行, 不新增消耗
        raise RuntimeError(
            f"封存段已被消耗(全局登记): data_hash={data_hash[:12]}.. holdout_start={holdout_start} "
            f"首用于 {entry.get('first_used_at')} (协议数={len(entry.get('protocol_hashes', []))})。"
            "换阈值/换协议重跑同一切点 = 实验者偏差通道(F4): 拒绝。"
            "如为复现旧协议结论, 设 CERTALPHA_HOLDOUT_REPRODUCTION=<旧 protocol_hash>。")
    # G1: 精确 key 未命中 ≠ 新段 —— 与已登记段做重叠检测。
    # 扫描跨 data_hash 全部条目: 封存段是日历窗口概念, 换数据集再看
    # 同一段时间仍是"重看封存段"(数据版本豁免只作用于精确切点的同协议复跑)。
    for k, e in reg.items():
        if "|" not in k:
            continue
        # 显式迁移声明的切点: 不被"旧制度"(MIG000/未标注)消耗段拦截 ——
        # 协议重构必然覆盖旧段。其他切点(含滑一天的 2024-01-01 类)不豁免,
        # 与旧段重叠仍拒, 堵住"一次授权、无限滑切点"通道。
        _rec_regime = e.get("regime") or "MIG000"
        if exempt_old_regime and _rec_regime == "MIG000":
            continue
        consumed_start = k.split("|", 1)[1]
        consumed_end = e.get("holdout_end", "")
        sh = _overlap_share(holdout_start, holdout_end,
                            consumed_start, consumed_end)
        if sh >= OVERLAP_SHARE:
            declared = os.environ.get("CERTALPHA_HOLDOUT_REPRODUCTION", "")
            if declared and declared in e.get("protocol_hashes", []):
                continue  # 显式复现旧协议: 不因重叠段被拦
            raise RuntimeError(
                f"封存段切点重叠(G1 防换切点重看): 请求切点 {holdout_start} 与已消耗段 "
                f"{consumed_start}(首用 {e.get('first_used_at')}) 重叠 {sh:.0%} ≥ {OVERLAP_SHARE:.0%} —— "
                "滑动切点看几乎同一段封存数据 = 选择性数据挖掘通道, 拒绝。"
                "如为复现已登记协议结论, 设 CERTALPHA_HOLDOUT_REPRODUCTION=<旧 protocol_hash>;"
                "如确需新封存段, 须经 migrate_holdout_regime 显式迁移(只豁免声明切点)。")
    return True  # 首用


def register_holdout_consumption(holdout_start: str, protocol_hash: str,
                                 data_hash: str = "",
                                 holdout_end: str = "") -> None:
    """seal 成功写入后调用: 把 (data_hash, 切点) → protocol 记入全局登记.

    G1: 同时记录 holdout_end(段尾), 供后续切点重叠度判定。
    """
    if not data_hash:
        from ._paths import CACHE_DIR
        from .manifests import data_manifest_hash
        data_hash = data_manifest_hash(CACHE_DIR)
    if not data_hash:
        return
    key = f"{data_hash}|{holdout_start}"
    try:
        reg = json.loads(Path(REGISTRY_FP).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        reg = {}
    entry = reg.get(key)
    if entry is None:
        entry = {"first_used_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "protocol_hashes": [],
                 "regime": (_load_regime_migrations()[-1]["migration_id"]
                            if _load_regime_migrations() else "MIG000")}
        reg[key] = entry
    if holdout_end:
        entry["holdout_end"] = str(holdout_end)[:10]
    if protocol_hash and protocol_hash not in entry["protocol_hashes"]:
        entry["protocol_hashes"].append(protocol_hash)
    os.makedirs(SEAL_DIR, exist_ok=True)
    Path(REGISTRY_FP).write_text(json.dumps(reg, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
