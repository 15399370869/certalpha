# -*- coding: utf-8 -*-
"""pku_factor_evaluate — FactorLab 度量引擎 (mine/select 两段共用)。

只暴露纯函数与 Context 构建; 不写任何产物 (写盘归 pku_factor_lab / pku_factor_promote)。
窗口切分与 pku_alpha_select 逐字同式 (mine=前60%, EMB=5 purge, select=后40%)。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from certalpha import pku_factor_runtime as tf  # noqa: E402
from certalpha.pku_selection import daily_top_sets  # noqa: E402
from pku_alpha_select import build_y5  # noqa: E402
from certalpha import pku_data as tm  # noqa: E402
from certalpha.orchestrator import compile_expression  # noqa: E402
from certalpha.prescreen import daily_rank_ic  # noqa: E402
from certalpha.evaluation_protocol import (  # noqa: E402
    default_protocol_ref, get_protocol,
)

RUNS = REPO / "certalpha_runs" / "pku_ml"
OUTER_PROTOCOL_REF = default_protocol_ref("outer")
OUTER_PROTOCOL = get_protocol(OUTER_PROTOCOL_REF)
EMB = int(OUTER_PROTOCOL["folds"]["embargo_days"])
TOP_K = int(OUTER_PROTOCOL["top_k"]["value"])
_FOLD_ITEMS = OUTER_PROTOCOL["folds"]["items"]
TRAIN_END = {int(x["fold"]): x["train_end"] for x in _FOLD_ITEMS}
MINING_BOUND = {1: "<=2019-10", 2: "<=2020-05", 3: "<=2020-12", 4: "<=2022-03"}
# outer = ml_protocol_v1.1 outer_folds val 段 (validation 实验专用, fl_v1 不触)
VAL = {int(x["fold"]): (x["outer_start"], x["outer_end"])
       for x in _FOLD_ITEMS}


INPUT_SHUFFLE_FIELDS = ("volume", "amount")


def _block_shuffle_fields(df: pd.DataFrame, seed: int,
                          fields=INPUT_SHUFFLE_FIELDS, block: int = 20) -> pd.DataFrame:
    """v2 输入负对照 (复审 C 项裁决): 仅置换量价流动性字段的 20 日块 —
    与协议 v2 "volume and amount shuffled jointly in 20-trading-day blocks" 对齐。
    零假设 = 搜索器是否过度利用该类输入; 其余字段保持原时序。
    fail-closed: 钉死字段在 panel 中缺失即抛错 (绝不静默退化成"无置换")。"""
    cols = df.columns
    if isinstance(cols, pd.MultiIndex):
        try:
            lvl = cols.get_level_values("field")
        except Exception as exc:
            raise ValueError(f"[neg] MultiIndex 缺 field 层 fail-closed: {exc}") from exc
        present = set(lvl)
        sel = [c for c, f in zip(cols, lvl) if f in set(fields)]
    else:
        present = set(cols)
        sel = [c for c in cols if c in set(fields)]
    missing = [f for f in fields if f not in present]
    if missing:
        raise ValueError(f"[neg] 置换字段缺失 fail-closed: {missing}; "
                         f"present={sorted(map(str, present))}")
    if not sel:
        raise ValueError(f"[neg] 无列可置换 fail-closed: fields={fields}")
    out = df.copy()
    # 位置赋值: sub 的 index 是被置换的日期, 按索引对齐会把置换悄悄抵消;
    # 只取 values 按行位赋回 — 语义 = 日期 t 处取 t' = pi(t) 的字段值。
    out[sel] = _block_shuffle_frame(df[sel], seed, block).to_numpy()
    return out


def _block_shuffle_frame(df: pd.DataFrame, seed: int, block: int = 20) -> pd.DataFrame:
    """按 block 行为单位置换值矩阵 (index/columns 保留) — 负对照专用。

    标签置换 (y5): 破坏因子-标签时序配对; 输入噪声 (panel): 打断输入时序对齐。
    保持 NaN 结构随块搬移, 使 label_valid 与置换后标签自洽 (mask 在置换后重算)。
    """
    rng = np.random.default_rng(seed)
    vals = df.to_numpy()
    T = len(vals)
    nblk = int(np.ceil(T / block))
    order = rng.permutation(nblk)
    parts = [vals[i * block:(i + 1) * block] for i in order]
    new = np.vstack(parts)[:T]
    if len(new) < T:                      # 尾块补齐
        new = np.vstack([new, vals[T - (T - len(new)):]])
    return pd.DataFrame(new, index=df.index, columns=df.columns)


class _LRU:
    def __init__(self, cap: int = 6):
        self.cap, self.d = cap, {}

    def get(self, expr: str):
        v = self.d.pop(expr, None)
        if v is None:
            return None
        self.d[expr] = v
        return v

    def put(self, expr: str, v) -> None:
        self.d[expr] = v
        while len(self.d) > self.cap:
            self.d.pop(next(iter(self.d)))


class FoldContext:
    """单折 mine/select 切分 + 基准面 + incumbent 缓存 + 探针上下文。"""

    def __init__(self, k: int, close: pd.DataFrame, lim: pd.DataFrame,
                 y5: pd.DataFrame, valid: pd.DataFrame,
                 tradable: pd.DataFrame, panel: pd.DataFrame,
                 vol_ter: pd.Series, exp_dir: Path):
        self.k = k
        self.close, self.lim, self.y5 = close, lim, y5
        self.valid, self.tradable, self.panel = valid, tradable, panel
        self.vol_ter = vol_ter
        self.idx = y5.index
        train_end = pd.Timestamp(TRAIN_END[k])
        tr_pos = np.flatnonzero(self.idx <= train_end)
        n_tr = len(tr_pos)
        mine_end_i = int(0.6 * n_tr) - 1
        sel_start_i = mine_end_i + 1
        self.mine_eval = tr_pos[: sel_start_i - EMB]
        self.sel_eval = tr_pos[sel_start_i: tr_pos[-1] - EMB + 1]
        self.s0, self.s1 = self.idx[self.mine_eval[0]], self.idx[self.mine_eval[-1]]
        self.q0, self.q1 = self.idx[self.sel_eval[0]], self.idx[self.sel_eval[-1]]
        self.in_mine = np.zeros(len(self.idx), dtype=bool)
        self.in_mine[self.mine_eval] = True
        self.in_sel = np.zeros(len(self.idx), dtype=bool)
        self.in_sel[self.sel_eval] = True
        # ── outer 段 (validation 实验): ml_protocol val 段, 只评估不回灌 ──
        v0, v1 = pd.Timestamp(VAL[k][0]), pd.Timestamp(VAL[k][1])
        outer_pos = np.flatnonzero((self.idx >= v0) & (self.idx <= v1))
        if len(outer_pos) == 0:
            raise SystemExit(f"fold{k}: outer 段为空, y5.index 未覆盖 {v0.date()}..{v1.date()}")
        self.outer_eval = outer_pos
        self.o0, self.o1 = self.idx[self.outer_eval[0]], self.idx[self.outer_eval[-1]]
        self.in_outer = np.zeros(len(self.idx), dtype=bool)
        self.in_outer[self.outer_eval] = True
        self.outer_mask2d = valid.to_numpy() & self.in_outer[:, None]
        self.y_outer = y5.where(self.outer_mask2d)
        self.trad_outer = tradable.loc[self.o0:self.o1]
        self.y_outer_slice = y5.loc[self.o0:self.o1]
        self.mine_mask2d = valid.to_numpy() & self.in_mine[:, None]
        self.sel_mask2d = valid.to_numpy() & self.in_sel[:, None]
        self.y_mine = y5.where(self.mine_mask2d)
        self.y_sel = y5.where(self.sel_mask2d)
        self.trad_mine = tradable.loc[self.s0:self.s1]
        self.trad_sel = tradable.loc[self.q0:self.q1]
        self.y_mine_slice = y5.loc[self.s0:self.s1]
        self.y_sel_slice = y5.loc[self.q0:self.q1]
        self.lru = _LRU(6)
        # incumbents = 该折 D2 已选 top20 (只读)
        selj = json.load(open(exp_dir / "alpha" / f"fold{k}_selected.json",
                              encoding="utf-8"))
        self.incumbents = [(t["expression"], int(t.get("direction", 1)))
                           for t in selj["top"]]
        self._inc_vals: dict[str, pd.DataFrame] = {}
        self._inc_sets_sel = None

    def values(self, expr: str) -> pd.DataFrame:
        v = self.lru.get(expr)
        if v is None:
            f = compile_expression(tf._Spec(expr), self.panel)(self.panel)
            if isinstance(f, pd.Series):
                f = f.to_frame()
            f = f.reindex(index=self.idx, columns=self.close.columns)
            v = f.where(np.isfinite(f.to_numpy(copy=False))).astype(np.float32)
            self.lru.put(expr, v)
        return v

    def incumbent_values(self, expr: str) -> pd.DataFrame:
        if expr not in self._inc_vals:
            while len(self._inc_vals) >= 20:
                self._inc_vals.pop(next(iter(self._inc_vals)))
            f = compile_expression(tf._Spec(expr), self.panel)(self.panel)
            if isinstance(f, pd.Series):
                f = f.to_frame()
            f = f.reindex(index=self.idx, columns=self.close.columns)
            self._inc_vals[expr] = f.where(
                np.isfinite(f.to_numpy(copy=False))).astype(np.float32)
        return self._inc_vals[expr]

    def incumbent_sets_sel(self) -> list[frozenset]:
        """incumbent 在 select 段的 Top20 持仓 (带方向)。"""
        if self._inc_sets_sel is None:
            out = []
            for expr, d in self.incumbents:
                v = self.incumbent_values(expr) * d
                sets, _ = daily_top_sets(v.loc[self.q0:self.q1], self.trad_sel,
                                         n_top=TOP_K)
                out.append([frozenset(s) if s is not None else frozenset() for s in sets])
            self._inc_sets_sel = out
        return self._inc_sets_sel


def _seg_stats(ic: pd.Series) -> dict:
    ic = ic.dropna()
    if len(ic) == 0:
        return {"ic_mean": np.nan, "icir": np.nan, "n_days": 0,
                "pos_month_share": np.nan, "worst_month_ic": np.nan,
                "state_consistency": np.nan, "worst_state_ic": np.nan}
    ic_mean = float(ic.mean())
    icir = ic_mean / max(float(ic.std(ddof=1)), 1e-9) if len(ic) > 1 else np.nan
    monthly = ic.groupby(ic.index.to_period("M")).mean()
    pos_share = float((np.sign(monthly) == np.sign(ic_mean)).mean()) \
        if ic_mean != 0 else float((monthly > 0).mean())
    worst_month = float(monthly.min())
    return {"ic_mean": ic_mean, "icir": float(icir), "n_days": int(len(ic)),
            "pos_month_share": pos_share, "worst_month_ic": worst_month}


def evaluate(fc: FoldContext, expression: str, direction: int,
             segment: str, want_daily: bool = False) -> dict:
    """段内度量: IC 族 + 稳定性 + 换手 + novelty (+select 段 incumbent 重叠)。

    segment ∈ {"mine", "select", "outer"}; outer 为 validation 实验专用段,
    不含 select 专属 Jaccard 块 (独立性检验按规格在外折训练期做)。
    want_daily=True 时返回值含 ic_daily = {Timestamp: float} (供风险调整选择器/
    日度 bootstrap, fl_v1 默认 False 不受影响)。
    """
    if segment == "mine":
        mask2d, y = fc.mine_mask2d, fc.y_mine
        q0, q1, trad = fc.s0, fc.s1, fc.trad_mine
    elif segment == "select":
        mask2d, y = fc.sel_mask2d, fc.y_sel
        q0, q1, trad = fc.q0, fc.q1, fc.trad_sel
    elif segment == "outer":
        mask2d, y = fc.outer_mask2d, fc.y_outer
        q0, q1, trad = fc.o0, fc.o1, fc.trad_outer
    else:
        raise ValueError(f"unknown segment: {segment}")
    v = fc.values(expression) * direction
    _min_stocks = int(OUTER_PROTOCOL["thresholds"]["min_cross_section_stocks"])
    ic = daily_rank_ic(v.where(mask2d), y, min_stocks=_min_stocks).dropna()
    out = _seg_stats(ic)
    if want_daily:
        out["ic_daily"] = {pd.Timestamp(d): float(x) for d, x in ic.items()}
    # coverage: 段内 mask 位置上因子非 NaN 占比
    vm = fc.values(expression).to_numpy()[mask2d]
    out["coverage"] = float(np.isfinite(vm).mean()) if vm.size else 0.0
    # 波动状态三分一致性 (段内)
    consistency, worst_state = np.nan, np.nan
    if len(ic):
        states = []
        for lab in ("low", "mid", "high"):
            days = ic.index[fc.vol_ter.reindex(ic.index).values == lab]
            if len(days) >= 10:
                states.append(float(ic.reindex(days).mean()))
        if states:
            sgn = np.sign(out["ic_mean"]) or 1.0
            consistency = float(np.mean([np.sign(s) == sgn for s in states]))
            worst_state = float(min(states))
    out["state_consistency"] = consistency
    out["worst_state_ic"] = worst_state
    # 换手 (Jaccard, 段内逐日)
    sets, _ = daily_top_sets(v.loc[q0:q1], trad, n_top=TOP_K)
    to = [1 - len(a & b) / len(a | b) for a, b in zip(sets, sets[1:]) if a and b]
    out["turnover"] = float(np.mean(to)) if to else np.nan
    # novelty = 1 - max|corr vs incumbents| (段内 mask, 绝对值 → 与方向无关)
    vals_self = fc.values(expression).to_numpy()
    max_rho = 0.0
    n_comparable = 0
    for expr_i, _d in fc.incumbents:
        vi = fc.incumbent_values(expr_i).to_numpy()
        m = mask2d & np.isfinite(vals_self) & np.isfinite(vi)
        if int(m.sum()) <= 1000:
            continue
        c = np.corrcoef(vals_self[m].astype(np.float64),
                        vi[m].astype(np.float64))[0, 1]
        if np.isfinite(c):
            n_comparable += 1
            max_rho = max(max_rho, abs(float(c)))
    out["n_comparable_incumbents"] = n_comparable
    out["max_abs_corr_incumbent"] = max_rho if n_comparable else np.nan
    out["novelty"] = 1.0 - max_rho if n_comparable else np.nan
    # select 段: Top20 持仓 Jaccard vs incumbents (最大者)
    if segment == "select":
        sets_cand = [frozenset(s) if s is not None else frozenset() for s in sets]
        max_j, sum_j, n_j = 0.0, 0.0, 0
        for sets_i in fc.incumbent_sets_sel():
            js = [len(a & b) / len(a | b)
                  for a, b in zip(sets_cand, sets_i) if a and b]
            if js:
                m_j = float(np.mean(js))
                max_j = max(max_j, m_j)
                sum_j += m_j
                n_j += 1
        out["top20_jaccard_max"] = max_j if n_j else np.nan
        out["top20_jaccard_mean"] = sum_j / n_j if n_j else np.nan
    return out


def pit_vol_labels(mkt_vol: pd.Series, min_hist: int = 250) -> pd.Series:
    """审计P0-4 (2026-10-10): 市场波动状态的 point-in-time 三分标签。

    原实现 pd.qcut(mkt_vol.rank(method="first"), 3) 对全样本排序 — 某历史日属于
    low/mid/high 取决于未来多年分布, 违反 point-in-time。本函数每个日期 t 的阈值
    只由 <=t 的 expanding 分位决定 (前 min_hist 个有效日阈值未满 → 标签 NaN,
    状态指标自然跳过该日, 不回填不补值)。
    性质 (PIT): 修改序列未来段不改变历史日期的标签。
    """
    q_lo = mkt_vol.expanding(min_hist).quantile(1.0 / 3.0)
    q_hi = mkt_vol.expanding(min_hist).quantile(2.0 / 3.0)
    mv = mkt_vol.to_numpy(dtype=np.float64)
    lo = q_lo.to_numpy(dtype=np.float64)
    hi = q_hi.to_numpy(dtype=np.float64)
    lab = np.full(len(mv), np.nan, dtype=object)
    # 显式有效观测计数门: expanding 分位的 min_periods 对 NaN 行为不透明 —
    # 只有 <=t 的有效观测数 >= min_hist 才打标签 (测试 T6d 钉死该语义)。
    n_valid = mkt_vol.notna().cumsum().to_numpy()
    ok = np.isfinite(mv) & np.isfinite(lo) & np.isfinite(hi) & (n_valid >= min_hist)
    lab[ok & (mv <= lo)] = "low"
    lab[ok & (mv > lo) & (mv <= hi)] = "mid"
    lab[ok & (mv > hi)] = "high"
    return pd.Series(lab, index=mkt_vol.index)


def build_global(label_shuffle_seed: int | None = None,
                 input_shuffle_seed: int | None = None):
    """全局基底 (panel 只建一次)。

    负对照开关 (validation 协议 anti_overfit):
      label_shuffle_seed — y5 按 20 日块置换后才建 masks (label_valid 自洽);
      input_shuffle_seed — 仅 volume/amount 两字段按 20 日块置换 (v2 口径,
                           打断输入-标签时序对齐, 保留边缘分布。
    默认 None = 与 fl_v1 完全同路径。
    """
    t0 = time.time()
    close, lim, y5 = build_y5()
    if label_shuffle_seed is not None:
        y5 = _block_shuffle_frame(y5, label_shuffle_seed)
        print(f"[ctx] label block-shuffle seed={label_shuffle_seed} applied", flush=True)
    masks = tm.build_training_mask(close, y5, flag_limit_up=lim,
                                   universe_member=tm.load_panel("train", "universe_member").reindex_like(close),
                                   is_tradable=tm.load_panel("train", "is_tradable").reindex_like(close))
    valid = masks["eval_valid"]
    tradable = masks["tradable"]
    panel = tf.build_multifield_panel("train", end=close.index[-1])
    if input_shuffle_seed is not None:
        panel = _block_shuffle_fields(panel, input_shuffle_seed)
        print(f"[ctx] input block-shuffle fields={list(INPUT_SHUFFLE_FIELDS)} block=20 "
              f"seed={input_shuffle_seed} (v2 口径: 仅量价流动性字段, 与协议 "
              f"negative_control.input_shuffle 对齐; 其余字段时序保持)", flush=True)
    cs_ret = close.pct_change(fill_method=None).mean(axis=1)
    mkt_vol = cs_ret.rolling(20).std()
    vol_ter = pit_vol_labels(mkt_vol)   # 审计P0-4: PIT 状态标签 (函数可单测)
    print(f"[ctx] global built {time.time() - t0:.0f}s T={len(y5.index)}",
          flush=True)
    return close, lim, y5, valid, tradable, panel, vol_ter


def main() -> None:
    """自检入口: python scripts/pku_factor_evaluate.py --selftest (fold1 单因子干跑)。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--expr", default="close / ts_mean(close, 20) - 1")
    args = ap.parse_args()
    if not args.selftest:
        ap.error("本模块由 pku_factor_lab/promote 导入; 独立入口仅 --selftest")
    close, lim, y5, valid, tradable, panel, vol_ter = build_global()
    fc = FoldContext(args.fold, close, lim, y5, valid, tradable, panel,
                     vol_ter, RUNS / "pku_oof_v1")
    print(f"[selftest] fold{args.fold} mine=[{fc.s0.date()}..{fc.s1.date()}] "
          f"sel=[{fc.q0.date()}..{fc.q1.date()}] incumbents={len(fc.incumbents)}")
    for seg in ("mine", "select"):
        m = evaluate(fc, args.expr, 1, seg)
        print(f"[selftest] {seg}: {json.dumps(m, ensure_ascii=False, default=str)}")


if __name__ == "__main__":
    main()
