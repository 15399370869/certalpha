# -*- coding: utf-8 -*-
"""pku_portfolio — D3 组合与成本 (B0/B1/B2 x Gross / 固定费率 Net / 冲击成本 Net)。

W_CAP 裁定 (用户裁定 2026-10-11 方案B, 分层执行):
 正式/交易层 cap_policy=strict_5pct_with_cash_residual (默认): 单名目标权重硬上限 5%;
  n>=20 → Top-20 每只 5% (满仓); 1<=n<20 → 每只 5% + 现金残留 1-0.05n;
  n=0 → 全现金 (卖光旧持仓); 不得提权/放宽门槛/递补凑满仓。
 研究层 cap_policy=research_unconstrained: 候选内等权摊满 (单名可 >5%) 仅限探索;
  产物 --out 必须 research_ 前缀隔离, 正式 portfolio/成本/outer/holdout 流程
  只允许经 load_formal_run() 读取 (非正式口径 fail-closed 拒绝)。
 机器字段: cap_policy/weight_cap/eligible_count/selected_count/invested_weight/
  cash_weight/cap_binding/unconstrained_research_mode + cap_records 逐调仓记录。
规则 (组合层预注册不变): 调仓每 5 交易日; 信号 t 收盘, 成交 t+1 开盘;
 估值停牌沿用前收 ffill;
 新目标 ∪ 旧持仓构造交易计划, 先卖后买, 买盘按可用现金等比缩放; 现金/权益护栏 fail-closed.

成本模型 v2 (2026-10-10 用户令"完善成本" — 按成本审计 P0/P1 + execution-protocol v1.1):
  执行约束 (三口径一致): 执行日 t+1 涨停不买 / 跌停不卖 / 停牌无价 → 顺延挂单;
    单票参与率 <= part_cap x ADV20(as-of t) [审计P0-5: 开盘模型不用执行日全天成交额];
    未成交顺延, 超 order_horizon=5 交易日取消;
    冲击与参与率分母 ADV20/σ20 均 as-of t 收盘 (shift(1), 不用 t+1 全天成交额)。
  成本A 固定费率 Net: 佣金 max(2.5bp, 最低 5 CNY/订单) + 过户 0.1bp + 印花税按日历
    (2023-08-28 前 10bp 卖出 — OOF/开发窗全程 10bp; 之后 5bp) + 滑点 5bp/边 (进成交价)。
  成本B 冲击成本 Net: 固定费率 + 冲击 = min(100bp, 0.5 x σ20 x sqrt(order_cny/ADV20) x 1e4),
    order_cny = |Δw| x NAV x AUM (AUM=5000万, 币种单位与 amount 一致), 冲击进成交价。
  Gross = 执行约束保留、费用/滑点/冲击置零 (execution gross 口径, 非理想换手)。
  v1 产物 (pku_port_v1, summary.csv) 冻结不动, 仍为 v1 成本口径; v2 见 pku_port_v2 与 validation §十。
  未接入 (P2 遗留, 如实声明): 整手取整、ST/新股资格、公司行动、最低佣金补差舍入到分、成本情景网格。
  腿 = B0 公式因子(基线) / B1 最佳 ML OOF / B2 等权融合(截面 rank 平均: ML+DL+蒸馏)
输入 = 三条腿的得分面板 (date x stock parquet) + panel K线; 腿缺失则 fail-fast 不造数。
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np
import pandas as pd

from certalpha import pku_data as tm
from certalpha.evaluation_protocol import (
    assert_protocol_binding, bind_protocol, default_protocol_ref, get_protocol,
)

DATA = tm.DATA
RUNS = REPO / "certalpha_runs" / "pku_portfolio"

# 本脚本用于读取/重放历史 D3 组合产物，其字段契约固定属于 v4。
# 新的正式组合执行链使用 portfolio_execution@5.0.0；若这里跟随 default，
# 会把旧产物静默解释成新协议，既破坏复现也会造成字段错配。
EVAL_PROTOCOL_REF = "pku_portfolio@4.0.0"
EVAL_PROTOCOL = get_protocol(EVAL_PROTOCOL_REF)
_COST = EVAL_PROTOCOL["cost_model"]
_TOP = EVAL_PROTOCOL["top_k"]
REBAL_N = int(EVAL_PROTOCOL["rebalance_frequency"]["trading_days"])
TOP_K = int(_TOP["value"])
W_CAP = float(_TOP["single_name_cap"])
CAP_POLICY_FORMAL = str(_TOP["cap_policy"])
CAP_POLICY_RESEARCH = "research_unconstrained"         # 研究探索层 (显式标识, 禁入正式流)
CAP_POLICIES = (CAP_POLICY_FORMAL, CAP_POLICY_RESEARCH)
CAP_FIELD_KEYS = ("cap_policy", "weight_cap", "unconstrained_research_mode",
                  "eligible_count", "selected_count", "invested_weight",
                  "cash_weight", "cap_binding", "cap_binding_count")
COMMISSION_BP = float(_COST["commission_bps"])
COMMISSION_MIN_CNY = float(_COST["minimum_commission_cny"])
TRANSFER_BP = float(_COST["transfer_bps"])
SLIP_FIXED_BP = float(_COST["fixed_slippage_bps_per_edge"])

# ── 成本模型 v2 (2026-10-10 审计 P0/P1; 参数全部取自 execution-protocol v1.1) ──
COST_MODEL = str(_COST["version"])
INITIAL_AUM_CNY = float(_COST["initial_aum_cny"])
PART_CAP = float(_COST["participation_cap"])
ORDER_HORIZON_DAYS = int(_COST["order_horizon_trading_days"])
IMPACT_K = float(_COST["impact_k"])
IMPACT_CAP_BP = float(_COST["impact_cap_bps"])
STAMP_REDUCE_DATE = pd.Timestamp(_COST["stamp_change_date"])
STAMP_BP_BEFORE = float(_COST["stamp_bps_before_2023_08_28"])
STAMP_BP_AFTER = float(_COST["stamp_bps_after_2023_08_27"])


def stamp_bp(day) -> float:
    """印花税日历 (仅卖出)。"""
    return STAMP_BP_AFTER if pd.Timestamp(day) >= STAMP_REDUCE_DATE else STAMP_BP_BEFORE


def load_panel(name: str) -> pd.DataFrame:
    # 赛题冻结面板的兼容适配器；正式 CSMAR 研究走 certalpha.pit_data.get_panel。
    return tm.load_panel("train", name)


def cs_rank(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank(axis=1, pct=True)


def simulate(scores: pd.DataFrame, close: pd.DataFrame, op: pd.DataFrame,
             amount: pd.DataFrame, lim_up: pd.DataFrame, lim_dn: pd.DataFrame,
             rebal_abs: np.ndarray, cost_mode: str,
             aum_cny: float = INITIAL_AUM_CNY,
             part_cap: float = PART_CAP,
             cap_policy: str = CAP_POLICY_FORMAL,
             signal_eligibility: pd.DataFrame | None = None) -> dict:
    """单腿回测 (成本模型 v2)。cost_mode ∈ {none, fixed, impact}。

    v2 相对 v1 (2026-10-10 审计 P0/P1 修复):
      P0-1 执行日 t+1 涨停不买 (顺延, 与跌停不卖对称) — v1 只在信号日剔除
      P0-2 冲击 = min(100bp, 0.5*σ20*sqrt(order_cny/ADV20)*1e4), order_cny 经 AUM
           统一币种 (v1 用归一化净值÷真实成交额, 单位不一致 → 冲击≈0)
      P0-3 参与率上限 part_cap×ADV20(as-of t) [审计P0-5 修正可见性]; 未成交顺延, 超 5 交易日取消
      P0-6 量纲不变式: fill/target/cash 全按初始AUM归一化, CNY=归一值×initial_aum;
           不得乘当前权益 eq (曾致冲击/参与率随净值路径漂移 — 审计P0-6)
      P1-2 ADV20/σ20 as-of t 收盘 shift(1) (v1 用 t+1 全天成交额, 有可得性问题)
      P1-5 印花税按日历 10/5bp (v1 固定 5bp, 低估开发窗历史卖出税)
      P1-6 最低佣金 5 CNY/订单; 滑点+冲击进成交价 (v1 滑点现金附加, 不改持股)
    执行约束 (参与率/涨跌停/停牌顺延) 对三口径一致 (execution gross);
    费用/滑点/冲击只在 fixed/impact 计提。旧意图被新信号整体取代。
    """
    if cost_mode not in ("none", "fixed", "impact"):
        raise ValueError(f"cost_mode 非法: {cost_mode!r}")   # 审计 P1-2: 不用 assert
    if cap_policy not in CAP_POLICIES:
        raise ValueError(f"cap_policy 非法: {cap_policy!r}")  # 裁定B: fail-closed
    idx = close.index
    cols = close.columns
    if signal_eligibility is None:
        signal_eligibility = np.isfinite(close) & (close > 0)
    if (not signal_eligibility.index.equals(idx)
            or not signal_eligibility.columns.equals(cols)):
        raise ValueError("信号时点交易掩码与价格面板未对齐")
    signal_eligibility = signal_eligibility.fillna(False).astype(bool)
    close_v = close.ffill()                      # 估值用前收 (停牌沿用)
    shares = pd.Series(0.0, index=cols)
    cash = 1.0
    equity, tos, costs = [], [], []
    rebal_set = set(int(i) for i in rebal_abs if int(i) < len(idx) - 1)
    # as-of 可见性: shift(1) → 执行日 t+1 只见 t 及以前 (协议: 冲击数据 as-of t 收盘)
    adv20 = amount.rolling(20, min_periods=5).mean().shift(1)
    sig20 = close.pct_change(fill_method=None).rolling(20, min_periods=5).std().shift(1)
    colpos = {c: i for i, c in enumerate(cols)}
    adv_v = adv20.to_numpy(dtype=np.float64)
    sig_v = sig20.to_numpy(dtype=np.float64)
    # 审计P0-5: amt_v(执行日全天成交额) 已移除防误用 — 开盘模型只见 t 及以前
    lu_v = lim_up.to_numpy(dtype=bool)
    ld_v = lim_dn.to_numpy(dtype=bool)
    active: dict = {}   # code -> {"sig": 信号日序, "target": 目标归一化市值, "next": 下次执行日序}
    cap_records: list = []   # 裁定B: 逐调仓 cap 诊断 (eligible/selected/inv/cash/binding)
    traded_since = cost_since = 0.0

    def _impact_bps(j: int, epos: int, notional_cny: float) -> float:
        if notional_cny <= 0:
            return 0.0
        a, sg = adv_v[epos, j], sig_v[epos, j]
        if not np.isfinite(a) or a <= 0 or not np.isfinite(sg):
            return IMPACT_CAP_BP      # 历史<5日 / 缺流动性 → 直接 cap (v1.1 保守规则)
        return float(min(IMPACT_CAP_BP,
                         IMPACT_K * sg * np.sqrt(notional_cny / a) * 1e4))

    for t in range(len(idx) - 1):
        px_close = close_v.iloc[t]
        eq_t = cash + float((shares * px_close).fillna(0.0).sum())

        # ---- t 收盘: 生成调仓目标 (新信号整体取代旧挂单意图) ----
        if t in rebal_set:
            if traded_since != 0.0 or cost_since != 0.0:
                tos.append(traded_since / max(eq_t, 1e-12))
                costs.append(cost_since)
                traded_since = cost_since = 0.0
            s = scores.iloc[t].where(signal_eligibility.iloc[t]).replace(
                [np.inf, -np.inf], np.nan).dropna()
            lu = lim_up.iloc[t].reindex(s.index).fillna(True)
            s = s[~lu.astype(bool)]              # 信号日涨停剔除 (既有研究规则)
            n_elig = int(len(s))
            if n_elig > 0:
                top = s.sort_values(ascending=False).head(TOP_K)
                n_sel = int(len(top))
                # 裁定B 正式层: 每只固定 W_CAP (n>=20 即 1/20=5% 满仓; n<20 现金残留,
                # 不提权/不放宽门槛/不递补凑满仓 — 集中度诊断 = cash_weight/cap_binding)
                # 研究层 research_unconstrained: 保留等权摊满 (单名可>5%, 显式标识)
                w_each = (W_CAP if cap_policy == CAP_POLICY_FORMAL
                          else 1.0 / n_sel)
                w = pd.Series(w_each, index=top.index)
                plan = {c: float(w[c] * eq_t) for c in top.index}
                for c in shares.index:
                    if float(shares[c]) != 0.0 and c not in plan:
                        plan[c] = 0.0            # 旧持仓不在新目标 → 全额卖出
                active = {c: {"sig": t, "target": float(tv), "next": t + 1}
                          for c, tv in plan.items()}
            else:
                n_sel, w_each = 0, 0.0
                if cap_policy == CAP_POLICY_FORMAL:
                    # 裁定B n=0 → 全现金: 卖光旧持仓 (不留僵尸目标)
                    plan = {c: 0.0 for c in shares.index if float(shares[c]) != 0.0}
                    active = {c: {"sig": t, "target": 0.0, "next": t + 1}
                              for c in plan.keys()}
            _inv = float(w_each * n_sel)
            cap_records.append({
                "date": str(idx[t].date()), "eligible_count": n_elig,
                "selected_count": n_sel, "w_each": float(w_each),
                "invested_weight": _inv, "cash_weight": 1.0 - _inv,
                "cap_binding": bool(cap_policy == CAP_POLICY_FORMAL
                                    and n_sel < TOP_K)})

        # ---- t+1 open: 执行 (新单 + 挂单续单) ----
        epos = t + 1
        if active:
            px_open = op.iloc[epos]
            aum = float(aum_cny)   # 审计P0-6: 账户=初始AUM归一化; CNY一律 ×aum, 不得乘当前权益
            done = set()
            intents = []                          # [code, delta, fill, p, j]
            for code, od in active.items():
                if epos - od["sig"] > ORDER_HORIZON_DAYS:
                    done.add(code)                # 超时取消 (order_horizon)
                    continue
                if od["next"] != epos:
                    continue
                p = float(px_open.get(code, np.nan))
                if not (np.isfinite(p) and p > 0):
                    od["next"] = epos + 1         # 停牌/无有效开盘价 → 顺延
                    continue
                cur = float(shares.get(code, 0.0)) * p
                delta = float(od["target"]) - cur
                if abs(delta) < 1e-12:
                    done.add(code)                # 已达目标
                    continue
                j = colpos[code]
                if delta < 0 and bool(ld_v[epos, j]):
                    od["next"] = epos + 1         # 跌停不卖 → 顺延
                    continue
                if delta > 0 and bool(lu_v[epos, j]):
                    od["next"] = epos + 1         # P0-1 执行日涨停不买 → 顺延
                    continue
                # 审计P0-5: 开盘执行禁用执行日全天成交额(开盘不可知);
                # 参与率流动性 = ADV20 as-of t (adv_v 已 shift(1), 与冲击分母同源同可见性)
                liq = adv_v[epos, j]
                part_lim_cny = float(liq) if np.isfinite(liq) and liq > 0 else 0.0
                max_norm = part_cap * part_lim_cny / max(aum, 1.0)
                fill = delta if abs(delta) <= max_norm else np.sign(delta) * max_norm
                if abs(fill) <= 1e-15:
                    od["next"] = epos + 1         # 参与率 0 → 顺延
                    continue
                intents.append([code, delta, fill, p, j])

            def _apply(code, delta, fill, p, j):
                nonlocal cash, traded_since, cost_since
                notional_cny = abs(fill) * aum   # 审计P0-6: fill已按初始AUM归一, 再乘eq是二次缩放
                ibps = _impact_bps(j, epos, notional_cny) if cost_mode == "impact" else 0.0
                slip = SLIP_FIXED_BP if cost_mode != "none" else 0.0
                adj = (slip + ibps) / 1e4
                # 滑点+冲击进成交价: 股数按参考价 p 成交 (到达目标无残差),
                # 现金按不利方向结算 — 买多付 fill*adj / 卖少收 |fill|*adj,
                # 两方向权益同向受损 (若股数也用调价, 卖出会凭空造权益 — v2 修复)
                shares[code] = float(shares.get(code, 0.0)) + fill / p
                if fill > 0:
                    cash -= fill * (1.0 + adj)
                else:
                    cash += (-fill) * (1.0 - adj)
                traded_since += abs(fill)
                if cost_mode != "none":
                    comm = max(COMMISSION_BP / 1e4 * notional_cny, COMMISSION_MIN_CNY)
                    trf = TRANSFER_BP / 1e4 * notional_cny
                    stp = stamp_bp(idx[epos]) / 1e4 * notional_cny if fill < 0 else 0.0
                    fee_norm = (comm + trf + stp) / aum
                    adj_norm = adj * abs(fill)          # 滑点+冲击 (经济摩擦)
                    # 单一记账: adj 的现金侧已在 fill*(1±adj) 结算里,
                    # 此处只扣费用 + 记账 (若再 cash -= adj_norm 就是双计)
                    cash -= fee_norm
                    cost_since += fee_norm + adj_norm

            intents.sort(key=lambda x: x[2])      # 卖出 (负) 在前: 先卖回笼
            for it in intents:
                if it[2] < 0:
                    _apply(*it)
            buys = [it for it in intents if it[2] >= 0]

            def _buy_cash_need(it):
                _c, _d, f, _p, jj = it
                ncy = f * aum   # 审计P0-6 同上
                ib = _impact_bps(jj, epos, ncy) if cost_mode == "impact" else 0.0
                sl = SLIP_FIXED_BP if cost_mode != "none" else 0.0
                return f * (1.0 + (sl + ib) / 1e4)

            bsum = sum(_buy_cash_need(it) for it in buys)
            avail = max(cash, 0.0) * 0.999        # 留 0.1% 支付买入费用
            scale = 1.0 if bsum <= 1e-12 or avail >= bsum else (avail / bsum)
            for it in buys:
                it[2] = it[2] * scale
                if it[2] > 1e-15:
                    _apply(*it)
            for it in intents:                    # 完成度判定: 全额意图执行完 → 完结
                code, delta, fill, _p, _j = it
                if abs(fill - delta) <= 1e-12:
                    done.add(code)
                else:                             # 参与率/现金截断 → 顺延
                    active[code]["next"] = epos + 1
            for c in done:
                active.pop(c, None)
            if cash < -0.10 * max(eq_t, 1e-6):
                raise RuntimeError(f"[portfolio] 现金穿仓 fail-closed: t={idx[epos]} "
                                   f"cash={cash:.4f} eq_t={eq_t:.4f}")

        eqv = cash + float((shares * close_v.iloc[epos]).fillna(0.0).sum())
        if eqv < 0:
            raise RuntimeError(f"[portfolio] 权益为负 fail-closed: t={idx[epos]} eq={eqv:.4f}")
        equity.append(eqv)

    if (traded_since != 0.0 or cost_since != 0.0) and equity:
        tos.append(traded_since / max(equity[-1], 1e-12))
        costs.append(cost_since)
    eq = pd.Series(equity, index=idx[1:])
    _last = cap_records[-1] if cap_records else {
        "eligible_count": 0, "selected_count": 0, "w_each": 0.0,
        "invested_weight": 0.0, "cash_weight": 1.0, "cap_binding": False}
    return {"equity": eq,
            "turnover": float(np.mean(tos)) if tos else 0.0,
            "cost": float(np.sum(costs)),
            "cost_model": COST_MODEL,
            "aum_cny": float(aum_cny), "part_cap": float(part_cap),
            "pending_cancelled": int(len(active)),
            # ── W_CAP 裁定B (用户裁定 2026-10-11) 机器化字段 ──
            "cap_policy": cap_policy,
            "weight_cap": (W_CAP if cap_policy == CAP_POLICY_FORMAL else None),
            "unconstrained_research_mode": bool(cap_policy == CAP_POLICY_RESEARCH),
            "eligible_count": int(_last["eligible_count"]),
            "selected_count": int(_last["selected_count"]),
            "invested_weight": float(_last["invested_weight"]),
            "cash_weight": float(_last["cash_weight"]),
            "cap_binding": bool(_last["cap_binding"]),
            "cap_binding_count": int(sum(r["cap_binding"] for r in cap_records)),
            "cap_records": cap_records}

def load_formal_run(run_dir) -> dict:
    """正式流程唯一读取口: 非 strict_5pct 口径的产物一律 fail-closed 拒绝。

    裁定B: research_unconstrained (研究无约束) 结果不得进入正式 portfolio /
    成本 / outer / holdout 流程 — 调用方必须经由本函数读 run.json。
    """
    d = json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8"))
    cp = d.get("rules", {}).get("cap_policy")
    if cp != CAP_POLICY_FORMAL:
        raise RuntimeError(f"[portfolio] 非正式口径产物禁止进入正式流程: "
                           f"cap_policy={cp!r} @ {run_dir}")
    return d


def metrics(eq: pd.Series, name: str) -> dict:
    r = eq.pct_change().dropna()
    if len(r) < 2:
        return {"name": name, "n": int(len(r))}
    ann = float(r.mean() * 252)
    vol = float(r.std(ddof=1) * np.sqrt(252))
    sharpe = ann / vol if vol > 0 else float("nan")
    dd = float((eq / eq.cummax() - 1).min())
    return {"name": name, "ann_ret": ann, "ann_vol": vol, "sharpe": sharpe,
            "maxdd": dd, "n_days": int(len(r))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b0", required=True, help="公式因子得分面板 parquet (date x stock)")
    ap.add_argument("--b1", required=True, help="最佳 ML OOF 得分面板 parquet")
    ap.add_argument("--dl", default="", help="DL 因子得分面板 (B2 腿, 可空)")
    ap.add_argument("--distill", default="", help="蒸馏公式因子面板 (B2 腿, 可空)")
    ap.add_argument("--out", default="pku_port_v1")
    ap.add_argument("--cap-policy", choices=list(CAP_POLICIES),
                    default=CAP_POLICY_FORMAL,
                    help="裁定B: 正式层=strict_5pct_with_cash_residual (默认); "
                         "research_unconstrained 仅研究, --out 须 research_ 前缀")
    args = ap.parse_args()
    if (args.cap_policy == CAP_POLICY_RESEARCH
            and not args.out.startswith("research_")):
        sys.exit(f"[portfolio] 研究无约束口径的 --out 必须以 research_ 开头 "
                 f"(防止研究产物混入正式目录): {args.out!r}")

    for p in (args.b0, args.b1):
        if not Path(p).is_file():
            sys.exit(f"[portfolio] 缺腿文件 fail-fast: {p}")

    t0 = time.time()
    tm.require_unlagged_market_prices()
    close = load_panel("close")
    op = load_panel("open")
    amount = load_panel("amount")
    lim_up = load_panel("flag_limit_up")
    lim_dn = load_panel("flag_limit_down")
    universe = load_panel("universe_member")
    source_tradable = load_panel("is_tradable")
    dev_end = close.index[close.index < tm.FINAL_VAL_START][-1]
    close, op, amount = close.loc[:dev_end], op.loc[:dev_end], amount.loc[:dev_end]
    lim_up, lim_dn = lim_up.loc[:dev_end], lim_dn.loc[:dev_end]
    signal_eligibility = (universe.loc[:dev_end].fillna(False).astype(bool)
                          & source_tradable.loc[:dev_end].fillna(False).astype(bool)
                          & np.isfinite(close) & (close > 0))
    _binding = bind_protocol(
        EVAL_PROTOCOL_REF, universe_id="pku_all_a",
        universe_type="point_in_time", data_source="pku_csmar",
        date_start=str(close.index[0])[:10], date_end=str(close.index[-1])[:10],
        data_hash=tm.batch_data_manifest_hash(),
    )
    assert_protocol_binding(_binding, stage="portfolio")

    legs = {"B0": pd.read_parquet(args.b0), "B1": pd.read_parquet(args.b1)}
    if args.dl:
        legs["DL"] = pd.read_parquet(args.dl)
    if args.distill:
        legs["DIST"] = pd.read_parquet(args.distill)

    # B2 = 截面 rank 等权融合 (ML + DL + 蒸馏, 存在的腿): 逐格除以有效腿数.
    # 修: 原实现 sum/总腿数 会让池外格被稀释 (B1/3) 而池内 (B1+DL)/3 —— 量纲不齐,
    # Top20 会被池内票系统性霸占; '存在的腿' 语义 = 分母逐格计数.
    # DL/DIST 腿按协议修正案 v1.1 前向填充 <=10 交易日 (锚点间隔上限).
    parts = [cs_rank(legs["B1"])]
    for k in ("DL", "DIST"):
        if k in legs:
            parts.append(cs_rank(legs[k].reindex(legs["B1"].index).ffill(limit=10)))
    tot = None
    cnt = None
    for p in parts:
        v, n = p.fillna(0.0), p.notna().astype(float)
        tot = v if tot is None else tot.add(v, fill_value=0.0)
        cnt = n if cnt is None else cnt.add(n, fill_value=0.0)
    legs["B2"] = tot / cnt.replace(0.0, np.nan)

    idx = close.index
    out_dir = RUNS / args.out
    (out_dir / "curves").mkdir(parents=True, exist_ok=True)
    summary, diag, cap_rows = [], [], []
    for leg in ("B0", "B1", "B2"):
        sc = legs[leg].reindex(index=idx, columns=close.columns)
        first = sc.first_valid_index()
        r0 = int(idx.get_loc(first)) if first is not None else 0
        rset = np.arange(r0 - (r0 % REBAL_N), len(idx), REBAL_N)
        for tag, mode in (("gross", "none"), ("net_fixed", "fixed"),
                          ("net_impact", "impact")):
            res = simulate(sc, close, op, amount, lim_up, lim_dn, rset, mode,
                           cap_policy=args.cap_policy,
                           signal_eligibility=signal_eligibility)
            m = metrics(res["equity"], f"{leg}_{tag}")
            m["turnover"] = res["turnover"]
            m["total_cost"] = res["cost"]
            m["cap_policy"] = res["cap_policy"]       # 报告/图表必须带口径 (裁定B)
            summary.append(m)
            diag.append({f"{leg}_{tag}": {k: res[k] for k in CAP_FIELD_KEYS}})
            for _cr in res["cap_records"]:
                cap_rows.append({"leg": leg, "tag": tag, **_cr})
            res["equity"].to_frame("equity").to_csv(out_dir / "curves" / f"{leg}_{tag}.csv")
            print(f"[port] {leg}_{tag} sharpe={m.get('sharpe', float('nan')):.3f} "
                  f"ann={m.get('ann_ret', float('nan')):.4f} "
                  f"to={res['turnover']:.3f} cost={res['cost']:.4f} "
                  f"cash={res['cash_weight']:.3f} bind={res['cap_binding_count']} "
                  f"cap={res['cap_policy']}", flush=True)

    pd.DataFrame(summary).to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(cap_rows).to_csv(out_dir / "cap_records.csv", index=False)
    (out_dir / "run.json").write_text(json.dumps(
        {"cost_model": COST_MODEL,
         "evaluation_protocol": _binding,
         "rules": {"rebal": REBAL_N, "topk": TOP_K,
                   "cap_policy": args.cap_policy,
                   "weight_cap": (W_CAP if args.cap_policy == CAP_POLICY_FORMAL
                                  else None),
                   "unconstrained_research_mode": bool(
                       args.cap_policy == CAP_POLICY_RESEARCH),
                   "commission_bp": COMMISSION_BP,
                   "commission_min_cny": COMMISSION_MIN_CNY,
                   "stamp_calendar": "卖出 10bp <=2023-08-27 / 5bp 之后 (v1.1 修订④)",
                   "transfer_bp": TRANSFER_BP, "slip_bp": SLIP_FIXED_BP,
                   "impact_formula": "min(cap, 0.5*sigma20*sqrt(order_cny/ADV20)*1e4)",
                   "impact_cap_bp": IMPACT_CAP_BP,
                   "aum_cny": INITIAL_AUM_CNY, "part_cap": PART_CAP,
                   "order_horizon_days": ORDER_HORIZON_DAYS,
                   "adv_sigma_asof": "shift(1) t 收盘可见"},
         "legs": {k: str(v) for k, v in vars(args).items()},
         "cap_diagnostics": diag,
         "ts": time.strftime("%F %T")},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[port] DONE {time.time() - t0:.0f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
