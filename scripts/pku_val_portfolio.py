# -*- coding: utf-8 -*-
"""pku_val_portfolio — §十 组合对照 + E(成本后) 裁决（协议 portfolio_experiment）。

臂 (协议 arms 原文):
  基线1 B0 公式因子 | 基线2 B1 冻结 catr_RA
  对照组 B1 + 策略A选出新因子腿 | 实验组 B1 + 策略D选出新因子腿
新腿 = 晋级因子逐日截面 pct-rank 等权 (direction 预乘, 各折只在本折 outer=VAL
窗口内评分, 跨折拼接 — 时间隔离, 不把 train 期表现混进组合)。
规则 = pku_portfolio.py 固定规则 (REBAL_N=5, Top20 等权, t+1 开盘, 三成本口径)。
比较 = 日度收益差 d_t block bootstrap (block=20, B=2000, seed=424242)。
zero_promotion_note: 任一策略晋级=0 → 该组腿空 → E=证据不足, 不放宽补腿。

输出: ROOT/portfolio_experiment.json + ROOT/portfolio_curves/*.csv
      并回填 validation_stats.json 的 sec10_portfolio 与 acceptance_A_G.E。
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import pku_factor_evaluate as FEv  # noqa: E402
import pku_portfolio as PP  # noqa: E402
from certalpha import pku_data as tm  # noqa: E402

PROTO_P = REPO / "profiles/pku_certalpha/factor_lab_validation_protocol_v1.json"
ROOT = REPO / "certalpha_runs/pku_factor_lab_validation_v1"
STATS_P = ROOT / "validation_stats.json"
SEED, B, BLOCK = 424242, 2000, 20
N_PER_ALL = 120


def sha16(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def block_boot(arr, block=BLOCK, nb=B, seed=SEED):
    a = np.asarray(arr, dtype=float)
    a = a[~np.isnan(a)]
    n = len(a)
    if n == 0:
        return {"mean": None, "ci_lo": None, "ci_hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    if n < 2 * block:
        means = a[rng.integers(0, n, size=(nb, n))].mean(axis=1)
    else:
        k = int(np.ceil(n / block))
        starts = rng.integers(0, n - block + 1, size=(nb, k))
        means = np.empty(nb)
        for b_ in range(nb):
            means[b_] = np.concatenate([a[s:s + block]
                                        for s in starts[b_]])[:n].mean()
    return {"mean": float(a.mean()), "ci_lo": float(np.percentile(means, 2.5)),
            "ci_hi": float(np.percentile(means, 97.5)), "n": int(n)}


def cs_rank(df):
    return df.rank(axis=1, pct=True)


def mean_valid(parts):
    """逐格计数等权 (镜像 pku_portfolio B2 口径: 分母=逐格有效腿数)。"""
    tot = cnt = None
    for p in parts:
        v, n = p.fillna(0.0), p.notna().astype(float)
        tot = v if tot is None else tot.add(v, fill_value=0.0)
        cnt = n if cnt is None else cnt.add(n, fill_value=0.0)
    return tot / cnt.replace(0.0, np.nan)


def build_leg(strategy: str, fc_by_k: dict, promoted: dict,
              cols: pd.Index) -> tuple:
    """新因子腿: 各折晋级因子在本折 VAL(outer) 窗口内 pct-rank 等权, 跨折拼接。
    返回 (leg_frame, coverage_info)。"""
    leg = pd.DataFrame(np.nan, index=fc_by_k[1].idx, columns=cols)
    n_fac, per_fold = 0, {}
    for fk, v in sorted(promoted.items()):
        prom = v.get("promoted", [])
        k = int(fk.replace("fold", ""))
        fc = fc_by_k[k]
        if not prom:
            per_fold[fk] = 0
            continue
        rows = []
        for p_ in prom:
            v_ = fc.values(p_["expression"]) * int(p_["direction"])
            rows.append(cs_rank(v_.loc[fc.o0:fc.o1]))
        fused = mean_valid(rows)
        fused = fused.reindex(columns=cols)
        leg.loc[fused.index, cols] = fused
        n_fac += len(prom)
        per_fold[fk] = {"n_promoted": len(prom),
                        "outer_window": f"{fc.o0.date()}..{fc.o1.date()}",
                        "leg_days": int(fused.notna().any(axis=1).sum())}
    return leg, {"n_factors": n_fac, "per_fold": per_fold}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b0", required=True)
    ap.add_argument("--b1", required=True)
    args = ap.parse_args()
    from pku_val_gate import require_campaign_pass
    require_campaign_pass(ROOT, script="pku_val_portfolio", protocol_path=PROTO_P)   # 审计 P0-2
    t0 = time.time()

    proto = json.loads(PROTO_P.read_text(encoding="utf-8"))
    acc = proto["acceptance_A_to_G"]
    out = {"protocol_sha16": sha16(PROTO_P),
           "arms_protocol": proto["portfolio_experiment"]["arms"],
           "cost_model": getattr(PP, "COST_MODEL", "v1"),
           "cost_params": {
               "aum_cny": getattr(PP, "INITIAL_AUM_CNY", None),
               "part_cap": getattr(PP, "PART_CAP", None),
               "impact_formula": "min(cap100bp, 0.5*sigma20*sqrt(order_cny/ADV20)*1e4)",
               "stamp_calendar": "sell 10bp <=2023-08-27 / 5bp after",
               "commission": "max(2.5bp, 5CNY min)",
               "slip_bp": getattr(PP, "SLIP_FIXED_BP", None),
               "order_horizon_days": getattr(PP, "ORDER_HORIZON_DAYS", None),
               "source": "execution-protocol v1.1 (docs/evidence/execution-synthetic-v1.1)"},
           "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    # ── 晋级腿输入 (zero_promotion_note: 腿空=E 证据不足) ──
    promoted_by = {}
    missing = []
    for s in ("A", "D"):
        p = ROOT / f"strategy_{s}" / "promoted.json"
        if not p.exists():
            missing.append(f"{s}:promoted.json 不存在 (select 未跑)")
            continue
        promoted_by[s] = json.loads(p.read_text(encoding="utf-8"))
        n = sum(len(v.get("promoted", [])) for v in promoted_by[s].values())
        if n == 0:
            missing.append(f"{s}:晋级数=0 (协议 zero_promotion_note)")
    if missing:
        out["status"] = "证据不足"
        out["zero_promotion"] = missing
        out["E_verdict"] = "证据不足"
        (ROOT / "portfolio_experiment.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        _backfill_stats(out)
        print("PORT_DONE status=证据不足 " + " | ".join(missing), flush=True)
        return

    # ── 模拟基底 (镜像 pku_portfolio.main) ──
    tm.require_unlagged_market_prices()
    close = PP.load_panel("close")
    op = PP.load_panel("open")
    amount = PP.load_panel("amount")
    lim_up = PP.load_panel("flag_limit_up")
    lim_dn = PP.load_panel("flag_limit_down")
    universe = PP.load_panel("universe_member")
    source_tradable = PP.load_panel("is_tradable")
    dev_end = close.index[close.index < tm.FINAL_VAL_START][-1]
    close = close.loc[:dev_end]
    op, amount = op.loc[:dev_end], amount.loc[:dev_end]
    lim_up, lim_dn = lim_up.loc[:dev_end], lim_dn.loc[:dev_end]
    signal_eligibility = (universe.loc[:dev_end].fillna(False).astype(bool)
                          & source_tradable.loc[:dev_end].fillna(False).astype(bool)
                          & np.isfinite(close) & (close > 0))
    cols = close.columns

    close_f, lim_f, y5, valid, tradable, panel, vol_ter = FEv.build_global()
    fc_by_k = {k: FEv.FoldContext(k, close_f, lim_f, y5, valid, tradable,
                                  panel, vol_ter, FEv.RUNS / "pku_oof_v1")
               for k in (1, 2, 3, 4)}

    legs = {"B0": pd.read_parquet(args.b0), "B1": pd.read_parquet(args.b1)}
    for s in ("A", "D"):
        leg, cov = build_leg(s, fc_by_k, promoted_by[s], cols)
        legs[f"LEG_{s}"] = leg
        out[f"leg_{s}"] = cov
        # 独立性前置: 新腿与 B1 相关性 (日度截面 Spearman, 覆盖日)
        both = leg.notna() & legs["B1"].notna()
        if both.any(axis=1).any():
            lr = cs_rank(leg).where(both)
            br = cs_rank(legs["B1"]).where(both)
            cors = []
            for t in lr.index[both.any(axis=1)]:
                m = lr.loc[t].notna() & br.loc[t].notna()
                if m.sum() >= 100:
                    a_, b_ = lr.loc[t][m].to_numpy(), br.loc[t][m].to_numpy()
                    if a_.std() > 0 and b_.std() > 0:
                        cors.append(float(np.corrcoef(a_, b_)[0, 1]))
            out[f"leg_{s}_vs_B1_corr"] = (round(float(np.median(cors)), 4)
                                          if cors else None)

    # 组合臂: B1 + 新腿 (rank 等权, 计数分母)
    legs["C_A"] = mean_valid([cs_rank(legs["B1"]), cs_rank(legs["LEG_A"])])
    legs["C_D"] = mean_valid([cs_rank(legs["B1"]), cs_rank(legs["LEG_D"])])

    # ── 四臂 × 三成本口径 ──
    out_dir = ROOT / "portfolio_curves"
    out_dir.mkdir(exist_ok=True)
    summary = {}
    for arm in ("B0", "B1", "C_A", "C_D"):
        sc = legs[arm].reindex(index=close.index, columns=cols)
        first = sc.first_valid_index()
        r0 = int(close.index.get_loc(first)) if first is not None else 0
        rset = np.arange(r0 - (r0 % PP.REBAL_N), len(close.index), PP.REBAL_N)
        for tag, mode in (("gross", "none"), ("net_fixed", "fixed"),
                          ("net_impact", "impact")):
            res = PP.simulate(sc, close, op, amount, lim_up, lim_dn,
                              rset, mode, signal_eligibility=signal_eligibility)
            m = PP.metrics(res["equity"], f"{arm}_{tag}")
            m["turnover"] = res["turnover"]
            m["total_cost"] = res["cost"]
            summary[f"{arm}_{tag}"] = m
            res["equity"].to_frame("equity").to_csv(
                out_dir / f"{arm}_{tag}.csv")
            print(f"[port] {arm}_{tag} sharpe={m.get('sharpe', float('nan')):.3f} "
                  f"ann={m.get('ann_ret', float('nan')):.4f} "
                  f"dd={m.get('maxdd', float('nan')):.4f} "
                  f"to={res['turnover']:.3f}", flush=True)
    out["summary"] = summary

    # ── 对照比较: C_D vs C_A (两口径, 日度差 block bootstrap) ──
    comp, wins_pos, e_parts = {}, {}, {}
    for mode in ("net_fixed", "net_impact"):
        eqD = pd.read_csv(out_dir / f"C_D_{mode}.csv",
                          parse_dates=["date"]).set_index("date")["equity"]
        eqA = pd.read_csv(out_dir / f"C_A_{mode}.csv",
                          parse_dates=["date"]).set_index("date")["equity"]
        cm = eqD.index.intersection(eqA.index)
        rD, rA = eqD.loc[cm].pct_change(), eqA.loc[cm].pct_change()
        d = (rD - rA).dropna()
        boot = block_boot(d.to_numpy())
        ann_diff = boot["mean"] * 252 if boot["mean"] is not None else None
        ann_ci = ([boot["ci_lo"] * 252, boot["ci_hi"] * 252]
                  if boot["ci_lo"] is not None else [None, None])
        mD, mA = summary[f"C_D_{mode}"], summary[f"C_A_{mode}"]
        # 增益不只来自单一外折: 按 fold VAL 窗口分解 (窗口=各折 outer)
        per_win = {}
        for fk in ("fold1", "fold2", "fold3", "fold4"):
            k = int(fk.replace("fold", ""))
            fc = fc_by_k[k]
            w = d.index[(d.index >= fc.o0) & (d.index <= fc.o1)]
            per_win[fk] = round(float(d.loc[w].sum()), 8) if len(w) else None
        n_win_pos = sum(1 for v in per_win.values()
                        if v is not None and v > 0)
        wins_pos[mode] = {"per_fold_contrib": per_win,
                          "n_positive": n_win_pos}
        comp[mode] = {
            "common_days": int(len(cm)),
            "ann_ret_diff": (round(ann_diff, 6) if ann_diff else None),
            "ann_ret_diff_ci95": [round(x, 6) if x is not None else None
                                  for x in ann_ci],
            "boot_on": "日度收益差 block20 B=2000 seed=424242",
            "sharpe_diff": round(mD["sharpe"] - mA["sharpe"], 4),
            "ann_vol_diff": round(mD["ann_vol"] - mA["ann_vol"], 6),
            "maxdd_diff": round(mD["maxdd"] - mA["maxdd"], 6),
            "turnover_diff": round(mD["turnover"] - mA["turnover"], 4),
            "total_cost_diff": round(mD["total_cost"] - mA["total_cost"], 6),
            "nav_diff": round(float(eqD.loc[cm].iloc[-1]
                                    - eqA.loc[cm].iloc[-1]), 6),
        }
        # E 分口径子判定 (定性协议词的显式操作化, 如实记录)
        sig_ann = (ann_ci[0] is not None and ann_ci[0] > 0)
        e_parts[mode] = {
            "ann_or_sharpe_significantly_better": bool(
                sig_ann or comp[mode]["sharpe_diff"] > 0 and sig_ann),
            "turnover_not_higher": bool(comp[mode]["turnover_diff"] <= 0.05),
            "maxdd_not_worse": bool(comp[mode]["maxdd_diff"] >= -0.005),
            "gain_not_single_fold": bool(n_win_pos >= 2),
        }
        e_parts[mode]["pass"] = all(e_parts[mode][k2]
                                    for k2 in ("ann_or_sharpe_significantly_better",
                                               "turnover_not_higher",
                                               "maxdd_not_worse",
                                               "gain_not_single_fold"))
    out["comparison_C_D_vs_C_A"] = comp
    out["gain_per_fold"] = wins_pos
    out["e_parts_operationalized"] = e_parts
    out["operationalization_notes"] = [
        "ann_or_sharpe_significantly_better = 日度差 block-bootstrap 95%CI 下界>0 (年化口径)",
        "turnover_not_higher = turnover_diff <= +0.05 (协议定性词的显式阈值)",
        "maxdd_not_worse = maxdd_diff >= -0.005 (50bp 容差)",
        "gain_not_single_fold = >=2 个 outer 窗口贡献为正",
        "E 满足 = 两口径(net_fixed/net_impact)子判定全过",
    ]
    e_pass = all(e_parts[m2]["pass"] for m2 in e_parts)
    out["E_verdict"] = "满足" if e_pass else "不满足"
    out["independence_precondition"] = {
        "note": "新腿与 B1 相关性已报 (leg_X_vs_B1_corr); 宣传独立前须过 independence_tests",
        "legA_vs_B1": out.get("leg_A_vs_B1_corr"),
        "legD_vs_B1": out.get("leg_D_vs_B1_corr")}

    out["wall_s"] = round(time.time() - t0)
    (ROOT / "portfolio_experiment.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=str),
        encoding="utf-8")
    _backfill_stats(out)
    print(f"PORT_DONE E={out['E_verdict']} wall={out['wall_s']}s", flush=True)


def _backfill_stats(port: dict) -> None:
    if not STATS_P.exists():
        return
    st = json.loads(STATS_P.read_text(encoding="utf-8"))
    st["sec10_portfolio"] = {
        "E_verdict": port.get("E_verdict"),
        "comparison": port.get("comparison_C_D_vs_C_A"),
        "zero_promotion": port.get("zero_promotion"),
        "legs": {k: v for k, v in port.items()
                 if k.startswith("leg_")}}
    ag = st.setdefault("acceptance_A_G", {})
    ag["E"] = {"verdict": port.get("E_verdict", "证据不足"),
               "protocol": st.get("acceptance_A_G", {}).get(
                   "E", {}).get("protocol"),
               "basis": "pku_val_portfolio 双口径子判定"}
    STATS_P.write_text(json.dumps(st, ensure_ascii=False, indent=1,
                                  default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
