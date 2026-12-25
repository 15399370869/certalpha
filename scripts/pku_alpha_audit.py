# -*- coding: utf-8 -*-
"""pku_alpha_audit — 四项选择偏差修复的独立审计层 (2026-10-09 用户裁定)。

用户裁定四项 (原文要点, 2026-10-09):
  1. 候选总账本: 每候选记录表达式/父因子/生成方式/折号/数据边界/门槛/淘汰原因/哈希/时间戳,
     不只记入选 top-20, 也记"为什么其他候选被拒绝"。
  2. 多重检验控制: FDR/q-value + block bootstrap (DSR/PBO/CPCV 本轮不做, 显式声明范围)。
  3. 跨族冗余控制: 跨族相关性 + Top-K 持仓重叠(Jaccard) + 条件 IC 增益 (部分秩相关)。
  4. 稳定性而非单点最佳: 分年份/波动状态/大小(成交额代理)分组 IC 方向稳定,
     最差子样本不明显反号 (阈值同主门槛量级)。

约束: 不修改任何既有交付件 (pku_alpha_select.py 哈希在 feature/model_manifest 封存;
fold{k}_selected.json 为冻结输入)。本脚本只写 certalpha_runs/pku_ml/<exp>/alpha_audit/。

自校验 (fail-closed): 审计重算的 门槛通过数/剪枝后数/top20 表达式集 必须与
fold{k}_selected.json 逐折一致, 否则 abort —— 审计先证明自己复刻了原选择, 才有资格评判它。

阈值 (代码常量, 先于结果固定):
  FDR_Q = 0.10 (BH), FWER_ALPHA = 0.05 (Bonferroni/120),
  BOOT_N = 1000, BOOT_BLOCK = 20天, BOOT_CI = 0.95 (要求 ci_lo > 0),
  CROSS_FAM_CORR = 0.90, JACCARD_FLAG = 0.70, COND_GAIN_RATIO = 0.50,
  WORST_SUBSAMPLE = -0.01 (最差子样本明显反号线, 同主门槛 |ic|>=0.01 量级)。
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from certalpha import pku_factor_runtime as tf  # noqa: E402
from certalpha.pku_selection import daily_top_sets  # noqa: E402
from pku_alpha_select import build_y5  # noqa: E402  (复用同一切分, 不执行 main)
from certalpha import pku_data as tm  # noqa: E402
from certalpha.orchestrator import compile_expression  # noqa: E402
from certalpha.prescreen import daily_rank_ic  # noqa: E402

DATA = tm.DATA
RUNS = REPO / "certalpha_runs" / "pku_ml"
EMB = 5
N_TOP = 20
POOL = {1: DATA / "nested/fold1/factory/candidates.parquet",
        2: DATA / "nested/fold2/factory/candidates.parquet",
        3: DATA / "nested/fold3/factory/candidates.parquet",
        4: DATA / "factory/candidates.parquet"}
TRAIN_END = {1: "2019-12-31", 2: "2020-12-31", 3: "2021-12-31", 4: "2022-12-31"}
MINING_BOUND = {1: "<=2019-10", 2: "<=2020-05", 3: "<=2020-12", 4: "<=2022-03"}

# ---- 预注册阈值 (先于结果固定) ----
GATE_IC, GATE_NDAYS, GATE_COV = 0.01, 200, 0.5
FDR_Q, FWER_ALPHA = 0.10, 0.05
BOOT_N, BOOT_BLOCK, BOOT_LO, BOOT_HI = 1000, 20, 0.025, 0.975
CROSS_FAM_CORR, JACCARD_FLAG, COND_GAIN_RATIO = 0.90, 0.70, 0.50
WORST_SUBSAMPLE = -0.01
SEED = 42
THRESHOLDS = {
    "gates": f"|ic_mine|>={GATE_IC} ∧ n_days>={GATE_NDAYS} ∧ coverage>={GATE_COV}",
    "fdr": f"BH q<={FDR_Q}", "fwer": f"Bonferroni p<={FWER_ALPHA}/N",
    "bootstrap": f"block{BOOT_BLOCK}d × {BOOT_N} CI{BOOT_LO}-{BOOT_HI} 要求 ci_lo>0",
    "cross_family_corr": CROSS_FAM_CORR, "jaccard_flag": JACCARD_FLAG,
    "cond_gain_ratio": COND_GAIN_RATIO, "worst_subsample_sign": WORST_SUBSAMPLE,
    "seed": SEED,
}


def sha16(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def block_bootstrap_ci(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """块自助均值 CI (非重叠块, 尾块丢弃)。"""
    x = x[np.isfinite(x)]
    n = len(x)
    if n < BOOT_BLOCK * 3:
        return np.nan, np.nan
    nblk = n // BOOT_BLOCK
    trimmed = x[: nblk * BOOT_BLOCK].reshape(nblk, BOOT_BLOCK)
    means = np.empty(BOOT_N)
    for b in range(BOOT_N):
        idx = rng.integers(0, nblk, size=nblk)
        means[b] = trimmed[idx].mean()
    return (float(np.quantile(means, BOOT_LO)),
            float(np.quantile(means, BOOT_HI)))


def bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values (保序, 与 p 同长)。"""
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.minimum(ranked, 1.0)
    return q


def partial_daily_ic(f: pd.DataFrame, e: pd.DataFrame, y: pd.DataFrame,
                     min_stocks: int = 30) -> pd.Series:
    """逐日条件秩 IC: 控制基准 e 后 f 与 y 的部分秩相关。"""
    out = {}
    for d in f.index:
        ff, ee, yy = f.loc[d], e.loc[d], y.loc[d]
        m = ff.notna() & ee.notna() & yy.notna()
        if int(m.sum()) < min_stocks:
            continue
        rf, re, ry = ff[m].rank(), ee[m].rank(), yy[m].rank()
        if rf.std() == 0 or ry.std() == 0 or re.std() == 0:
            continue
        cfy = float(np.corrcoef(rf.to_numpy(), ry.to_numpy())[0, 1])
        cfe = float(np.corrcoef(rf.to_numpy(), re.to_numpy())[0, 1])
        cey = float(np.corrcoef(re.to_numpy(), ry.to_numpy())[0, 1])
        den = np.sqrt(max((1 - cfe ** 2) * (1 - cey ** 2), 1e-12))
        out[d] = (cfy - cfe * cey) / den
    return pd.Series(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="pku_oof_v1")
    ap.add_argument("--folds", default="1,2,3,4")
    args = ap.parse_args()
    folds = [int(x) for x in args.folds.split(",")]
    EXP = RUNS / args.exp
    OUT = EXP / "alpha_audit"
    OUT.mkdir(parents=True, exist_ok=True)
    log = (OUT / "audit.log").open("a", encoding="utf-8")

    def p(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    t0 = time.time()
    close, lim, y5 = build_y5()
    masks = tm.build_training_mask(close, y5, flag_limit_up=lim,
                                   universe_member=tm.load_panel("train", "universe_member").reindex_like(close),
                                   is_tradable=tm.load_panel("train", "is_tradable").reindex_like(close))
    valid = masks["eval_valid"]
    tradable = masks["tradable"]
    idx = y5.index
    amount = tm.load_panel("train", "amount").loc[: idx[-1]]
    panel = tf.build_multifield_panel("train", end=close.index[-1])
    p(f"[audit] panel built ({time.time() - t0:.0f}s) T={len(idx)}")

    report = {"thresholds": THRESHOLDS, "folds": {},
              "scope_note": "本审计为选择偏差修复层: FDR+block bootstrap+跨族冗余+稳定性。"
                            "DSR/PBO/CPCV 未做 (显式范围声明)。不修改任何既有交付件。",
              "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
              "inputs": {}}
    for k in folds:
        report["inputs"][f"fold{k}_selected"] = sha16(
            EXP / "alpha" / f"fold{k}_selected.json")
    script_self = Path(__file__)
    report["inputs"]["audit_script_sha16"] = sha16(script_self)

    for k in folds:
        tk = time.time()
        pool_p = POOL[k]
        selj = json.load(open(EXP / "alpha" / f"fold{k}_selected.json",
                              encoding="utf-8"))
        cand = tm.load_registered_parquet(pool_p)
        cand = cand[cand["expression"].notna()].reset_index(drop=True)
        train_end = pd.Timestamp(TRAIN_END[k])
        tr_pos = np.flatnonzero(idx <= train_end)
        v0 = int(tr_pos[-1]) + 1
        n_tr = len(tr_pos)
        mine_end_i = int(0.6 * n_tr) - 1
        sel_start_i = mine_end_i + 1
        mine_eval_end = sel_start_i - EMB - 1
        mine_eval = tr_pos[: mine_eval_end + 1]
        sel_eval_end = tr_pos[-1] - EMB
        sel_eval = tr_pos[sel_start_i: sel_eval_end + 1]
        s0, s1 = idx[mine_eval[0]], idx[mine_eval[-1]]
        q0, q1 = idx[sel_eval[0]], idx[sel_eval[-1]]
        in_mine = np.zeros(len(idx), dtype=bool); in_mine[mine_eval] = True
        in_sel = np.zeros(len(idx), dtype=bool); in_sel[sel_eval] = True
        mine_mask2d = valid.to_numpy() & in_mine[:, None]
        sel_mask2d = valid.to_numpy() & in_sel[:, None]
        y_mine = y5.where(mine_mask2d)
        y_sel = y5.where(sel_mask2d)
        p(f"[fold{k}] pool={len(cand)} mine=[{s0.date()}..{s1.date()}] "
          f"sel=[{q0.date()}..{q1.date()}]")

        expr_cache: dict[str, pd.DataFrame] = {}

        def vals(expr: str) -> pd.DataFrame:
            if expr not in expr_cache:
                f = compile_expression(tf._Spec(expr), panel)(panel)
                if isinstance(f, pd.Series):
                    f = f.to_frame()
                f = f.reindex(index=idx, columns=close.columns)
                expr_cache[expr] = f.where(
                    np.isfinite(f.to_numpy(copy=False))).astype(np.float32)
            return expr_cache[expr]

        # ---- 阶段1: 逐候选重算 (门槛 + p值 + bootstrap) ----
        recs = []
        for r in cand.itertuples():
            base = {"fold": k,
                    "factor_id": r.factor_id, "family": r.family,
                    "expression": r.expression,
                    "expression_hash": r.expression_hash,
                    "code_hash": r.code_hash, "data_hash": r.data_hash,
                    "lookahead_verdict": r.lookahead_verdict,
                    "pool_ic_mean": r.ic_mean, "pool_icir": r.icir,
                    "pool_n_days": r.n_days,
                    "pool_coverage": r.coverage_valid,
                    "pool": str(pool_p.relative_to(DATA)).replace("\\", "/"),
                    "mining_bound": MINING_BOUND[k],
                    "train_end": TRAIN_END[k],
                    "mine_window": f"{s0.date()}..{s1.date()}",
                    "select_window": f"{q0.date()}..{q1.date()}",
                    "gates": THRESHOLDS["gates"]}
            try:
                v = vals(r.expression)
                ic = daily_rank_ic(v.where(mine_mask2d), y_mine, min_stocks=30)
                ic = ic.dropna()
                if len(ic) == 0:
                    base.update(stage="error", reject_reason="mine段IC为空")
                    recs.append(base); continue
                icm = float(ic.mean())
                n_days = int(len(ic))
                vm = v.to_numpy()[mine_mask2d]
                cov = float(np.isfinite(vm).mean()) if vm.size else 0.0
                ic_std = float(ic.std(ddof=1)) if len(ic) > 1 else np.nan
                tstat = icm / max(ic_std, 1e-12) * np.sqrt(max(len(ic) - 1, 1))
                pval = float(2 * stats.t.sf(abs(tstat), df=max(len(ic) - 1, 1)))
                rng = np.random.default_rng(SEED * 1000 + k)
                ci_lo, ci_hi = block_bootstrap_ci(ic.to_numpy(), rng)
                fails = []
                if abs(icm) < GATE_IC: fails.append(f"|ic|<{GATE_IC}")
                if n_days < GATE_NDAYS: fails.append(f"n_days<{GATE_NDAYS}")
                if cov < GATE_COV: fails.append(f"coverage<{GATE_COV}")
                base.update(stage=("gate_pass" if not fails else "gate_fail"),
                            reject_reason=";".join(fails) or None,
                            ic_mine=round(icm, 4), n_days_mine=n_days,
                            coverage_mine=round(cov, 3),
                            direction=int(np.sign(icm)),
                            t_stat=round(float(tstat), 4), p_value=pval,
                            ci_lo=round(ci_lo, 5) if ci_lo == ci_lo else None,
                            ci_hi=round(ci_hi, 5) if ci_hi == ci_hi else None,
                            ic_series_hash=hashlib.sha256(
                                ic.to_numpy().tobytes()).hexdigest()[:16])
                recs.append(base)
            except Exception as e:  # noqa: BLE001
                base.update(stage="error", reject_reason=f"{type(e).__name__}: {e}"[:200])
                recs.append(base)
        led = pd.DataFrame(recs)
        assert not (led["stage"] == "error").any(), \
            f"fold{k} 存在重算错误:\n{led[led.stage == 'error'][['expression','reject_reason']]}"

        # ---- 阶段2: FDR / FWER (全池 120 候选族内校正) ----
        pv = led["p_value"].to_numpy(dtype=float)
        led["q_value"] = bh_qvalues(pv)
        led["fdr_pass"] = led["q_value"] <= FDR_Q
        n_pool = len(led)
        led["fwer_pass"] = pv <= (FWER_ALPHA / n_pool)
        led["boot_ci_pass"] = np.where(
            led["ci_lo"].notna(), led["ci_lo"] > 0, False)
        gp = led[led["stage"] == "gate_pass"].copy()
        assert len(gp) == selj["n_gates_pass"], \
            f"fold{k} 门槛复刻不符: audit={len(gp)} vs frozen={selj['n_gates_pass']}"

        # ---- 阶段3: 族内剪枝复刻 (保序一致) ----
        gp = gp.sort_values("ic_mine", key=lambda s: s.abs(), ascending=False)
        kept, pruned_meta, fam_vals = [], {}, {}
        for r in gp.itertuples():
            v = vals(r.expression)
            vn = v.to_numpy(copy=False)
            clash = None
            for kv in fam_vals.setdefault(r.family, []):
                a = kv[2]
                m = mine_mask2d & ~np.isnan(vn) & ~np.isnan(a)
                c = float(np.corrcoef(vn[m], a[m])[0, 1]) if int(m.sum()) > 1000 else 1.0
                if abs(c) > CROSS_FAM_CORR:
                    clash = (kv[1], round(abs(c), 3)); break
            if clash:
                pruned_meta[r.expression] = {"vs": clash[0], "corr": clash[1]}
                led.loc[led["expression"] == r.expression, "stage"] = "pruned"
                led.loc[led["expression"] == r.expression, "reject_reason"] = \
                    f"族内corr>{CROSS_FAM_CORR} vs {clash[0]} (r={clash[1]})"
            else:
                kept.append(r.expression)
                fam_vals[r.family].append((None, r.expression, vn.astype(np.float32)))
        assert len(kept) == selj["n_after_prune"], \
            f"fold{k} 剪枝复刻不符: {len(kept)} vs {selj['n_after_prune']}"
        p(f"[fold{k}] gates {len(gp)}/{n_pool}, kept {len(kept)}")

        # ---- 阶段4: select 段评分复刻 (与 pku_alpha_select 完全同式) ----
        scored = []
        keepr = gp[gp["expression"].isin(kept)]
        trad_sel = tradable.loc[q0:q1]
        y_sel_slice = y5.loc[q0:q1]
        for r in keepr.itertuples():
            d = r.direction
            v = vals(r.expression) * d
            ic = daily_rank_ic(v.where(sel_mask2d), y_sel, min_stocks=30)
            icm = float(ic.mean())
            icir = icm / max(float(ic.std()), 1e-9)
            seg = v.loc[q0:q1].where(trad_sel.to_numpy() & y_sel_slice.notna().to_numpy())
            seg = pd.DataFrame(seg, index=y_sel_slice.index, columns=y_sel_slice.columns)
            n_ok = seg.notna().sum(axis=1)
            rk = seg.rank(axis=1, ascending=False)
            top = rk.le((n_ok // 10).clip(lower=1), axis=0) & seg.notna()
            yy = y_sel_slice.where(seg.notna())
            day_ex = (yy.where(top).mean(axis=1) - yy.mean(axis=1))[n_ok >= 100]
            ex = float(day_ex.mean() * 252 / 5) if len(day_ex) else np.nan
            sets, _ = daily_top_sets(v.loc[q0:q1], trad_sel)
            to = [1 - len(a & b) / len(a | b) for a, b in zip(sets, sets[1:]) if a and b]
            toc = float(np.mean(to)) if to else np.nan
            scored.append({"expression": r.expression,
                           "family": r.family,   # 阶段6 r.family 需要 (10-09 修)
                           "ic_mine": r.ic_mine, "ic_select": round(icm, 4),
                           "icir_select": round(icir, 2),
                           "excess_ann": round(ex, 4) if ex == ex else None,
                           "turnover": round(toc, 4) if toc == toc else None,
                           "_sets": sets})
        sel = pd.DataFrame(scored)
        sel["sign_flip"] = np.sign(sel["ic_select"]) != np.sign(sel["ic_mine"])
        ic_signed = sel["ic_select"].where(~sel["sign_flip"], 0.0)
        sel["alpha_score"] = (0.4 * ic_signed
                              + 0.3 * sel["excess_ann"].astype(float)
                              + 0.3 * (1 - sel["turnover"].astype(float).fillna(0.5))
                              + 0.2 * (sel["icir_select"].clip(-3, 3) / 3))
        sel = sel.sort_values("alpha_score", ascending=False).reset_index(drop=True)
        top20 = sel.head(N_TOP)
        frozen_top = {t["expression"] for t in selj["top"]}
        assert set(top20["expression"]) == frozen_top, \
            f"fold{k} top20 复刻不符 (选择审计失去基准)"
        led["scored"] = led["expression"].isin(sel["expression"])
        led["rank_in_survivors"] = led["expression"].map(
            pd.Series(np.arange(1, len(sel) + 1), index=sel["expression"]))
        led["alpha_score"] = led["expression"].map(
            sel.set_index("expression")["alpha_score"])
        led["selected"] = led["expression"].isin(frozen_top)
        led["fdr_flag_selected"] = led["selected"] & ~led["fdr_pass"]
        led["boot_flag_selected"] = led["selected"] & ~led["boot_ci_pass"]
        led = led.where(pd.notna(led), None)
        led.to_parquet(OUT / f"fold{k}_ledger.parquet")

        # ---- 阶段5: 跨族冗余 (修正3) ----
        surv_expr = [kv[1] for lst in fam_vals.values() for kv in lst]
        fams = gp.set_index("expression")["family"].to_dict()
        vals_m = {e: vals(e).to_numpy(copy=False) for e in surv_expr}
        xcorr = []
        for i in range(len(surv_expr)):
            for j in range(i + 1, len(surv_expr)):
                a, b = surv_expr[i], surv_expr[j]
                if fams[a] == fams[b]:
                    continue  # 族内已按同阈值剪枝
                va, vb = vals_m[a], vals_m[b]
                m = mine_mask2d & ~np.isnan(va) & ~np.isnan(vb)
                if int(m.sum()) <= 1000:
                    continue
                c = float(np.corrcoef(va[m], vb[m])[0, 1])
                if abs(c) > CROSS_FAM_CORR:
                    xcorr.append({"a": a, "fa": fams[a], "b": b, "fb": fams[b],
                                  "corr": round(c, 4)})
        # Top20 持仓重叠 (sel 段, 逐日 Jaccard 均值)
        jac = []
        for i in range(len(top20)):
            for j in range(i + 1, len(top20)):
                sa = top20.iloc[i]["_sets"]; sb = top20.iloc[j]["_sets"]
                u = [len(x | y) for x, y in zip(sa, sb) if x or y]
                it = [len(x & y) for x, y in zip(sa, sb) if x or y]
                m_j = float(np.mean([a / b for a, b in zip(it, u) if b])) if u else np.nan
                jac.append({"a": top20.iloc[i]["expression"],
                            "b": top20.iloc[j]["expression"],
                            "jaccard": round(m_j, 4)})
        jac_flag = [x for x in jac if x["jaccard"] > JACCARD_FLAG]
        # 条件 IC 增益 (top20 内, 控制其余19腿等权秩)
        dv = gp.set_index("expression")["direction"].to_dict()
        cond = []
        for r in top20.itertuples():
            d = int(np.sign(r.ic_mine))
            v = (vals(r.expression) * d).loc[q0:q1]
            others = [(vals(e) * int(dv.get(e, 1))).loc[q0:q1]
                      for e in top20["expression"] if e != r.expression]
            ens = sum(o.rank(axis=1, pct=True).fillna(0.0) for o in others) / max(len(others), 1)
            ens = ens.where(pd.concat([o.notna() for o in others], axis=1).any(axis=1))
            # 修复(10-09): v 已切窗, 掩码/y 必须同窗 —— 改用全长帧复算 (与 303 行同式)
            raw_ic = daily_rank_ic((vals(r.expression) * d).where(sel_mask2d),
                                   y_sel, min_stocks=30).mean()
            cond_ic = partial_daily_ic(v, ens, y_sel.loc[q0:q1]).mean()
            cond.append({"expression": r.expression,
                         "ic_select_signed": round(float(raw_ic), 4),
                         "cond_ic": round(float(cond_ic), 4),
                         "gain_ratio": (round(float(cond_ic) / float(raw_ic), 3)
                                        if abs(raw_ic) > 1e-9 else None),
                         "cond_redundant_flag": bool(
                             abs(cond_ic) < COND_GAIN_RATIO * abs(raw_ic))})
        pd.DataFrame(xcorr).to_csv(OUT / f"fold{k}_cross_family_corr.csv", index=False)
        pd.DataFrame(jac).to_csv(OUT / f"fold{k}_top20_jaccard.csv", index=False)
        pd.DataFrame(cond).to_csv(OUT / f"fold{k}_conditional_ic.csv", index=False)

        # ---- 阶段6: 稳定性 (修正4, 仅 selected) ----
        # IC 序列 = mine+sel 拼接 (均在 train 内, purge 缺口天然不含)
        stable = []
        cs_mean_ret = close.pct_change(fill_method=None).mean(axis=1)
        mkt_vol = cs_mean_ret.rolling(20).std()
        # 审计P0-4 (2026-10-10): 波动状态 expanding 分位 (阈值只由 <=t 数据决定);
        # 规模状态按日 PIT — 每日用 <=t 的 trailing 60 日均额做当日截面三分,
        # 替代"全期均额后 qcut"(个股分组含该股未来成交信息)。前 250 有效日标签 NaN。
        _mv_q = mkt_vol.expanding(250).quantile(1.0 / 3.0)
        _mh_q = mkt_vol.expanding(250).quantile(2.0 / 3.0)
        _a, _b = mkt_vol.to_numpy(float), (_mv_q.to_numpy(float), _mh_q.to_numpy(float))
        _vlab = np.full(len(_a), np.nan, dtype=object)
        _nv = mkt_vol.notna().cumsum().to_numpy()
        _ok = (np.isfinite(_a) & np.isfinite(_b[0]) & np.isfinite(_b[1])
               & (_nv >= 250))
        _vlab[_ok & (_a <= _b[0])] = "low"
        _vlab[_ok & (_a > _b[0]) & (_a <= _b[1])] = "mid"
        _vlab[_ok & (_a > _b[1])] = "high"
        vol_ter = pd.Series(_vlab, index=mkt_vol.index)
        amt_trail = amount.rolling(60, min_periods=20).mean()
        _sr = amt_trail.rank(axis=1, pct=True)
        size_lab = _sr.astype(object)
        size_lab[_sr <= 1.0 / 3.0] = "small"
        size_lab[(_sr > 1.0 / 3.0) & (_sr <= 2.0 / 3.0)] = "mid"
        size_lab[_sr > 2.0 / 3.0] = "big"
        size_lab[_sr.isna()] = np.nan
        for r in top20.itertuples():
            d = int(np.sign(r.ic_mine))
            v = vals(r.expression) * d
            ic1 = daily_rank_ic(v.where(mine_mask2d), y_mine, min_stocks=30)
            ic2 = daily_rank_ic(v.where(sel_mask2d), y_sel, min_stocks=30)
            ics = pd.concat([ic1, ic2]).dropna().sort_index()
            yearly = ics.groupby(ics.index.year).mean()
            signs = np.sign(yearly.values)
            overall_sign = np.sign(ics.mean())
            same_share = float((signs == overall_sign).mean())
            # 波动状态 (按日市场波动三分)
            vol_groups = {}
            for lab in ("low", "mid", "high"):
                days = ics.index[vol_ter.reindex(ics.index) == lab]
                vol_groups[lab] = float(ics.reindex(days).mean()) if len(days) else np.nan
            # 大小 (成交额代理: 全期均额三分, 日内分组重算 IC)
            size_groups = {}
            for lab in ("small", "mid", "big"):
                # 审计P0-4: 按日 PIT 规模掩码 (date×stock), 每日只用 <=t 分组
                size_m = (size_lab.reindex(index=v.index, columns=v.columns) == lab).to_numpy()
                m_sub = (mine_mask2d | sel_mask2d) & size_m
                ics_sub = daily_rank_ic(v.where(m_sub), y5.where(m_sub),
                                        min_stocks=30).dropna()
                size_groups[lab] = float(ics_sub.mean()) if len(ics_sub) else np.nan
            all_sub = list(yearly.values) + list(vol_groups.values()) + \
                [x for x in size_groups.values() if x == x]
            worst = float(np.nanmin(all_sub))
            stable.append({
                "expression": r.expression, "family": r.family,
                "ic_overall": round(float(ics.mean()), 4),
                "yearly_ic": {int(y): round(float(x), 4) for y, x in yearly.items()},
                "year_sign_same_share": same_share,
                "vol_regime_ic": {a: round(b, 4) if b == b else None
                                  for a, b in vol_groups.items()},
                "size_regime_ic": {a: round(b, 4) if b == b else None
                                   for a, b in size_groups.items()},
                "worst_subsample_ic": round(worst, 4),
                "worst_sign_flip_flag": bool(worst < WORST_SUBSAMPLE),
            })
        pd.DataFrame(stable).to_csv(OUT / f"fold{k}_stability.csv", index=False)

        report["folds"][f"fold{k}"] = {
            "n_pool": int(n_pool),
            "n_gate_pass": int(len(gp)), "n_after_prune": int(len(kept)),
            "replication": {"gates": True, "prune": True, "top20": True},
            "fdr_pass_all_pool": int(led["fdr_pass"].sum()),
            "fwer_pass_all_pool": int(led["fwer_pass"].sum()),
            "boot_pass_all_pool": int(led["boot_ci_pass"].sum()),
            "gate_pass_but_fdr_fail": int((~gp["fdr_pass"]).sum()),
            "selected_fdr_flags": int(led["fdr_flag_selected"].sum()),
            "selected_boot_flags": int(led["boot_flag_selected"].sum()),
            "cross_family_corr_pairs": len(xcorr),
            "top20_jaccard_flags": len(jac_flag),
            "cond_ic_redundant_flags": sum(x["cond_redundant_flag"] for x in cond),
            "stability_worst_sign_flip_flags": sum(x["worst_sign_flip_flag"]
                                                   for x in stable),
            "elapsed_s": round(time.time() - tk),
        }
        p(f"[fold{k}] DONE {report['folds'][f'fold{k}']} "
          f"({time.time() - tk:.0f}s)")
        expr_cache.clear()

    report["wall_s"] = round(time.time() - t0)
    (OUT / "audit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    outs = sorted(str(f.relative_to(OUT)) for f in OUT.rglob("*") if f.is_file())
    (OUT / "audit_manifest.json").write_text(json.dumps(
        {"files": {n: sha16(OUT / n) for n in outs},
         "pools": {f"fold{k}": sha16(POOL[k]) for k in folds},
         "created_at": time.strftime("%Y-%m-%d %H:%M:%S")},
        ensure_ascii=False, indent=1), encoding="utf-8")
    p(f"AUDIT_DONE folds={folds} wall={time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
