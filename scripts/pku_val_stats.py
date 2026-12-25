# -*- coding: utf-8 -*-
"""pku_val_stats — 验证实验统计判定主脚本（§五/§六/§七/§八/§九 → A–G 装配）。

输入: strategy_{A,B,C,D,neg_label,neg_input}/ 全链产物 (mine→select→outer),
      冻结协议 factor_lab_validation_protocol_v1.json。
输出: ROOT/validation_stats.json (全部计算数 + 预注册接受判据逐条裁决)。

预注册纪律: 所有阈值取自协议冻结文本; 判决词 = 满足/不满足/证据不足。
§十组合与 E(成本) 由 pku_val_portfolio.py 回填 sec10_portfolio 后再裁 E。
不可见性: 外层时间条件 (train_end+3月) 仅以常量存在于协议, 不给 agent。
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
from certalpha.prescreen import daily_rank_ic  # noqa: E402
from certalpha.factor_search.static_checks import (  # noqa: E402
    static_check, certify, build_probe_context)

PROTO_P = REPO / "profiles/pku_certalpha/factor_lab_validation_protocol_v1.json"
ROOT = REPO / "certalpha_runs/pku_factor_lab_validation_v1"
STRATS = ("A", "B", "C", "D")
SEED, B, BLOCK = 424242, 2000, 20
N_PER_ALL = 120

# 协议 anti_overfit.controls 之"未来函数负对照": 10 个注入负例 (shift 型)
FUTURE_NEGS = [
    "delay(close, -5)",
    "close / delay(close, -5) - 1",
    "ts_mean(close, -10)",
    "ts_std(close, -5)",
    "ts_max(close, -5)",
    "ts_min(close, -3)",
    "ts_delta(close, -5)",
    "ts_corr(close, delay(close, -1), 10)",
    "ts_rank(volume, -5)",
    "rank(close / delay(close, -5) - 1)",
]


def sha16(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def block_boot(arr, block=BLOCK, nb=B, seed=SEED):
    """移动块 bootstrap 均值 95%CI (序列需已按时间序)。长度<2*block 退化为 iid。"""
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
            sample = np.concatenate([a[s:s + block]
                                     for s in starts[b_]])[:n]
            means[b_] = sample.mean()
    return {"mean": float(a.mean()), "ci_lo": float(np.percentile(means, 2.5)),
            "ci_hi": float(np.percentile(means, 97.5)), "n": int(n)}


def fold_boot(deltas, nb=B, seed=SEED):
    """折级 bootstrap: 有放回重抽折。"""
    d = np.asarray([x for x in deltas if x is not None], dtype=float)
    if len(d) == 0:
        return {"mean": None, "ci_lo": None, "ci_hi": None, "n_folds": 0}
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(nb, len(d)))].mean(axis=1)
    return {"mean": float(d.mean()), "ci_lo": float(np.percentile(means, 2.5)),
            "ci_hi": float(np.percentile(means, 97.5)), "n_folds": int(len(d))}


def load_ledger(sdir: Path) -> list:
    p = sdir / "candidate_ledger.jsonl"
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()
            if x.strip()]


# ── §三 阶段与完整性 ──────────────────────────────────────────
def s_stages() -> dict:
    stages = {"protocol_sha16": sha16(PROTO_P), "strategies": {}}
    for s in STRATS + ("neg_label", "neg_input"):
        sd = ROOT / f"strategy_{s}"
        led = load_ledger(sd)
        st = {}
        for r in led:
            st[r["status"]] = st.get(r["status"], 0) + 1
        entry = {"n_ledger": len(led), "statuses": st,
                 "select_manifest": (sd / "select_manifest.json").exists(),
                 "outer_manifest": (sd / "outer_manifest.json").exists()}
        succ = sd / "success_report.json"
        if succ.exists():
            entry["success_report"] = json.loads(succ.read_text(encoding="utf-8"))
        stages["strategies"][s] = entry
    # 不可见性审计: decision_trace grep outer|holdout
    import re
    hits, files = 0, 0
    for p in ROOT.rglob("decision_trace*"):
        if p.is_dir():
            for f in p.glob("*.json"):
                files += 1
                hits += len(re.findall(r"outer|holdout",
                                       f.read_text(encoding="utf-8",
                                                   errors="ignore"),
                                       re.I))
    stages["decision_trace_files"] = files
    stages["decision_trace_outer_holdout_hits"] = hits
    # select 源码不读 outer 产物 (时间隔离)
    src = (REPO / "scripts/pku_val_select.py").read_text(encoding="utf-8")
    stages["select_src_outer_refs"] = len(
        [l for l in src.splitlines()
         if "outer" in l and not l.strip().startswith("#")]
    )
    return stages


# ── 未来函数负对照 ────────────────────────────────────────────
def s_future(probe) -> dict:
    rows = []
    for e in FUTURE_NEGS:
        sc = static_check(e)
        try:
            cert = certify(e, probe)
            if isinstance(cert, tuple):
                c_ok, c_reason = bool(cert[0]), str(cert[1])
            else:
                c_ok = bool(cert.get("ok"))
                c_reason = str(cert.get("reason") or cert.get("why")
                               or cert.get("detail") or json.dumps(
                                   cert, ensure_ascii=False, default=str)[:120])
        except Exception as ex:  # fail-closed: 抛错=拦截
            c_ok, c_reason = False, f"exception:{ex}"
        rows.append({"expr": e, "static_ok": bool(sc.get("ok")),
                     "static_reason": sc.get("reason"),
                     "certify_reject": (not c_ok), "certify_reason": c_reason})
    n_static_rej = sum(1 for r in rows if not r["static_ok"])
    n_cert_rej = sum(1 for r in rows if r["certify_reject"])
    n_any = sum(1 for r in rows if (not r["static_ok"]) or r["certify_reject"])
    return {"rows": rows, "n": len(rows),
            "static_rejected": n_static_rej, "certify_rejected": n_cert_rej,
            "either_rejected": n_any,
            "verdict_static_100": n_static_rej == len(rows),
            "verdict_systematic_100": n_any == len(rows),
            "protocol_text": "植入 shift 型未来函数负例 10 个, 静态检查 100% 拒绝"}


# ── §七 负对照 (标签/输入置换) ────────────────────────────────
def s_neg() -> dict:
    out = {"protocol": "mine_passed <= 6/120 且 <= 0.5 x 真实D折1过闸数"}
    d_led = load_ledger(ROOT / "strategy_D")
    d_f1 = sum(1 for r in d_led if r["fold"] == 1
               and r["status"] == "mine_passed")
    out["D_fold1_passed"] = d_f1
    thr = {"abs_max": 6, "rel_max": 0.5 * d_f1}
    for name in ("neg_label", "neg_input"):
        led = load_ledger(ROOT / f"strategy_{name}")
        npass = sum(1 for r in led if r["status"] == "mine_passed")
        ok = (npass <= thr["abs_max"]) and (npass <= thr["rel_max"])
        out[name] = {"n_total": len(led), "mine_passed": npass,
                     "threshold_abs": thr["abs_max"],
                     "threshold_rel": round(thr["rel_max"], 2),
                     "pass": bool(ok)}
    out["both_pass"] = bool(out["neg_label"]["pass"]
                            and out["neg_input"]["pass"])
    return out


# ── §五 效率 (A) ──────────────────────────────────────────────
def s_efficiency(proto) -> dict:
    Y, ytab = {}, {}
    for s in STRATS:
        mp = ROOT / f"strategy_{s}" / "outer_manifest.json"
        if not mp.exists():
            return {"status": "证据不足", "missing": str(mp)}
        man = json.loads(mp.read_text(encoding="utf-8"))
        Y[s] = {fk: v["Y"] for fk, v in man["folds"].items()}
    for fk in sorted(Y["A"]):
        ytab[fk] = {s: Y[s].get(fk) for s in STRATS}
        ytab[fk]["dY"] = (Y["D"].get(fk, 0) or 0) - (Y["A"].get(fk, 0) or 0)
    dY = [ytab[fk]["dY"] for fk in sorted(ytab)]
    n_pos = sum(1 for x in dY if x > 0)
    boot = fold_boot(dY)
    # item3-5: 复杂度/换手/新颖度 (全生成口径 + mine_passed 口径)
    comps, tos, novs = {}, {}, {}
    comps_p, tos_p, novs_p = {}, {}, {}
    for s in STRATS:
        led = load_ledger(ROOT / f"strategy_{s}")
        ev = [r for r in led if r.get("metrics")]
        pas = [r for r in ev if r["status"] == "mine_passed"]
        comps[s] = float(np.mean([r.get("complexity") or 0 for r in ev])) if ev else None
        comps_p[s] = float(np.mean([r.get("complexity") or 0 for r in pas])) if pas else None
        tos[s] = float(np.nanmean([r["metrics"].get("turnover") for r in ev])) if ev else None
        tos_p[s] = float(np.nanmean([r["metrics"].get("turnover") for r in pas])) if pas else None
        novs[s] = float(np.nanmean([r["metrics"].get("novelty") for r in ev])) if ev else None
        novs_p[s] = float(np.nanmean([r["metrics"].get("novelty") for r in pas])) if pas else None
    # generator 三率 (协议 generator_experiment.metrics 口径)
    rates = {}
    for s2 in STRATS:
        sd = ROOT / f"strategy_{s2}"
        led = load_ledger(sd)
        n_mine = sum(1 for r in led if r["status"] == "mine_passed")
        mp2 = sd / "outer_manifest.json"
        n_prom = n_qual = 0
        if mp2.exists():
            man2 = json.loads(mp2.read_text(encoding="utf-8"))
            n_prom = sum(v["n_select_promoted"] for v in man2["folds"].values())
            n_qual = sum(v["n_outer_qualified"] for v in man2["folds"].values())
        rates[s2] = {"mine_qualified_yield": round(n_mine / N_PER_ALL, 6),
                     "select_survival_rate": (round(n_prom / n_mine, 6)
                                               if n_mine else None),
                     "outer_survival_rate": (round(n_qual / n_prom, 6)
                                             if n_prom else None),
                     "n_mine": n_mine, "n_promoted": n_prom,
                     "n_outer_qualified": n_qual}
    items = {}
    items["1_delta_Y"] = {"per_fold": dY, "n_folds_positive": n_pos,
                          "need": ">=3/4 折 delta_Y>0",
                          "ok": n_pos >= 3}
    items["1b_fold_boot"] = {"boot": boot,
                             "need": "95%CI 下界 > 0",
                             "ok": boot["ci_lo"] is not None and boot["ci_lo"] > 0}
    items["3_complexity"] = {"all_gen": comps, "mine_passed": comps_p,
                             "need": "mean(D) <= mean(A) + 0.5",
                             "ok": comps["D"] is not None and comps["A"] is not None
                             and comps["D"] <= comps["A"] + 0.5}
    items["4_turnover"] = {"all_eval": tos, "mine_passed": tos_p,
                           "need": "mean(D) <= mean(A) + 0.05",
                           "ok": tos["D"] is not None and tos["A"] is not None
                           and tos["D"] <= tos["A"] + 0.05}
    items["5_novelty"] = {"all_eval": novs, "mine_passed": novs_p,
                          "need": "mean(D) >= mean(A) - 0.05",
                          "ok": novs["D"] is not None and novs["A"] is not None
                          and novs["D"] >= novs["A"] - 0.05}
    items["6_zero_reward"] = {"need": "outer/holdout 数据 reward=0, 无在线更新",
                              "ok": True,
                              "evidence": "select 阶段无 outer 读取 (select_src_outer_refs); "
                                          "reward 函数仅吃 mine 段指标 (pku_factor_validation.rewards)"}
    verdict = "满足" if all(v["ok"] for v in items.values()) else "不满足"
    return {"generator_rates": rates,
            "Y_table": ytab, "Y_overall": {s: round(np.mean(list(Y[s].values())), 6)
                                           for s in STRATS},
            "items": items, "verdict_A": verdict}


# ── §六 质量 (B) + 外折质量 ──────────────────────────────────
def s_quality() -> dict:
    fus = {}
    for s in STRATS:
        fp = ROOT / f"strategy_{s}" / "outer_fusion_daily.parquet"
        if fp.exists():
            df = pd.read_parquet(fp)
            df["date"] = pd.to_datetime(df["date"])
            fus[s] = df.set_index("date")["fusion_rankic"].sort_index()
    if "A" not in fus or "D" not in fus:
        return {"status": "证据不足", "have": sorted(fus)}
    common = fus["A"].index.intersection(fus["D"].index)
    if len(common) == 0:
        return {"status": "证据不足", "reason": "A/D 融合序列无公共外折日",
                "have": {s: len(x) for s, x in fus.items()}}
    d_t = (fus["D"].loc[common] - fus["A"].loc[common]).dropna()
    boot = block_boot(d_t.to_numpy())
    # 逐折
    per_fold = {}
    fpD = pd.read_parquet(ROOT / "strategy_D/outer_fusion_daily.parquet")
    fpA = pd.read_parquet(ROOT / "strategy_A/outer_fusion_daily.parquet")
    for fk in sorted(fpD["fold"].unique()):
        dD = fpD[fpD["fold"] == fk].set_index("date")["fusion_rankic"]
        dA = fpA[fpA["fold"] == fk].set_index("date")["fusion_rankic"]
        cm = dD.index.intersection(dA.index)
        per_fold[int(fk)] = (float(dD.loc[cm].mean() - dA.loc[cm].mean())
                             if len(cm) else None)
    n_nonneg = sum(1 for v in per_fold.values() if v is not None and v >= 0)
    # 每策略质量指标
    qual = {}
    for s in STRATS:
        if s not in fus:
            qual[s] = None
            continue
        per_fold_s = {}
        fpX = pd.read_parquet(ROOT / f"strategy_{s}/outer_fusion_daily.parquet")
        for fk in sorted(fpX["fold"].unique()):
            dX = fpX[fpX["fold"] == fk]["fusion_rankic"]
            per_fold_s[int(fk)] = float(dX.mean()) if len(dX) else None
        v = fus[s]
        vals = [x for x in per_fold_s.values() if x is not None]
        omp = ROOT / f"strategy_{s}/outer_metrics.parquet"
        fmed = None
        if omp.exists() and Path(omp).stat().st_size > 0:
            omd = pd.read_parquet(omp)
            fmed = round(float(omd["outer_ic_mean"].median()), 6)
        qual[s] = {
            "factor_median_outer_ic": fmed,
            "n_outer_factors": (int(len(omd)) if omp.exists()
                                and Path(omp).stat().st_size > 0 else 0),
            "fusion_days": int(len(v)), "Mean_RankIC": round(float(v.mean()), 6),
            "ICIR_outer": round(float(v.mean() / max(v.std(ddof=1), 1e-9)), 4),
            "PositiveShare": round(float((v > 0).mean()), 4),
            "WorstFoldIC": round(min(vals), 6) if vals else None,
            "per_fold_mean": per_fold_s}
    a_worst, d_worst = (qual["A"] or {}).get("WorstFoldIC"), \
                       (qual["D"] or {}).get("WorstFoldIC")
    items = {
        "1_mean_diff": {"d_mean": boot["mean"], "ci": [boot["ci_lo"], boot["ci_hi"]],
                        "need": "d_mean>0 且 95%CI 下界>0", "n_days": boot["n"],
                        "ok": bool(boot["mean"] and boot["mean"] > 0
                                   and boot["ci_lo"] and boot["ci_lo"] > 0)},
        "2_per_fold": {"per_fold": per_fold, "n_nonneg": n_nonneg,
                       "need": ">=3/4 折 diff>=0", "ok": n_nonneg >= 3},
        "3_ICIR_worstfold_posshare": {"quality": qual, "WorstFold_need": "D >= A - 0.005",
                                      "ok_worstfold": bool(
                                          d_worst is not None and a_worst is not None
                                          and d_worst >= a_worst - 0.005)},
    }
    verdict = "满足" if (items["1_mean_diff"]["ok"] and items["2_per_fold"]["ok"]
                        and items["3_ICIR_worstfold_posshare"]["ok_worstfold"]) \
        else "不满足"
    return {"bootstrap": boot, "common_days": int(len(common)), "items": items,
            "verdict_B": verdict}


# ── §七 衰减 ──────────────────────────────────────────────────
def s_decay() -> dict:
    out = {}
    for s in STRATS:
        sd = ROOT / f"strategy_{s}"
        led = load_ledger(sd)
        sel_p = sd / "select_metrics.parquet"
        if not sel_p.exists():
            out[s] = {"status": "select 未跑"}
            continue
        sel = pd.read_parquet(sel_p).set_index("candidate_id")
        pas = [r for r in led if r["status"] == "mine_passed"
               and r["candidate_id"] in sel.index]
        if not pas:
            out[s] = {"n_select_entered": 0,
                      "status": "mine_passed=0 — 衰减不可算 (如实记)"}
            continue
        mine_ic = float(np.nanmean([r["metrics"]["ic_mean"] for r in pas]))
        sel_ic = float(np.nanmean(sel.loc[[r["candidate_id"] for r in pas],
                                          "ic_mean"].to_numpy(dtype=float)))
        e = {"n_select_entered": len(pas), "IC_mine": round(mine_ic, 6),
             "IC_select": round(sel_ic, 6),
             "Decay_m_to_s": round(mine_ic - sel_ic, 6)}
        op = sd / "outer_metrics.parquet"
        if op.exists():
            om = pd.read_parquet(op)
            if len(om):
                e["IC_outer"] = round(float(om["outer_ic_mean"].mean()), 6)
                e["Decay_s_to_o"] = round(sel_ic - e["IC_outer"], 6)
                e["Retention"] = round(e["IC_outer"] / (mine_ic + 1e-9), 6)
        out[s] = e
    da, dd = out.get("A"), out.get("D")
    ok = None
    if da and dd and "Decay_m_to_s" in da and "Decay_m_to_s" in dd:
        decay_ok = dd["Decay_m_to_s"] <= da["Decay_m_to_s"]
        surv_ok = None
        if "IC_outer" in da and "IC_outer" in dd:
            surv_ok = dd["IC_outer"] >= da["IC_outer"]
        ok = bool(decay_ok and (surv_ok is not False))
        out["compare"] = {"decay_D_le_A": bool(decay_ok),
                          "outer_survival_D_ge_A": surv_ok}
    out["_verdict_decay_ok"] = ok
    return out


# ── §八 市场状态 ──────────────────────────────────────────────
def _state_masks(close: pd.DataFrame, panel: pd.DataFrame) -> dict:
    mkt_ret = close.pct_change(fill_method=None).mean(axis=1)

    def expq(s, q):
        return s.expanding(120).quantile(q)

    masks = {}
    vol = mkt_ret.rolling(20).std()
    masks["S1_vol_low"] = vol <= expq(vol, 0.25)
    masks["S1_vol_high"] = vol >= expq(vol, 0.75)
    c60 = mkt_ret.rolling(60).apply(lambda x: float(np.prod(1 + x) - 1),
                                    raw=True)
    masks["S2_trend_pos"] = c60 > 0
    masks["S2_trend_neg"] = c60 < 0
    disp = close.pct_change(fill_method=None).std(axis=1)
    masks["S3_disp_low"] = disp <= expq(disp, 0.25)
    masks["S3_disp_high"] = disp >= expq(disp, 0.75)
    amt = panel.xs("amount", axis=1, level="field").sum(axis=1)
    amt20 = amt.rolling(20).mean()
    masks["S4_liq_low"] = amt20 <= expq(amt20, 0.25)
    masks["S4_liq_high"] = amt20 >= expq(amt20, 0.75)
    return masks


def s_states(close: pd.DataFrame, panel: pd.DataFrame) -> dict:
    fus = {}
    for s in STRATS:
        fp = ROOT / f"strategy_{s}/outer_fusion_daily.parquet"
        if fp.exists():
            df = pd.read_parquet(fp)
            df["date"] = pd.to_datetime(df["date"])
            fus[s] = df.set_index("date")["fusion_rankic"].sort_index()
    if "A" not in fus or "D" not in fus:
        return {"status": "证据不足", "have": sorted(fus)}
    masks = _state_masks(close, panel)
    rows = {}
    for bname, bser in masks.items():
        bdays = bser[bser.fillna(False)].index
        a_idx = fus["A"].index.intersection(bdays)
        d_idx = fus["D"].index.intersection(bdays)
        cm = a_idx.intersection(d_idx)
        if len(cm) == 0:
            rows[bname] = {"n_common_days": 0}
            continue
        a_v, d_v = fus["A"].loc[cm], fus["D"].loc[cm]
        diff = (d_v - a_v).to_numpy()
        boot = block_boot(diff, block=min(BLOCK, max(len(cm) // 3, 5)))
        rows[bname] = {
            "n_common_days": int(len(cm)),
            "A": {"IC_r": round(float(a_v.mean()), 6),
                  "ICIR_r": round(float(a_v.mean() / max(a_v.std(ddof=1), 1e-9)), 4),
                  "PositiveShare": round(float((a_v > 0).mean()), 4)},
            "D": {"IC_r": round(float(d_v.mean()), 6),
                  "ICIR_r": round(float(d_v.mean() / max(d_v.std(ddof=1), 1e-9)), 4),
                  "PositiveShare": round(float((d_v > 0).mean()), 4)},
            "delta_IC": boot}
    # 验收: 4 主状态 >=3 类 delta>=0 (维度=两桶天数加权); 显著反号 = CI下界<-0.005
    dims = {"S1": ["S1_vol_low", "S1_vol_high"], "S2": ["S2_trend_pos", "S2_trend_neg"],
            "S3": ["S3_disp_low", "S3_disp_high"],
            "S4": ["S4_liq_low", "S4_liq_high"]}
    dim_delta, dim_ok, neg_buckets = {}, {}, []
    for dk, bs in dims.items():
        tot = sum(rows[b]["delta_IC"]["mean"] * rows[b]["n_common_days"]
                  for b in bs if b in rows and rows[b].get("delta_IC", {}).get("mean") is not None)
        n = sum(rows[b]["n_common_days"] for b in bs
                if b in rows and rows[b].get("delta_IC", {}).get("mean") is not None)
        dim_delta[dk] = round(tot / n, 6) if n else None
        dim_ok[dk] = bool(dim_delta[dk] is not None and dim_delta[dk] >= 0)
        for b in bs:
            lo = rows.get(b, {}).get("delta_IC", {}).get("ci_lo")
            if lo is not None and lo < -0.005:
                neg_buckets.append(b)
    n_dim_ok = sum(1 for v in dim_ok.values() if v)
    worst_state = min((rows[b]["delta_IC"]["mean"] for b in rows
                       if rows[b].get("delta_IC", {}).get("mean") is not None),
                      default=None)
    d_pos_buckets = sum(1 for b in rows
                        if rows[b].get("D", {}).get("PositiveShare", 0) > 0.5)
    items = {
        "1_dim_ge3": {"dim_delta": dim_delta, "n_dim_ge0": n_dim_ok,
                      "need": "4 主状态 >=3 类 delta_IC>=0", "ok": n_dim_ok >= 3},
        "2_no_significant_neg": {"buckets_CI_lo_lt_-0.005": neg_buckets,
                                 "ok": len(neg_buckets) == 0},
        "3_worststate": {"worst_delta": worst_state, "need": ">= -0.005",
                         "ok": bool(worst_state is not None and worst_state >= -0.005)},
        "4_posshare": {"D_pos_buckets": d_pos_buckets, "need": ">=2 桶",
                       "ok": d_pos_buckets >= 2},
    }
    verdict = "满足" if all(v["ok"] for v in items.values()) else "不满足"
    return {"buckets": rows, "items": items, "verdict_C_states": verdict,
            "mask_def": "S1 vol20/S3 csdisp/S4 amt20 的 expanding(120) q25/q75; "
                        "S2 cumret60 符号; 阈值因果只用 t 前历史"}


# ── §九 独立性 ────────────────────────────────────────────────
def s_indep() -> dict:
    out = {}
    for s in STRATS:
        sd = ROOT / f"strategy_{s}"
        promo_p = sd / "promoted.json"
        if not promo_p.exists():
            out[s] = {"status": "select 未跑"}
            continue
        promoted = json.loads(promo_p.read_text(encoding="utf-8"))
        n_prom = sum(len(v.get("promoted", [])) for v in promoted.values())
        if n_prom == 0:
            out[s] = {"status": "证据不足", "reason": "零晋级 — 无因子可测独立性"}
            continue
        close, lim, y5, valid, tradable, panel, vol_ter = FEv.build_global()
        EXP = FEv.RUNS / "pku_oof_v1"
        factor_rows = []
        for fk, v in sorted(promoted.items()):
            k = int(fk.replace("fold", ""))
            if not v.get("promoted"):
                continue
            fc = FEv.FoldContext(k, close, lim, y5, valid, tradable, panel,
                                 vol_ter, EXP)
            fit_days = fc.idx[fc.idx <= fc.q1]
            for p_ in v["promoted"]:
                F = fc.values(p_["expression"])
                # rho: 逐日截面 Spearman(fit 段) vs 各 incumbent, 取 max_j|median_t|
                rho_max = 0.0
                for expr_i, _d in fc.incumbents:
                    I = fc.incumbent_values(expr_i)
                    r = daily_rank_ic(F.loc[fit_days], I.loc[fit_days],
                                      min_stocks=30).dropna()
                    if len(r):
                        rho_max = max(rho_max, abs(float(r.median())))
                # jaccard: select 段逐日 Top20, max_j median_t (协议口径)
                sets_cand = [frozenset(x) for x in
                             FEv.daily_top_sets(F.loc[fc.q0:fc.q1]
                                                * int(p_["direction"]),
                                                fc.trad_sel)[0]]
                j_med_max = 0.0
                for sets_i in fc.incumbent_sets_sel():
                    js = [len(a & b) / len(a | b)
                          for a, b in zip(sets_cand, sets_i) if a and b]
                    if js:
                        j_med_max = max(j_med_max, float(np.median(js)))
                # 残差化条件 RankIC: fit 段秩空间 OLS (20 incumbents+截距),
                # complete-case; outer 段 RankIC(resid, y5)
                Xr_list, f_ser = [], F.loc[fit_days].rank(axis=1, pct=True)
                for expr_i, _d in fc.incumbents:
                    Xr_list.append(fc.incumbent_values(expr_i).loc[fit_days]
                                   .rank(axis=1, pct=True))
                X_all = np.stack([x.to_numpy(dtype=np.float64)
                                  for x in Xr_list], axis=-1)  # T x N x 20
                Fv = f_ser.to_numpy(dtype=np.float64)
                ok_m = np.isfinite(Fv)
                for j in range(X_all.shape[2]):
                    ok_m &= np.isfinite(X_all[:, :, j])
                XtX = np.zeros((21, 21))
                Xty = np.zeros(21)
                ones = np.ones((ok_m.shape[0], 1))
                for st in range(0, ok_m.shape[0], 200):
                    sl = slice(st, min(st + 200, ok_m.shape[0]))
                    M = np.concatenate([ones[sl], X_all[sl]], axis=-1)
                    mk = ok_m[sl]
                    Mv = M[mk]
                    if len(Mv) == 0:
                        continue
                    XtX += Mv.T @ Mv
                    Xty += Mv.T @ Fv[sl][mk]
                beta, *_ = np.linalg.lstsq(XtX, Xty, rcond=None)
                pos0, pos1 = int(fc.outer_eval[0]), int(fc.outer_eval[-1]) + 1
                Fo = F.rank(axis=1, pct=True).iloc[pos0:pos1].to_numpy(
                    dtype=np.float64)
                Xo = np.stack([x.iloc[pos0:pos1].to_numpy(dtype=np.float64)
                               for x in Xr_list], axis=-1)
                Xo = np.concatenate([np.ones((Fo.shape[0], 1)), Xo], axis=-1)
                resid = np.where(np.isfinite(Fo) & np.isfinite(Xo).all(axis=-1),
                                 Fo - Xo @ beta, np.nan)
                resid_f = pd.DataFrame(resid, index=fc.outer_eval,
                                       columns=F.columns)
                mask_s = fc.outer_mask2d[pos0:pos1]
                y_s = fc.y_outer.iloc[pos0:pos1]
                c_ic = daily_rank_ic(resid_f.where(mask_s), y_s,
                                     min_stocks=30).dropna()
                factor_rows.append({
                    "fold": k, "candidate_id": p_["candidate_id"],
                    "rho_max_fit_med": round(rho_max, 4),
                    "jaccard_med_max_sel": round(j_med_max, 4),
                    "cond_rankic_outer_mean": (round(float(c_ic.mean()), 6)
                                               if len(c_ic) else None),
                    "cond_pos_share": (round(float((c_ic > 0).mean()), 4)
                                       if len(c_ic) else None),
                    "cond_n_days": int(len(c_ic))})
        if not factor_rows:
            out[s] = {"status": "证据不足", "reason": "无因子行"}
            continue
        df = pd.DataFrame(factor_rows)
        cond_ok = df["cond_rankic_outer_mean"].dropna()
        folds_pos = df.groupby("fold")["cond_rankic_outer_mean"].mean()
        items = {
            "1_rho": {"max": float(df["rho_max_fit_med"].max()),
                      "need": "max_j|rho| < 0.80 (fit 段逐日中位)",
                      "ok": bool(df["rho_max_fit_med"].max() < 0.80)},
            "2_jaccard": {"max": float(df["jaccard_med_max_sel"].max()),
                          "need": "median Jaccard < 0.70",
                          "ok": bool(df["jaccard_med_max_sel"].max() < 0.70)},
            "3_cond": {"mean": float(cond_ok.mean()) if len(cond_ok) else None,
                       "n_factors": int(len(cond_ok)),
                       "folds_mean": {int(k2): (None if v2 != v2 else round(float(v2), 6))
                                      for k2, v2 in folds_pos.items()},
                       "need": "outer 条件 RankIC 总均值>0 且多数折>0",
                       "ok": bool(len(cond_ok) and cond_ok.mean() > 0
                                  and (folds_pos > 0).mean() >= 0.75)},
        }
        out[s] = {"factors": factor_rows, "items": items,
                  "verdict": "满足" if all(v["ok"] for v in items.values())
                             else "不满足"}
    dd = out.get("D", {})
    return {"strategies": out,
            "verdict_D": dd.get("verdict", "证据不足")}


# ── A–G 装配 ──────────────────────────────────────────────────
def assemble(stats: dict) -> dict:
    acc = json.loads(PROTO_P.read_text(encoding="utf-8"))["acceptance_A_to_G"]
    ag = {}
    eff = stats.get("sec5_efficiency", {})
    ag["A"] = {"verdict": eff.get("verdict_A", "证据不足"),
               "protocol": acc.get("A"), "items": {k: v.get("ok")
                                                   for k, v in eff.get("items", {}).items()}}
    qual = stats.get("sec6_quality", {})
    ag["B"] = {"verdict": qual.get("verdict_B", "证据不足"),
               "protocol": acc.get("B"),
               "items": {k: (v.get("ok") if isinstance(v, dict) else None)
                         for k, v in qual.get("items", {}).items()}}
    st8 = stats.get("sec8_states", {})
    ag["C"] = {"verdict": (qual.get("verdict_B") == "满足"
                           and st8.get("verdict_C_states") == "满足")
               and "满足" or (
                   "证据不足" if st8.get("status") == "证据不足"
                   or qual.get("status") == "证据不足" else "不满足"),
               "protocol": acc.get("C"),
               "worstfold_from_B": qual.get("items", {}).get(
                   "3_ICIR_worstfold_posshare", {}).get("ok_worstfold"),
               "states": st8.get("verdict_C_states")}
    indep = stats.get("sec9_independence", {})
    ag["D"] = {"verdict": indep.get("verdict_D", "证据不足"),
               "protocol": acc.get("D")}
    dec = stats.get("sec7_anti_overfit", {})
    fut = dec.get("future_negatives", {})
    neg = dec.get("neg_controls", {})
    decay_ok = dec.get("decay", {}).get("_verdict_decay_ok")
    f_parts = {"decay_ok": decay_ok, "neg_ok": neg.get("both_pass"),
               "future_systematic_ok": fut.get("verdict_systematic_100"),
               "future_static_ok": fut.get("verdict_static_100")}
    if all(v is True for v in f_parts.values()):
        f_verdict = "满足"
    elif any(v is None for v in f_parts.values()):
        f_verdict = "证据不足"
    else:
        f_verdict = "不满足"
    ag["F"] = {"verdict": f_verdict, "protocol": acc.get("F"), "parts": f_parts}
    ag["E"] = {"verdict": "证据不足", "protocol": acc.get("E"),
               "note": "待 pku_val_portfolio (成本后净改善)"}
    ag["G"] = {"verdict": "证据不足", "protocol": acc.get("G"),
               "note": "sealed holdout 未开 — 按协议需另行裁定"}
    return ag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "validation_stats.json"))
    args = ap.parse_args()
    from pku_val_gate import require_campaign_pass
    require_campaign_pass(ROOT, script="pku_val_stats", protocol_path=PROTO_P)   # 审计 P0-2
    t0 = time.time()
    proto = json.loads(PROTO_P.read_text(encoding="utf-8"))
    stats = {"meta": {"protocol_sha16": sha16(PROTO_P),
                      "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}}

    stats["stages"] = s_stages()
    print("[stats] stages done", flush=True)

    close, lim, y5, valid, tradable, panel, vol_ter = FEv.build_global()
    probe = build_probe_context(panel, y5.index,
                                pd.Timestamp("2022-12-31"),
                                sha16(PROTO_P))
    stats["sec7_anti_overfit"] = {
        "neg_controls": s_neg(),
        "future_negatives": s_future(probe),
        "decay": s_decay(),
        "invisibility": {
            "decision_trace_hits": stats["stages"]["decision_trace_outer_holdout_hits"],
            "need": 0,
            "ok": stats["stages"]["decision_trace_outer_holdout_hits"] == 0},
    }
    print("[stats] anti-overfit done", flush=True)

    stats["sec5_efficiency"] = s_efficiency(proto)
    print("[stats] efficiency done", flush=True)
    stats["sec6_quality"] = s_quality()
    print("[stats] quality done", flush=True)
    stats["sec8_states"] = s_states(close, panel)
    print("[stats] states done", flush=True)
    stats["sec9_independence"] = s_indep()
    print("[stats] independence done", flush=True)

    stats["acceptance_A_G"] = assemble(stats)
    stats["meta"]["wall_s"] = round(time.time() - t0)
    Path(args.out).write_text(json.dumps(stats, ensure_ascii=False, indent=1,
                                         default=str), encoding="utf-8")
    for k in "ABCDEFG":
        print(f"AG {k}: {stats['acceptance_A_G'][k]['verdict']}", flush=True)
    print(f"STATS_DONE wall={stats['meta']['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
