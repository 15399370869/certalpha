# -*- coding: utf-8 -*-
"""R24 千因子挖掘 v2: 价量族 + 价值族 + 预期/财务族 (ZZ1000, train-only 无泄漏).

与 mine1000 的差异:
  1. 新数据族: 估值(pe_ttm/pb/ps/total_mv/peg)+预期(rating_num/rpt_cnt_3m)
     +财务(roe/debt_ratio/gross_margin/bps) 基础信号 ~120 个;
  2. 评估窗口自动裁剪到因子定义窗口(数据边界不惩罚 coverage);
  3. 快速口径 = 官方 daily_rank_ic 逐位一致(零校准差), 保守带 ICIR>=0.35;
  4. 全部评估实时写 trial_ledger(confirm 协议域, 幂等 ast_hash)。

用法: ./.venv/Scripts/python.exe scripts/mine_r24.py [--universe zz1000]
"""
import sys, json, time, itertools
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from pathlib import Path

from certalpha._paths import CACHE_DIR
from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.prescreen import daily_rank_ic, turnover_stats
from certalpha.orchestrator import (OrchestratorConfig, protocol_hash,
                                    canonical_ast_hash, compile_expression,
                                    FactorSpec)
from certalpha import trial_ledger as tl
from certalpha import manifests as mf
from certalpha.value_loader import attach_value_panels, attach_panels
from certalpha.fund_loader import load_estimate_panels, load_finance_panels

UNIVERSE = sys.argv[sys.argv.index("--universe") + 1] if "--universe" in sys.argv else "zz1000"
TRAIN_END = "2022-12-31"
ICIR_BAND = 0.35          # 保守带(快速口径擦线高估 0.03-0.05)
MIN_COV = 0.80
OUT = Path(f"certalpha_runs/mine_r24_{UNIVERSE}.jsonl")

# ── 面板 ──
t0 = time.time()
cache = Path(f"../data/akshare_cache/{UNIVERSE}") if UNIVERSE != "hs300" else CACHE_DIR
bundle = build_panel(cache)
DATA_DIR = Path("../data")
n_val = attach_value_panels(bundle, DATA_DIR / "fund_cache" / "value",
                            fields=("pe_ttm", "pb", "ps", "total_mv", "peg"))
est = load_estimate_panels(DATA_DIR / "fund_cache" / "estimate",
                           bundle.panel.index, bundle.codes,
                           fields=("rpt_cnt_3m", "rating_num"))
fin = load_finance_panels(DATA_DIR / "fund_cache" / "finance",
                          bundle.panel.index, bundle.codes)
n_extra = attach_panels(bundle, {**est, **fin})
panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
close = bundle.close.loc[:, bundle.codes]
open_ = bundle.open_.loc[:, bundle.codes]
fwd = build_fwd_returns(close, 5, open_, timing="next_open")
print(f"[{UNIVERSE}] 票={len(bundle.codes)} 日={len(panel.index)} "
      f"估值={n_val} 预期财务={n_extra} | {time.time()-t0:.0f}s", flush=True)

# 因子定义窗口裁剪: 逐因子计算首个有效日
def eval_window(f):
    ratio = f.notna().mean(axis=1)
    valid = ratio.index[ratio >= 0.5]
    return valid[0] if len(valid) else None

# ── 候选生成 ──
cands: list[tuple[str, str, str]] = []   # (family, name, expr)

# 价量族(复用 mine1000 基础信号思路, 精简核心)
PRICE_SIGNALS = {
    "mom": ["close/delay(close,{w})-1", "ts_delta(close,{w})/delay(close,{w})",
            "ts_rank(close,{w})", "resi(close,{w})"],
    "rev": ["-ts_delta(close,{w})/ts_std(close,{w})", "delay(close,{w})/close-1"],
    "vol": ["ts_std(close/delay(close,1)-1,{w})", "-ts_std(close/delay(close,1)-1,{w})"],
    "vp":  ["corr(volume,close,{w})", "-corr(volume,close,{w})",
            "volume/ts_mean(volume,{w})", "-volume/ts_mean(volume,{w})",
            "ts_mean(corr(volume,close,{w}),10)"],
    "intra": ["(close-open)/open", "(high-low)/close",
              "(close-low)/(high-low+0.001)"],
}
WINS = [3, 5, 10, 20, 30, 60, 90, 120]
for fam, tpls in PRICE_SIGNALS.items():
    for tpl in tpls:
        if "{w}" in tpl:
            for w in WINS:
                cands.append((f"pv_{fam}", f"{fam}_{w}", tpl.format(w=w)))
        else:
            cands.append((f"pv_{fam}", f"{fam}_x", tpl))

# 价值族
VALUE_SIGNALS = {
    "v_pe":  ["-pe_ttm", "-clip(pe_ttm, 0, 500)", "ts_delta(clip(pe_ttm,0,500),{w})"],
    "v_pb":  ["-pb", "ts_delta(pb,{w})"],
    "v_ps":  ["-ps", "-clip(ps, 0, 100)"],
    "v_mv":  ["-total_mv", "-float_mv"],
    "v_peg": ["-clip(peg, 0, 10)"],
    "v_mix": ["rank(-pe_ttm) + rank(-pb)", "-pb/ts_mean(pb,{w})"],
}
for fam, tpls in VALUE_SIGNALS.items():
    for tpl in tpls:
        for w in ([5, 20, 60] if "{w}" in tpl else [0]):
            cands.append((fam, f"{fam}_{w}", tpl.format(w=w) if "{w}" in tpl else tpl))

# 预期/财务族
FUND_SIGNALS = {
    "f_rating": ["rating_num", "ts_delta(rating_num,{w})", "ts_mean(rating_num,{w})"],
    "f_cover":  ["rpt_cnt_3m", "-rpt_cnt_3m", "ts_delta(rpt_cnt_3m,{w})"],
    "f_roe":    ["roe", "ts_delta(roe,{w})"],
    "f_qual":   ["gross_margin", "-debt_ratio", "bps"],
}
for fam, tpls in FUND_SIGNALS.items():
    for tpl in tpls:
        for w in ([20, 60] if "{w}" in tpl else [0]):
            cands.append((fam, f"{fam}_{w}", tpl.format(w=w) if "{w}" in tpl else tpl))

# 跨族复合(单层外层 rank): 价量 × 价值/预期
PV_CORE = ["rank(-corr(volume,close,20))", "rank(close/delay(close,20)-1)",
           "rank(-ts_std(close/delay(close,1)-1,20))", "rank(volume/ts_mean(volume,20))",
           "rank(-ts_delta(close,5)/ts_std(close,5))"]
FUND_CORE = ["rank(-pe_ttm)", "rank(-pb)", "rank(-total_mv)", "rank(rating_num)",
             "rank(roe)", "rank(-debt_ratio)", "rank(rpt_cnt_3m)"]
for a, b in itertools.product(PV_CORE, FUND_CORE):
    cands.append(("cx_pv_fund", "cx", f"{a} + {b}"))
for a, b in itertools.product(FUND_CORE[:5], FUND_CORE[5:]):
    cands.append(("cx_fund", "cxf", f"{a} + {b}"))

# 平滑包装: 全候选 × ts_mean(5/10/20/60) + 取反
base_n = len(cands)
for fam, name, expr in list(cands):
    for w in (5, 10, 20, 60):
        cands.append((fam, name + f"_sm{w}", f"ts_mean({expr},{w})"))
    cands.append((fam, name + "_neg", f"-({expr})"))
print(f"候选总数: {len(cands)} (基础 {base_n})", flush=True)

# ── 快速评估(train-only + 官方口径) ──
train_mask = fwd.index <= pd.Timestamp(TRAIN_END)
fwd_tr = fwd.loc[train_mask]

# trial_ledger 回填域(与 ledger_backfill 完全一致: confirm 协议 + 同 campaign 派生)
import hashlib
from certalpha.orchestrator import config_from_profile
cfg = config_from_profile("confirmation_cn_equity",
                          workdir="certalpha_runs/_ledger_backfill",
                          holdout_start="2024-01-01", use_universe_mask=False)
phash = protocol_hash(cfg)
code_h = mf.code_manifest_hash()
data_h = mf.data_manifest_hash(CACHE_DIR)
CAMPAIGN = hashlib.sha256(f"{phash}|{code_h}|{data_h}".encode()).hexdigest()[:16]
existing = {(e.get("ast_hash"), e.get("protocol_hash"))
            for e in tl.read_events() if e.get("ast_hash")}

results, n_err = [], 0
t_eval = time.time()
for i, (fam, name, expr) in enumerate(cands):
    try:
        spec = FactorSpec(f"{fam}_{i}", name, fam, expr)
        fn = compile_expression(spec, panel)
        f = fn(panel)
        if not isinstance(f, pd.DataFrame) or f.shape[1] < 10:
            n_err += 1; continue
        w0 = eval_window(f)
        if w0 is None:
            n_err += 1; continue
        f_tr = f.loc[(f.index >= w0) & train_mask]
        fwd_sub = fwd_tr.loc[fwd_tr.index >= w0]
        ics = daily_rank_ic(f_tr, fwd_sub)
        if len(ics) < 60:
            continue
        mean_ic = float(ics.mean()); std_ic = float(ics.std(ddof=1))
        icir = mean_ic / std_ic if std_ic > 1e-12 else 0.0
        cov = float(f_tr.notna().mean().mean())
        rec = {"fam": fam, "expr": expr, "ic": round(mean_ic, 4),
               "icir": round(icir, 3), "cov": round(cov, 3),
               "win0": str(pd.Timestamp(w0).date())}
        results.append(rec)
        ah = canonical_ast_hash(expr)
        if (ah, phash) not in existing:
            fid = f"r24:{ah[:8]}"
            trial_id = tl.increment(label=fid, event_type="process_entry", factor_id=fid,
                         family_id=fam, seed=42, protocol_hash=phash,
                         campaign_id=CAMPAIGN, ast_hash=ah,
                         trial_kind="exploration",
                         selection_reason="batch_mining_live")
            tl.append_observation(fid, float(icir), trial_id=trial_id, family_id=fam, seed=42,
                                  protocol_hash=phash, campaign_id=CAMPAIGN,
                                  ast_hash=ah)
            existing.add((ah, phash))
    except tl.LedgerError:
        raise
    except Exception:
        n_err += 1
    if (i + 1) % 500 == 0:
        el = time.time() - t_eval
        print(f"[{i+1}/{len(cands)}] 评估 {len(results)} 错误 {n_err} | {el:.0f}s",
              flush=True)

# ── 过闸 + 多样性贪心 ──
passed = [r for r in results if abs(r["ic"]) >= 0.02 and abs(r["icir"]) >= ICIR_BAND
          and r["cov"] >= MIN_COV]
passed.sort(key=lambda r: -abs(r["icir"]))
print(f"\n快速过闸: {len(passed)} / {len(results)} 评估 (错误 {n_err})", flush=True)

# 换手闸门(官方 turnover_stats)
final = []
for r in passed[:200]:
    spec = FactorSpec("x", "x", "x", r["expr"])
    fn = compile_expression(spec, panel)
    f = fn(panel)
    w0 = eval_window(f)
    ts = turnover_stats(f.loc[f.index >= w0], n_top=30)
    r["turn"] = round(ts["mean_daily_turnover"], 3)
    if ts["mean_daily_turnover"] <= 3.0:
        final.append(r)
print(f"换手闸门后: {len(final)}", flush=True)

# 多样性贪心 |ρ|>0.75 跳过 — 向量化日截面相关(秩域), 避免逐对 stack join
def factor_matrix(expr):
    spec = FactorSpec("x", "x", "x", expr)
    fn = compile_expression(spec, panel)
    f = fn(panel)
    w0 = eval_window(f)
    return f.loc[f.index >= w0]

def _rank_stack(m):
    return m.rank(axis=1).to_numpy(dtype=np.float32)

def daily_cs_corr(a_rank, b_rank):
    """日截面 Pearson(秩) 相关的均值 — NaN 对逐日剔除。"""
    A, B = a_rank, b_rank
    ok = ~np.isnan(A) & ~np.isnan(B)
    Am = np.where(ok, A, np.nan); Bm = np.where(ok, B, np.nan)
    n = ok.sum(axis=1)
    ma = np.nanmean(Am, axis=1); mb = np.nanmean(Bm, axis=1)
    cov = np.nanmean(Am * Bm, axis=1) - ma * mb
    va = np.nanmean(Am * Am, axis=1) - ma * ma
    vb = np.nanmean(Bm * Bm, axis=1) - mb * mb
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / np.sqrt(va * vb)
    valid = (n >= 30) & ~np.isnan(r)
    return float(np.nanmean(r[valid])) if valid.any() else 0.0

sel, skipped = [], 0
sel_ranks = []
common_idx = None
for r in final:
    m = factor_matrix(r["expr"])
    if common_idx is None:
        common_idx = m.index
    else:
        m = m.reindex(common_idx)
    if m.dropna(how="all").empty:
        skipped += 1
        continue
    rk = _rank_stack(m)
    ok = True
    for sr in sel_ranks:
        if abs(daily_cs_corr(rk, sr)) > 0.75:
            ok = False; break
    if ok:
        sel.append(r); sel_ranks.append(rk)
    else:
        skipped += 1
print(f"多样性贪心: 选 {len(sel)} 跳 {skipped}", flush=True)

with open(OUT, "w", encoding="utf-8") as fh:
    for r in results:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump({"passed": final, "selected": sel},
          open(f"certalpha_runs/mine_r24_sel_{UNIVERSE}.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"写出 {OUT.name} + sel.json | 总耗时 {time.time()-t0:.0f}s")
