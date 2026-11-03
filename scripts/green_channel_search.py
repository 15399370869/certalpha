r"""绿色通道因子搜索 — 系统性批量搜索，不降低闸门。

协议：confirmation_snapshot_padded（同 D3 确认 profile）
数据：train 2018-2023 / holdout 2024-2026
候选池：反转/动量/波动率/量比/量价背离/流动性/价格位置 族 × 多窗口 (约 70 候选)
纪律：单一 campaign，逐一过 process()，train 全检→holdout 一次性终审
"""

from __future__ import annotations
import json, os, sys, time, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.orchestrator import Orchestrator, config_from_profile
from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.prescreen import PrescreenThresholds
from certalpha.spec import FactorSpec, LabelSpec, Source
from certalpha._paths import CACHE_DIR, RUNS_DIR

WORKDIR = os.path.join(RUNS_DIR, "green_channel_search")
HOLDOUT_START = "2024-01-01"
PRESCREEN = PrescreenThresholds(0.01, 0.05, 0.80)
HOLDOUT_MIN_ABS_IC = 0.005

def mk(fid: str, expr: str, param: dict | None = None) -> FactorSpec:
    return FactorSpec(
        factor_id=fid, hypothesis=fid, economic_rationale="systematic search",
        expression=expr,
        params=param or {"family": "green_search"},
        label=LabelSpec(horizon=5),
        source=Source(kb_docs=["green_channel_search"]))

# ============ 候选池定义（事前，不窥探 holdout） ============
CANDIDATES = []

# 1. 反转族：rank(-ret_k) for k in {5,10,15,20,30,40,60}
for k in [5, 10, 15, 20, 30, 40, 60]:
    CANDIDATES.append(mk(f"rev_{k}", f"rank(-(close/delay(close,{k})-1))", {"window": k, "family": "reversal"}))

# 2. 动量族：rank(ret_k) for k in {5,10,20,30,60,120}
for k in [5, 10, 20, 30, 60, 120]:
    CANDIDATES.append(mk(f"mom_{k}", f"rank(close/delay(close,{k})-1)", {"window": k, "family": "momentum"}))

# 3. 波动率族：rank(-ts_std(ret_1, k)) for k in {5,10,20,40}
for k in [5, 10, 20, 40]:
    CANDIDATES.append(mk(f"lvol_{k}", f"rank(-ts_std(close/delay(close,1)-1, {k}))", {"window": k, "family": "lowvol"}))

# 4. 量收缩族：rank(-volume/ts_mean(volume,k))
for k in [5, 10, 20, 40, 60]:
    CANDIDATES.append(mk(f"vshr_{k}", f"rank(-(volume/ts_mean(volume,{k})))", {"window": k, "family": "vol_shrink"}))

# 5. 量扩张族：rank(volume/ts_mean(volume,k))
for k in [5, 10, 20, 40, 60]:
    CANDIDATES.append(mk(f"vexp_{k}", f"rank(volume/ts_mean(volume,{k}))", {"window": k, "family": "vol_expand"}))

# 6. 价格位置族：rank((close - ts_min(close,k)) / (ts_max(close,k) - ts_min(close,k)))
for k in [10, 20, 40, 60]:
    CANDIDATES.append(mk(f"pos_{k}", f"rank((close - ts_min(close,{k})) / (ts_max(close,{k}) - ts_min(close,{k}) + 1e-10))", {"window": k, "family": "price_pos"}))

# 7. 成交额 delta 族：rank(-ts_delta(amount,k))
for k in [5, 10, 20]:
    CANDIDATES.append(mk(f"amt_delta_{k}", f"rank(-ts_delta(amount,{k}))", {"window": k, "family": "amount_delta"}))

# 8. 成交额比率族：rank(-amount/ts_mean(amount,k))
for k in [5, 10, 20]:
    CANDIDATES.append(mk(f"amt_ratio_{k}", f"rank(-(amount/ts_mean(amount,{k})))", {"window": k, "family": "amount_ratio"}))

# 9. SLP 族（不同衰减参数）
for dp in [0.5, 0.8, 1.0]:
    CANDIDATES.append(mk(f"slp_{dp}", f"rank(slp(close, {dp}))", {"delta_p": dp, "family": "slp"}))

# 10. 量价背离族：corr(rank(volume_ratio), rank(ret), m)
#    用 ret_5 和 volume_ratio_5
for m in [5, 10, 20]:
    CANDIDATES.append(mk(f"vp_div_{m}", f"corr(rank(volume/ts_mean(volume,5)), rank(close/delay(close,5)-1), {m})", {"window": m, "family": "vp_divergence"}))

# 11. 量价乘积族：rank(-ret_k) * rank(-volume_ratio_k)
for k in [5, 10, 20]:
    CANDIDATES.append(mk(f"vp_prod_{k}", f"rank(-(close/delay(close,{k})-1)) * rank(-(volume/ts_mean(volume,{k})))", {"window": k, "family": "vp_product"}))

# 12. 混合反转 (rank + ts_delta 风格)
for k in [5, 10, 20]:
    CANDIDATES.append(mk(f"delta_rev_{k}", f"rank(-ts_delta(close,{k}))", {"window": k, "family": "delta_reversal"}))

# 13. ema 反转
for k in [5, 10, 20]:
    CANDIDATES.append(mk(f"ema_rev_{k}", f"rank(ema(close,{k})/close - 1)", {"window": k, "family": "ema_reversal"}))

# 14. 量价 mean-reversion 增强
CANDIDATES.append(mk("vp_rev_e", "rank(-(close/ts_mean(close,20)-1)) * rank(-(volume/ts_mean(volume,20)))", {"window": 20, "family": "vp_rev_enhance"}))

# 15. 传统 5 因子（D3 基线，对照用）
CANDIDATES.append(mk("f1_lowvol", "rank(-ts_std(close/delay(close,1)-1, 20))", {"window": 20, "family": "legacy"}))
CANDIDATES.append(mk("f2_slp", "rank(slp(close, 0.8))", {"delta_p": 0.8, "family": "legacy"}))
CANDIDATES.append(mk("f3_rev21", "rank(-(close/delay(close,21)-1))", {"window": 21, "family": "legacy"}))
CANDIDATES.append(mk("f4_mom22", "rank(close/delay(close,22)-1)", {"window": 22, "family": "legacy"}))
CANDIDATES.append(mk("f5_shrink20", "rank(-(volume/ts_mean(volume,20)))", {"window": 20, "family": "legacy"}))

# 去重（按表达式）：同一表达式只留一个
seen_expr = set()
dedup = []
for c in CANDIDATES:
    norm = c.expression.replace(" ", "").lower()
    if norm not in seen_expr:
        seen_expr.add(norm)
        dedup.append(c)
CANDIDATES = dedup
print(f"候选池: {len(CANDIDATES)} 个唯一表达式")

# ============ 主流程 ============
def main():
    t_all = time.perf_counter()
    bundle = build_panel(CACHE_DIR)
    close = bundle.close[bundle.codes]
    panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
    fwd = build_fwd_returns(close, 5, open_=bundle.open_[bundle.codes], timing="next_open")

    # 构造 profile（snapshot_padded 降级披露）
    profile = "confirmation_snapshot_padded"
    cfg = config_from_profile(profile, workdir=WORKDIR,
                              holdout_start=HOLDOUT_START,
                              prescreen=PRESCREEN,
                              use_universe_mask=False,
                              protocol_tag="green_channel_search")
    cfg.holdout_min_abs_ic = HOLDOUT_MIN_ABS_IC
    orch = Orchestrator(cfg)
    proto = orch._protocol_hash
    camp = orch._campaign_id()
    print(f"protocol_hash={proto}  campaign_id={camp}")
    print(f"profile={profile}  holdout={HOLDOUT_START}")
    print(f"prescreen={PRESCREEN}  holdout_min_abs_ic={HOLDOUT_MIN_ABS_IC}")
    print()

    # 逐候选手批
    results = []
    for i, spec in enumerate(CANDIDATES):
        t0 = time.perf_counter()
        r = orch.process(spec, panel, fwd)
        elapsed = time.perf_counter() - t0
        status = r["status"]
        st = r.get("stages", {})
        stages = list(st.keys())
        # 提取关键指标
        pr = st.get("prescreen", {})
        fc = st.get("fullcheck", {})
        wf = fc.get("walk_forward", {})
        hd = st.get("holdout", {})
        line = f"[{i+1:3d}/{len(CANDIDATES)}] {spec.factor_id:20s}  {status:10s}  {elapsed:5.1f}s"
        if pr.get("passed"):
            line += f"  IC={pr.get('mean_rankic',0):.5f}  icir={pr.get('icir',0):.4f}"
        if wf:
            line += f"  wf_icir={wf.get('wf_icir',0):.3f}  wz={wf.get('worst_seg_z',0):.2f}"
        if hd.get("passed") is not None:
            line += f"  holdout: IC={hd.get('mean_ic','?'):.5f}  z={hd.get('z_hac','?'):.2f}  {'PASS' if hd.get('passed') else 'FAIL'}"
        print(line)
        results.append({"factor_id": spec.factor_id, "expression": spec.expression,
                        "status": status, "stages": stages,
                        "prescreen_passed": pr.get("passed"),
                        "prescreen_ic": pr.get("mean_rankic"),
                        "prescreen_icir": pr.get("icir"),
                        "wf_icir": wf.get("wf_icir"),
                        "worst_seg_z": wf.get("worst_seg_z"),
                        "holdout_passed": hd.get("passed"),
                        "holdout_ic": hd.get("mean_ic"),
                        "holdout_z": hd.get("z_hac"),
                        "elapsed_s": round(elapsed, 2)})

    # 总结
    print(f"\n{'='*60}")
    print(f"候选总数: {len(CANDIDATES)}")
    n_passed = sum(1 for r in results if r["status"] == "passed")
    n_holdout_pass = sum(1 for r in results if r.get("holdout_passed"))
    n_prescreen = sum(1 for r in results if r.get("prescreen_passed"))
    n_fullcheck = sum(1 for r in results if r.get("wf_icir") is not None)
    print(f"预筛通过: {n_prescreen}")
    print(f"全检通过(train): {n_fullcheck}")
    print(f"封存终审通过: {n_holdout_pass}")
    print(f"最终入池: {n_passed}")
    print(f"耗时: {time.perf_counter()-t_all:.0f}s")

    # 保存结果
    out = {"profile": profile, "protocol_hash": proto, "campaign_id": camp,
           "holdout_start": HOLDOUT_START, "prescreen": str(PRESCREEN),
           "n_candidates": len(CANDIDATES),
           "n_prescreen_pass": n_prescreen,
           "n_fullcheck_pass": n_fullcheck,
           "n_holdout_pass": n_holdout_pass,
           "n_passed": n_passed,
           "results": results}
    out_path = os.path.join(WORKDIR, "green_channel_summary.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"结果保存: {out_path}")

    # 绿色通道因子（全部闸门+holdout 通过者）
    survivors = [r for r in results if r["status"] == "passed"]
    if survivors:
        print(f"\n🎉 绿色通道因子 ({len(survivors)} 个):")
        for s in survivors:
            print(f"  {s['factor_id']}: {s['expression']}")
            print(f"    IC={s['prescreen_ic']:.5f}  ICIR={s['prescreen_icir']:.4f}")
            print(f"    wf_icir={s['wf_icir']:.3f}  worst_seg_z={s['worst_seg_z']:.2f}")
            print(f"    holdout: IC={s['holdout_ic']:.5f}  z={s['holdout_z']:.2f}  PASS")
    else:
        print(f"\n⚠️ 所有 {len(CANDIDATES)} 个候选全部死于闸门——这是纪律严格性的诚实证据。")
        print("   (零幸存 = 防过拟合正在工作)")

if __name__ == "__main__":
    main()