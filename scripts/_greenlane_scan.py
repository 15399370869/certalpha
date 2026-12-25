"""系统搜索绿色通道因子：在确认 profile 下批量扫候选，不降闸门。
用法:  .venv/Scripts/python scripts/_greenlane_scan.py
产出:  certalpha_runs/d3_greenlane/ 含 summary.json + 各因子完整记录
"""
from __future__ import annotations
import json, os, sys, time, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.orchestrator import Orchestrator, config_from_profile
from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.prescreen import PrescreenThresholds
from certalpha.spec import FactorSpec, LabelSpec, Source
from certalpha._paths import CACHE_DIR, RUNS_DIR

WORKDIR = os.path.join(RUNS_DIR, "d3_greenlane_2015")
HOLDOUT_START = "2024-01-01"
PRESCREEN = PrescreenThresholds(0.01, 0.05, 0.80)  # 同 d3_confirmation

def mk(fid: str, expr: str, family: str) -> FactorSpec:
    return FactorSpec(factor_id=fid, hypothesis=fid, economic_rationale=family,
                      expression=expr, params={"family": family},
                      label=LabelSpec(horizon=5),
                      source=Source(kb_docs=["greenlane_scan"]))

# ── 候选生成器 ──────────────────────────────────────────────────
# 算子白名单: rank/delay/ts_mean/ts_std/ts_delta/corr/slp/abs/ts_sum/
# ts_max/ts_min/ts_quantile/ts_count/ema/sign/ts_rank/idx_max/idx_min/resi/rsquare/wma
# 变量: close/volume/high/low/open/amount

def gen_candidates() -> list[tuple[str, str, str]]:
    """返回 [(fid, expression, family)]"""
    c = []
    fid = 0
    def _add(expr, family):
        nonlocal fid; fid += 1
        c.append((f"gl_{fid:04d}", expr, family))

    # 1) 反转族 (rank 化)
    for k in [5, 10, 15, 21, 30, 60]:
        _add(f"rank(-close/delay(close,{k})+1)", "rev")
        # 反转×波动率调整
        _add(f"rank(-(close/delay(close,{k})-1)/ts_std(close/delay(close,1)-1,20))", "rev_voladj")

    # 2) 动量族
    for k in [5, 10, 15, 21, 30, 60, 120]:
        _add(f"rank(close/delay(close,{k})-1)", "mom")

    # 3) 波动率族
    for k in [5, 10, 20]:
        _add(f"rank(-ts_std(close/delay(close,1)-1,{k}))", "vol")
        _add(f"rank(ts_std(close/delay(close,1)-1,{k}))", "vol_pos")

    # 4) 量比族 (缩量/放量)
    for k in [5, 10, 20]:
        _add(f"rank(-volume/ts_mean(volume,{k}))", "shrink")
        _add(f"rank(volume/ts_mean(volume,{k}))", "expand")

    # 5) 成交量变化
    for k in [5, 10, 20]:
        _add(f"rank(ts_delta(volume,{k}))", "vol_delta")
        _add(f"rank(-ts_delta(volume,{k}))", "vol_delta_neg")

    # 6) 价格位置 (close relative to range)
    for k in [10, 20, 60]:
        _add(f"rank((close-ts_min(close,{k}))/(ts_max(close,{k})-ts_min(close,{k})+0.01))", "pos_range")

    # 7) 量价背离 (corr 族)
    for k in [5, 10, 20]:
        _add(f"corr(rank(ts_delta(close,{k})),rank(volume),{k})", "corr_cv")
        _add(f"corr(rank(ts_delta(close,{k})),rank(ts_delta(volume,{k})),{k})", "corr_ccv")

    # 8) 复合反转×量
    for k in [5, 10, 21]:
        _add(f"rank(-rank(close/delay(close,{k})-1)*rank(volume/ts_mean(volume,{k})))", "rev_vol")

    # 9) ema 族
    for k in [5, 10, 20]:
        _add(f"rank(close-ema(close,{k}))", "ema_dev")
        _add(f"rank(ema(close,{k})-close)", "ema_dev_neg")

    # 10) slp 族
    for p in [0.5, 0.8, 2.0]:
        _add(f"rank(slp(close,{p}))", "slp")

    # 11) 波动率调整反转 (rank-ret / ts_std)
    for k in [5, 10, 21]:
        _add(f"rank(-(close/delay(close,{k})-1)/ts_std(close/delay(close,{k})-1,{k}))", "rev_volpure")

    # 12) ts_sum 族 (累积反转)
    for k in [5, 10, 20]:
        _add(f"rank(ts_sum(close/delay(close,1)-1,{k}))", "sum_ret")

    # 13) idx_max/idx_min (最近高点位置)
    for k in [10, 20, 60]:
        _add(f"rank(idx_max(close,{k}))", "idx_max")

    # 14) 量价配合 (open 族)
    for k in [5, 10, 20]:
        _add(f"rank(-(close-open)/open*rank(volume/ts_mean(volume,{k})))", "open_vol")

    # 15) 多周期复合
    _add("rank(-(close/delay(close,5)-1)-(close/delay(close,21)-1))", "rev_multi")

    # 16) 纯基本宽基
    for k in [5, 10, 20]:
        _add(f"rank(ts_delta(close,{k}))", "close_delta")
        _add(f"rank(-ts_delta(close,{k}))", "close_delta_neg")

    # 17) ts_rank 族 (截面内时间序列秩)
    for k in [10, 20, 60]:
        _add(f"rank(ts_rank(close/delay(close,1)-1,{k}))", "tsrank_ret")

    # 18) abs 族
    for k in [5, 10, 20]:
        _add(f"rank(-abs(close/delay(close,{k})-1))", "abs_ret_neg")

    return c

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default=WORKDIR)
    ap.add_argument("--cache", default="", help="数据缓存目录 (默认 _paths.CACHE_DIR)")
    ap.add_argument("--max-candidates", type=int, default=200)
    args = ap.parse_args()

    # 数据源：默认 CACHE_DIR（exp_data 快照），传 --cache 则覆盖
    data_dir = args.cache or CACHE_DIR
    print(f"数据源: {data_dir}")

    t_all = time.perf_counter()
    bundle = build_panel(data_dir)
    close = bundle.close[bundle.codes]
    panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
    fwd = build_fwd_returns(close, 5, open_=bundle.open_[bundle.codes], timing="next_open")

    profile = "confirmation_snapshot_padded"
    cfg = config_from_profile(profile, workdir=args.workdir,
                              holdout_start=HOLDOUT_START, prescreen=PRESCREEN)
    cfg.protocol_tag = profile
    orch = Orchestrator(cfg)

    candidates = gen_candidates()
    print(f"候选池: {len(candidates)} 个")
    if args.max_candidates < len(candidates):
        candidates = candidates[:args.max_candidates]

    results = []
    total = len(candidates)

    for i, (fid, expr, fam) in enumerate(candidates):
        t0 = time.perf_counter()
        spec = mk(fid, expr, fam)
        try:
            r = orch.process(spec, panel, fwd)
            elapsed = time.perf_counter() - t0
            st = r.get("stages", {})
            status = r["status"]
            ps = st.get("prescreen", {})
            fc = st.get("fullcheck", {})
            wf = fc.get("walk_forward", {})
            hd = st.get("holdout", {})

            entry = {
                "fid": fid, "expr": expr, "family": fam,
                "status": status, "elapsed": round(elapsed, 2),
                "prescreen_passed": ps.get("passed"),
                "prescreen_ic": ps.get("mean_rankic"),
                "prescreen_icir": ps.get("icir"),
                "wf_seg_z_worst": wf.get("worst_seg_z"),
                "dsr_ok": fc.get("dsr", {}).get("dsr_ok"),
                "dsr_prob": fc.get("dsr", {}).get("probability"),
                "holdout_passed": hd.get("passed"),
                "holdout_ic": hd.get("mean_ic"),
                "holdout_z": hd.get("z_hac"),
                "holdout_train_ic": hd.get("train_mean_ic"),
                "holdout_sign": hd.get("sign_consistent"),
            }
            results.append(entry)

            # 实时打印
            tag = ""
            if hd and hd.get("passed"):
                tag = " ✅ HOLDOUT PASS"
            elif status == "passed":
                tag = " ✓ train pass"
            print(f"[{i+1}/{total}] {fid} {fam:12s} {status:12s} "
                  f"IC={ps.get('mean_rankic','?'):>8} "
                  f"holdout_z={hd.get('z_hac','?'):>6} {tag}  ({elapsed:.1f}s)")

        except Exception as e:
            elapsed = time.perf_counter() - t0
            results.append({"fid": fid, "expr": expr, "family": fam,
                            "status": "error", "error": str(e)[:200],
                            "elapsed": round(elapsed, 2)})
            print(f"[{i+1}/{total}] {fid} {fam:12s} ERROR {e!s:.80s}")

    # 汇总
    summary = {
        "total_candidates": total,
        "prescreen_passed": sum(1 for r in results if r.get("prescreen_passed")),
        "train_passed": sum(1 for r in results if r.get("status") == "passed"),
        "holdout_passed": sum(1 for r in results if r.get("holdout_passed")),
        "elapsed_total": round(time.perf_counter() - t_all, 1),
        "profile": profile,
        "holdout_start": HOLDOUT_START,
        "prescreen_thresholds": {"min_abs_rankic": 0.01, "min_icir": 0.05, "min_coverage": 0.80},
        "candidates": results,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    wd = Path(args.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "greenlane_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    # 打印幸存者
    survivors = [r for r in results if r.get("holdout_passed")]
    print(f"\n====== 结果 ======")
    print(f"总候选: {total}")
    print(f"预筛通过: {summary['prescreen_passed']}")
    print(f"train 全通过: {summary['train_passed']}")
    print(f"holdout 通过: {summary['holdout_passed']}")
    if survivors:
        print(f"\n✅ 绿色通道因子 ({len(survivors)} 个):")
        for s in survivors:
            print(f"  {s['fid']}: {s['expr']}")
            print(f"    holdout_ic={s['holdout_ic']}, z={s['holdout_z']}, "
                  f"train_ic={s['holdout_train_ic']}, sign={s['holdout_sign']}")
    else:
        print("\n无候选通过 holdout — 闸门正按设计工作（零幸存 = 纪律严格性实证）")
    print(f"耗时: {summary['elapsed_total']}s")
    print(f"详情: {args.workdir}/greenlane_summary.json")

if __name__ == "__main__":
    main()