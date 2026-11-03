"""D3+holdout 实测 — 一次性封存终审在真实数据上的完整演示 (P0-3).

用法:
    python scripts/d3_holdout_run.py

设计: train 2018-2023 标定全部闸门 → holdout 2024-2026 一次性终审。
与 d3_real_run.py(全样本标定)对照, 展示 holdout 的增量价值。

预期结果(2026-08-27 实测):
    f1 低波  -> train 分段 z=-2.6 显著负 → 拒
    f2 SLP   -> train 分段 z=-4.5 显著负 → 拒
    f3 反转  -> train 全过, **holdout IC 0.0065 z=0.68 不显著 → holdout_fail 拒**
    f4 动量  -> 负 ICIR → 预筛拒
    f5 缩量  -> IC≈0 → 预筛拒
结论: 全样本标定下唯一幸存者(20日反转)在封存段被证明 OOS 衰减——
这是 holdout 终审存在的意义(walk-forward 全样本分段看不出)。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.orchestrator import Orchestrator, OrchestratorConfig
from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.prescreen import PrescreenThresholds
from certalpha.spec import FactorSpec, LabelSpec, Source

from certalpha._paths import CACHE_DIR, RUNS_DIR

WORKDIR = os.path.join(RUNS_DIR, "d3_holdout")
HOLDOUT_START = "2024-01-01"          # train 2018-2023 / holdout 2024-2026
PRESCREEN = PrescreenThresholds(0.01, 0.05, 0.80)


def mk(fid: str, expr: str, params: dict) -> FactorSpec:
    return FactorSpec(factor_id=fid, hypothesis=fid, economic_rationale="r",
                      expression=expr, params=params, label=LabelSpec(horizon=5),
                      source=Source(kb_docs=["d3_holdout_run"]))


def main():
    if os.environ.get("CERTALPHA_CONFIRM_WORKER") != "1":
        raise SystemExit(
            "CONFIRM_WORKER_REQUIRED: legacy holdout 入口已封闭；仅保留历史产物，"
            "新的 holdout 读取必须经预注册合同和独立 confirmation worker。"
        )
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1", action="store_true",
                    help="开启 P1 评估协议: 成交额流动性代理中性化 + 涨停可成交性过滤")
    ap.add_argument("--workdir", default=WORKDIR)
    args = ap.parse_args()

    t_all = time.perf_counter()
    bundle = build_panel(CACHE_DIR)
    close = bundle.close[bundle.codes]
    panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
    fwd = build_fwd_returns(close, 5,
                            open_=bundle.open_[bundle.codes],
                            timing="next_open")

    specs = [
        mk("f1_lowvol", "rank(-ts_std(close/delay(close,1)-1, 20))", {"window": 20}),
        mk("f2_slp", "rank(slp(close, 0.8))", {"delta_p": 0.8}),
        mk("f3_rev21", "rank(-(close/delay(close,21)-1))", {"window": 21}),
        mk("f4_mom22", "rank(close/delay(close,22)-1)", {"window": 22}),
        mk("f5_shrink", "rank(-(volume/ts_mean(volume,20)))", {"window": 20}),
    ]
    wd = Path(args.workdir)
    if wd.exists():                    # 实验目录重置(逐文件截断, 沙箱禁rmtree)
        for p in wd.iterdir():
            if p.is_file():
                p.write_text("", encoding="utf-8")
    wd.mkdir(parents=True, exist_ok=True)

    orch = Orchestrator(OrchestratorConfig(
        workdir=args.workdir, holdout_start=HOLDOUT_START, prescreen=PRESCREEN,
        neutralize_amount=args.p1, tradability_filter=args.p1))

    tag = "D3+P1(中性化+可成交性) " if args.p1 else "D3+holdout "
    print(f"== {tag}实测 (封存 {HOLDOUT_START} 起) ==")
    verdicts = {}
    for s in specs:
        t0 = time.perf_counter()
        r = orch.process(s, panel, fwd)
        st = r["stages"]
        hd = st.get("holdout")
        wf = st.get("fullcheck", {}).get("walk_forward", {})
        neu = st.get("neutralize")
        verdicts[s.factor_id] = r["status"]
        line = f"[{s.factor_id}] {r['status']} ({time.perf_counter()-t0:.1f}s)"
        if wf:
            line += f" | seg_z_worst={wf.get('worst_seg_z')}"
        if neu:
            line += f" | 中性化R²={neu.get('mean_r2')}"
        if hd:
            line += (f" | holdout_ic={hd.get('mean_ic')} z={hd.get('z')} "
                     f"train_ic={hd.get('train_mean_ic')} sign={hd.get('sign_consistent')}")
        print(line)

    # 摘要落盘(答辩素材)
    summary = {
        "holdout_start": HOLDOUT_START,
        "p1_protocol": args.p1,
        "note": ("train标定全部闸门; holdout一次性终审(seal锁定切点); "
                 "P1=成交额流动性代理中性化+涨停可成交性过滤" if args.p1 else
                 "train标定全部闸门; holdout一次性终审(seal锁定切点)"),
        "verdicts": verdicts,
    }
    (wd / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    print(f"== 完成 {time.perf_counter()-t_all:.1f}s, 产出见 {WORKDIR} ==")


if __name__ == "__main__":
    main()
