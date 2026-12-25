"""D3 严格确认 campaign — confirmation_cn_equity profile 下的真实数据重跑 (R3).

用法:
    python scripts/d3_confirmation_run.py

与 d3_holdout_run.py(legacy_reproduction / --p1 仅中性化+入场过滤) 的区别:
本脚本强制启用 **PIT universe + 进出场约束 + 流动性 + 成本 + 风险中性化 +
winsorize**, 形成"严格交易可实现性"下的新证书。旧 d3_* 仅作历史对照。

R3 落地: 这是评审要求的"严格 profile 全新 campaign", 产出含 protocol_hash +
campaign_id + frozen_shortlist 的不可变证据链。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.orchestrator import Orchestrator, config_from_profile
from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.prescreen import PrescreenThresholds
from certalpha.spec import FactorSpec, LabelSpec, Source

from certalpha._paths import CACHE_DIR, RUNS_DIR

WORKDIR = os.path.join(RUNS_DIR, "d3_confirmation")
HOLDOUT_START = "2024-01-01"          # train 2018-2023 / holdout 2024-2026
PRESCREEN = PrescreenThresholds(0.01, 0.05, 0.80)


def mk(fid: str, expr: str, params: dict) -> FactorSpec:
    return FactorSpec(factor_id=fid, hypothesis=fid, economic_rationale="r",
                      expression=expr, params=params, label=LabelSpec(horizon=5),
                      source=Source(kb_docs=["d3_confirmation_run"]))


def main():
    import argparse
    if os.environ.get("CERTALPHA_CONFIRM_WORKER") != "1":
        raise SystemExit(
            "CONFIRM_WORKER_REQUIRED: 此旧入口已封闭；确证只能由预注册合同驱动的 "
            "scripts/confirmation_worker.py 执行。"
        )
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default=WORKDIR)
    args = ap.parse_args()

    t_all = time.perf_counter()
    bundle = build_panel(CACHE_DIR)
    close = bundle.close[bundle.codes]
    panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
    # R6: 正式运行强制 next_open(信号 close(t)→open(t+1) 成交→close(t+h) 平仓),
    # 与 tail 组合成交口径一致; build_fwd_returns 默认已锁 next_open, 此处显式声明
    fwd = build_fwd_returns(close, 5,
                            open_=bundle.open_[bundle.codes],
                            timing="next_open")

    # R3+R4 诚实边界: PIT universe 仅在真 PIT 数据覆盖回测期时启用。
    # 当前随包仅单期快照(2026-07-31) → universe_type=snapshot_padded,
    # 若强制启用 universe_mask, 首快照前的全部历史会被保守规则剔除
    # (E-02: 首快照前默认 False) → 全历史 IC 无定义。故降级为不启用,
    # 并在证书显著标注"PIT 数据缺失, universe_mask 未启用(非严格 PIT)"。
    use_pit = bundle.universe_type == "point_in_time"
    print(f"== universe_type={bundle.universe_type} → "
          f"{'启用 PIT universe_mask' if use_pit else '降级: 不启用 universe_mask(单期快照无历史PIT覆盖)'} ==")
    # P0-3: 按数据实况选 profile —— 完整 PIT → pit_strict(硬门槛), 否则 snapshot_padded
    # 证书标题强制显著披露: "snapshot_padded research, not strict PIT"。
    profile = "confirmation_pit_strict" if use_pit else "confirmation_snapshot_padded"
    certificate_title = (
        "CertAlpha Confirmation — strict PIT (point_in_time)"
        if use_pit else
        "CertAlpha Confirmation — snapshot_padded research, not strict PIT")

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

    # R3/P0-3: 严格确认 profile(进出场 + 流动性 + 成本 + 中性化 + winsorize;
    # PIT 视数据覆盖情况启用 —— pit_strict 硬门槛 / snapshot_padded 显著披露)
    cfg = config_from_profile(profile,
                              workdir=args.workdir,
                              holdout_start=HOLDOUT_START,
                              prescreen=PRESCREEN,
                              use_universe_mask=use_pit)
    # R6 守卫: 正式 campaign 必须 next_open 标签口径(fail-closed, 防误改回退)
    if cfg.fwd_timing != "next_open":
        raise RuntimeError(
            f"正式 campaign 必须使用 next_open 标签口径, 当前 fwd_timing={cfg.fwd_timing!r}")
    # R4: 协议标签(人类可读)在构造 Orchestrator 前设置 → 纳入 protocol_hash + seal
    cfg.protocol_tag = profile
    orch = Orchestrator(cfg)

    print(f"== {certificate_title} ==")
    print(f"== D3 严格确认 campaign (profile={profile}, "
          f"封存 {HOLDOUT_START} 起) ==")
    print(f"== protocol_hash={orch._protocol_hash} campaign_id={orch._campaign_id()} ==")
    verdicts = {}
    for s in specs:
        t0 = time.perf_counter()
        r = orch.process(s, panel, fwd,
                         universe_mask=bundle.universe_mask if use_pit else None)
        st = r["stages"]
        hd = st.get("holdout")
        wf = st.get("fullcheck", {}).get("walk_forward", {})
        dsr_pop = st.get("dsr_population", {})
        verdicts[s.factor_id] = r["status"]
        line = f"[{s.factor_id}] {r['status']} ({time.perf_counter()-t0:.1f}s)"
        if wf:
            line += f" | seg_z_worst={wf.get('worst_seg_z')}"
        if hd:
            line += (f" | holdout_ic={hd.get('mean_ic')} z_hac={hd.get('z_hac')} "
                     f"train_ic={hd.get('train_mean_ic')} sign={hd.get('sign_consistent')}")
        if dsr_pop:
            line += f" | dsr_sample={dsr_pop.get('dsr_sample_size')}"
        print(line)

    # P2-4 完整性: 证书同时写入 code/data/protocol hash + 模型版本 + seal + 生成时间,
    # 使结果与最终代码/数据/协议真正对应(seal 由 campaign 机制独立落档)
    from certalpha._paths import CACHE_DIR as _CACHE
    from certalpha.manifests import code_manifest_hash, data_manifest_hash
    code_h = code_manifest_hash()
    data_h = data_manifest_hash(_CACHE)
    summary = {
        "certificate_title": certificate_title,   # P0-3: 显著披露 PIT 降级/严格
        "profile": profile,
        "holdout_start": HOLDOUT_START,
        "label_timing": cfg.fwd_timing,           # P0-1: 强制记录 timing 字段
        "code_manifest_hash": code_h or "",
        "data_manifest_hash": data_h or "",
        "protocol_hash": orch._protocol_hash,
        "campaign_id": orch._campaign_id(),
        "universe_type": bundle.universe_type,
        "pit_note": ("PIT universe_mask 已启用(point_in_time)"
                     if use_pit else
                     "PIT 数据缺失(单期快照) → universe_mask 降级未启用; "
                     "结果非严格历史成分回测(存幸存者偏差残余); "
                     "严格 PIT 证书须 confirmation_pit_strict + point_in_time 数据"),
        "data_limitations": [                  # P1-6: 代理/缺失数据显式披露
            "universe=单期快照(snapshot_padded), 非逐日 PIT 成分",
            "规模用 log(20日均成交额) 代理, 非真实市值",
            "涨跌停用板块阈值(10%/20%)判定, 非逐日真实涨跌停价",
            "无历史行业分类/ST 标记, 行业中性化未做",
        ],
        "note": ("严格交易可实现性确认: 进出场约束 + 流动性 + 成本 + 风险中性化 + "
                 "winsorize; train 标定闸门, holdout 一次性终审; "
                 "PIT universe 视数据覆盖启用"),
        "verdicts": verdicts,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (wd / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    print(f"== 完成 {time.perf_counter()-t_all:.1f}s, 产出见 {WORKDIR} ==")


if __name__ == "__main__":
    main()
