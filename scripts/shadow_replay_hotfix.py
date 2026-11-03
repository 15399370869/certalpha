# -*- coding: utf-8 -*-
"""漏洞审计: 影子重放窗口冷启动污染的热启动重算 (2026-09-07).

发现: shadow_holdout_replay.py 对 seal/verdict 段直接 fn(切片) → ts_*/ema 窗口
冷启动, 段头部因子值与全区间计算严重偏离。本脚本用全区间编译+分段切片重算
75 个到达影子 L5 的因子, 量化污染并给出修正后的裁决。
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

from certalpha._paths import DATA_DIR
from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.orchestrator import compile_expression, FactorSpec
from certalpha.prescreen import daily_rank_ic
from certalpha.holdout import _hac_se
from pathlib import Path

rows = [json.loads(l) for l in open("certalpha_runs/shadow_replay.jsonl", encoding="utf-8")]
l5 = [r for r in rows if r.get("shadow_l5")]
print(f"到达影子L5: {len(l5)}", flush=True)

bundle = build_panel(Path(f"{DATA_DIR}/akshare_cache/zz1000"))
panel = bundle.panel.loc[:, (slice(None), bundle.codes)]
close = bundle.close[bundle.codes]
open_ = bundle.open_[bundle.codes]
fwd = build_fwd_returns(close, 5, open_=open_, timing="next_open")

seal_idx = panel.index[(panel.index >= "2022-01-01") & (panel.index <= "2023-09-05")]
verd_idx = panel.index[panel.index >= "2023-10-01"]

out = []
for i, r in enumerate(l5):
    rec = {"expr": r["expr"], "old_l5_ic": r.get("shadow_l5_ic"),
           "old_verdict_ic": r.get("verdict_ic")}
    try:
        spec = FactorSpec("t", "x", "x", r["expr"])
        fn = compile_expression(spec, panel)
        f = fn(panel)  # 全区间一次: 窗口连续, 无冷启动
        f_seal = f.loc[f.index.intersection(seal_idx)]
        f_v = f.loc[f.index.intersection(verd_idx)]
        ics = daily_rank_ic(f_seal, fwd.loc[f_seal.index]).dropna()
        icsv = daily_rank_ic(f_v, fwd.loc[f_v.index]).dropna()
        se = _hac_se(ics)
        z = float(ics.mean() / se) if (se and not np.isnan(se) and se > 0) else 0.0
        sev = _hac_se(icsv)
        zv = float(icsv.mean() / sev) if (sev and not np.isnan(sev) and sev > 0) else 0.0
        rec["hot_l5_ic"] = round(float(ics.mean()), 5)
        rec["hot_l5_z"] = round(z, 3)
        rec["hot_verdict_ic"] = round(float(icsv.mean()), 5)
        rec["hot_verdict_z"] = round(zv, 3)
        rec["hot_l5_pass"] = bool(abs(ics.mean()) >= 0.005 and abs(z) >= 2.0
                                  and ics.mean() > 0)
        rec["hot_verdict_pass"] = bool(abs(icsv.mean()) >= 0.005 and abs(zv) >= 2.0
                                       and icsv.mean() > 0)
        # 训练段同样热启动重判 L1? 训练段在原始重放里也是切片(2022 起 2021-12 截断)
        # 训练段切片的冷启动影响: 因子窗口 ≤60 日 → 2015 年头两个月冷启动, 对 7 年 L1 影响可忽略
    except Exception as e:  # noqa: BLE001
        rec["err"] = str(e)[:100]
    out.append(rec)
    if (i + 1) % 25 == 0:
        print(f"{i+1}/{len(l5)}", flush=True)

with open("certalpha_runs/shadow_replay_hotfix.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)

ok = [r for r in out if r.get("hot_l5_pass") is not None]
n_hot_pass = sum(1 for r in ok if r["hot_l5_pass"])
n_hot_vp = sum(1 for r in ok if r.get("hot_verdict_pass"))
both = sum(1 for r in ok if r["hot_l5_pass"] and r.get("hot_verdict_pass"))
l5p_hot_then_fail = sum(1 for r in ok if r["hot_l5_pass"] and not r.get("hot_verdict_pass"))
d_ic = [abs(r["old_l5_ic"]) - abs(r["hot_l5_ic"]) for r in ok
        if r.get("old_l5_ic") is not None]
summary = {
    "n_checked": len(ok),
    "hot_l5_pass": n_hot_pass,
    "hot_verdict_pass": n_hot_vp,
    "hot_both_pass": both,
    "hot_l5_pass_but_verdict_fail": l5p_hot_then_fail,
    "abs_ic_shift_median": round(float(np.median(d_ic)), 5) if d_ic else None,
    "abs_ic_shift_max": round(float(max(d_ic)), 5) if d_ic else None,
}
print(json.dumps(summary, ensure_ascii=False, indent=1))
Path("certalpha_runs/shadow_replay_hotfix_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
