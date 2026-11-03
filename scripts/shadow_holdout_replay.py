# -*- coding: utf-8 -*-
"""方案1: 嵌套影子封存段重放 —— 估算第五层闸门的经验错杀率/漏放率先验.

嵌套协议(避免"用训练过的数据测自己"的污染):
  影子训练段   2015-01 ~ 2021-12  : 影子第一层 prescreen 只用这段
  影子封存段   2022-01 ~ 2023-09  : 扮演"第五层", 只过一次 holdout 闸门
  事后裁决段   2023-10 ~ 2026-09  : 影子实验从未触碰, 用作 ground-truth 代理

错杀定义: 影子第五层拒绝, 但裁决段 IC 仍显著同号 → 冤枉
漏放定义: 影子第五层通过, 但裁决段 IC 近零/反号 → 放进来的鬼
两侧错误率 = 真实第五层闸门在类似环境下的先验参考。

已知局限(如实披露): 因子表达式由 LLM 基于全历史生成, 表达式层面无法
完全隔离 2022+ 信息; 本重放估计的是"验证层无泄漏"条件下的闸门错误率。

断点续跑: 逐条写 certalpha_runs/shadow_replay.jsonl, 重跑跳过已验证 expr。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

from certalpha._paths import DATA_DIR
from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.prescreen import prescreen, PrescreenThresholds
from certalpha.orchestrator import compile_expression, FactorSpec
from certalpha.holdout import holdout_ic_check

OUT = Path("certalpha_runs/shadow_replay.jsonl")
SHADOW_TRAIN_END = pd.Timestamp("2021-12-31")
SHADOW_SEAL_START = pd.Timestamp("2022-01-01")
SHADOW_SEAL_END = pd.Timestamp("2023-09-05")   # 真实确认段起点前
VERDICT_START = pd.Timestamp("2023-10-01")     # 留1个月缓冲防标签重叠

# 1) 候选 = mine1000 全量 + R24 全量 (expr 去重)
exprs = {}
for f in ("certalpha_runs/mine1000_zz1000.jsonl", "certalpha_runs/mine_r24_zz1000.jsonl"):
    for line in open(f, encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        e = r.get("expr")
        if e and e not in exprs:
            exprs[e] = r.get("fam", "?")
print(f"候选表达式(去重): {len(exprs)}", flush=True)

done = set()
if OUT.exists():
    for line in open(OUT, encoding="utf-8"):
        try:
            done.add(json.loads(line)["expr"])
        except Exception:
            pass
print(f"已完成: {len(done)}", flush=True)

# 2) 面板与三段切片
bundle = build_panel(Path(f"{DATA_DIR}/akshare_cache/zz1000"))
# 重放宇宙 = 长历史子集(起始≤2018-01, 影子训练段才有足够截面); 如实披露:
# 268票 vs 官方挖掘段430票 —— 闸门错误率的方向性先验, 非精确复算
starts = bundle.close.apply(lambda s: s.first_valid_index())
long_codes = list(starts.index[starts <= pd.Timestamp("2018-01-01")])
close = bundle.close[long_codes]
open_ = bundle.open_[long_codes]
fwd = build_fwd_returns(close, 5, open_=open_, timing="next_open")
panel = bundle.panel.loc[:, (slice(None), long_codes)]
print(f"重放宇宙: {len(long_codes)} 票(长历史子集)", flush=True)

th = PrescreenThresholds()


def _clip_window(expr_fn, panel, fwd):
    """复刻官方 _clip_factor_window: 把面板裁到因子首个有效日之后."""
    f = expr_fn(panel)
    ratio = f.notna().mean(axis=1)
    valid = ratio.index[ratio >= 0.5]
    if len(valid) == 0:
        return None, None
    w0 = valid[0]
    return panel.loc[panel.index >= w0], fwd.loc[fwd.index >= w0]


t0 = time.time()
n_done = 0
with open(OUT, "a", encoding="utf-8") as fh:
    for i, (expr, fam) in enumerate(exprs.items()):
        if expr in done:
            continue
        rec = {"expr": expr, "fam": fam}
        try:
            spec = FactorSpec("sr", "x", "x", expr)
            fn = compile_expression(spec, panel)
            # 先按因子有效窗裁剪全面板, 再切三段
            p_clip, f_clip = _clip_window(fn, panel, fwd)
            if p_clip is None:
                raise ValueError("因子全NaN")
            # 热启动修正(2026-09-07 审计): 因子矩阵必须全区间一次算出再按段切片,
            # 直接 fn(段切片) 会让 ts_*/ema 窗口冷启动, 段头部因子值失真(实测
            # max diff 达 351), 污染影子 L5 与裁决段 IC。
            f_all = fn(p_clip)
            cidx = f_all.index
            # 标签隔离修正: 影子训练段末尾 horizon+purge 天的前向标签会消费
            # 影子封存段价格 → 从训练评估中剔除(与官方 embargo 纪律一致)
            tr_m = cidx <= (SHADOW_TRAIN_END - pd.Timedelta(days=30))
            se_m = (cidx >= SHADOW_SEAL_START) & (cidx <= SHADOW_SEAL_END)
            vd_m = cidx >= VERDICT_START
            f_tr = f_all.loc[tr_m]
            fwd_tr = f_clip.loc[f_tr.index]
            if len(f_tr) < 250:  # 影子训练段太短(<1年) → 该因子不可重放
                raise ValueError(f"影子训练段过短({len(f_tr)}日)")
            # 影子第一层: 只用 ≤2021-12(embargo 后)
            pr = prescreen(lambda p: f_tr, f_tr, fwd_tr, thresholds=th, info_metrics=False)
            rec["shadow_l1"] = bool(pr.passed)
            rec["shadow_l1_ic"] = round(pr.mean_rankic, 4)
            if pr.passed:
                f_seal = f_all.loc[se_m]
                hd = holdout_ic_check(f_seal, f_clip.loc[f_seal.index], min_abs_ic=0.005)
                rec["shadow_l5"] = hd.get("status")
                rec["shadow_l5_ic"] = hd.get("mean_ic")
                rec["shadow_l5_z"] = hd.get("z_hac")
                # 事后裁决: 影子实验从未触碰的 2023-10+ 段
                f_v = f_all.loc[vd_m]
                vd = holdout_ic_check(f_v, f_clip.loc[f_v.index], min_abs_ic=0.005)
                rec["verdict_status"] = vd.get("status")
                rec["verdict_ic"] = vd.get("mean_ic")
                rec["verdict_z"] = vd.get("z_hac")
                s5, sv = rec["shadow_l5"], rec["verdict_status"]
                # 2026-09-07 口径修正: 严格错杀 = 影子 L5 判 fail(处决) + 裁决段 pass;
                # watch 是"暂不处决"的三级判定, watch→pass 记为 correct_watch_rescued(净挽回),
                # 不再与 fail 混计为 false_kill(避免低估三级判定价值、高估错杀率)
                if s5 == "fail" and sv == "pass":
                    rec["error"] = "false_kill"      # 影子处决了, 裁决段证明有效
                elif s5 == "watch" and sv == "pass":
                    rec["error"] = "watch_rescued"   # 影子观察未处决, 裁决段救回 = 三级判定净挽回
                elif s5 == "pass" and sv in ("fail", "watch"):
                    rec["error"] = "false_release"   # 影子放了, 裁决段证明无效
                elif s5 == "pass" and sv == "pass":
                    rec["error"] = "correct_pass"
                elif s5 in ("fail", "watch") and sv in ("fail", "watch"):
                    rec["error"] = "correct_reject"
                else:
                    rec["error"] = "inconclusive"
            else:
                rec["error"] = "stopped_at_l1"
        except Exception as e:  # noqa: BLE001
            rec["error"] = "compile_fail"
            rec["detail"] = str(e)[:120]
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        n_done += 1
        if n_done % 100 == 0:
            el = time.time() - t0
            eta = el / n_done * (len(exprs) - len(done) - n_done)
            print(f"[{el:.0f}s] {n_done} done, ETA {eta:.0f}s", flush=True)

# 3) 汇总
rows = [json.loads(l) for l in open(OUT, encoding="utf-8") if l.strip()]
from collections import Counter
cnt = Counter(r.get("error") for r in rows)
n_l1 = cnt.get("stopped_at_l1", 0)
n_reach = len(rows) - n_l1 - cnt.get("compile_fail", 0)
fk = cnt.get("false_kill", 0)
fr = cnt.get("false_release", 0)
cp = cnt.get("correct_pass", 0)
cr = cnt.get("correct_reject", 0)
n_dec = fk + fr + cp + cr
summary = {
    "total": len(rows), "shadow_l1_reject": n_l1,
    "reached_shadow_l5": n_reach,
    "false_kill": fk, "false_release": fr,
    "correct_pass": cp, "correct_reject": cr,
    "watch_rescued": cnt.get("watch_rescued", 0),
    "false_kill_rate_of_decided": round(fk / n_dec, 4) if n_dec else None,
    "false_release_rate_of_decided": round(fr / n_dec, 4) if n_dec else None,
    "watch_detail": {
        "shadow_watch_total": sum(1 for r in rows if r.get("shadow_l5") == "watch"),
        "watch_rescued_by_verdict": sum(1 for r in rows
                                        if r.get("shadow_l5") == "watch"
                                        and r.get("verdict_status") == "pass"),
    },
    "note": ("错杀率/漏放率是第五层闸门在类似市场环境下的经验先验; "
             "watch 被裁决段救回的比例 = 三级判定相对二值判定的净挽回"),
}
Path("certalpha_runs/shadow_replay_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
