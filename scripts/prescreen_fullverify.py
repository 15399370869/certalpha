# -*- coding: utf-8 -*-
"""全量二次验证: 对 mine1000 全部 4241 个快速拒绝候选跑官方 prescreen.

抽样审计(160个)假阴性率 0%; 本脚本做穷举复核, 输出精确假阴性率。
断点续跑: 进度逐条写 ps_fullverify.jsonl, 重跑自动跳过已验证 expr。
"""
import sys, json, time
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from pathlib import Path

from certalpha._paths import DATA_DIR
from certalpha.panel_loader import build_panel, build_fwd_returns
from certalpha.prescreen import prescreen, PrescreenThresholds
from certalpha.orchestrator import compile_expression, FactorSpec

OUT = Path("certalpha_runs/ps_fullverify.jsonl")

rows = []
for line in open("certalpha_runs/mine1000_zz1000.jsonl", encoding="utf-8"):
    try:
        r = json.loads(line)
    except Exception:
        continue
    if r.get("expr") and r.get("status") == "reject":
        rows.append(r)
print(f"快速拒绝候选: {len(rows)}", flush=True)

done = set()
if OUT.exists():
    for line in open(OUT, encoding="utf-8"):
        try:
            done.add(json.loads(line)["expr"])
        except Exception:
            pass
print(f"已验证: {len(done)}", flush=True)

bundle = build_panel(Path(f"{DATA_DIR}/akshare_cache/zz1000"))
close = bundle.close[bundle.codes]
open_ = bundle.open_[bundle.codes]
fwd = build_fwd_returns(close, 5, open_=open_, timing="next_open")
panel = bundle.panel.loc[:, (slice(None), bundle.codes)]

th = PrescreenThresholds()
t0 = time.time()
n_pass = 0
with open(OUT, "a", encoding="utf-8") as fh:
    for i, r in enumerate(rows):
        expr = r["expr"]
        if expr in done:
            continue
        rec = {"expr": expr, "fam": r.get("fam"), "fast_icir": r.get("icir")}
        try:
            spec = FactorSpec("fv", "x", "x", expr)
            fn = compile_expression(spec, panel)
            pr = prescreen(fn, panel, fwd, thresholds=th, info_metrics=False)
            rec.update(official_pass=bool(pr.passed), ic=round(pr.mean_rankic, 4),
                       icir=round(pr.icir, 4), cov=round(pr.coverage, 3))
            if pr.passed:
                n_pass += 1
        except Exception as e:
            rec.update(official_pass=False, error=str(e)[:80])
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        if (i + 1) % 200 == 0:
            el = time.time() - t0
            print(f"[{i+1}/{len(rows)}] 官方过闸 {n_pass} | {el:.0f}s "
                  f"ETA {el/(i+1)*(len(rows)-i-1):.0f}s", flush=True)

# 汇总
total = verified = passed = 0
for line in open(OUT, encoding="utf-8"):
    try:
        d = json.loads(line)
    except Exception:
        continue
    total += 1
    if "official_pass" in d:
        verified += 1
        if d["official_pass"]:
            passed += 1
print(f"\n全量二次验证: {verified} 个官方复核, 过闸 {passed} "
      f"(假阴性率 {passed/max(verified,1):.2%})")
