# -*- coding: utf-8 -*-
"""提取 8 张实证图所需数据, 写入 certalpha_runs/ppt_fig_data.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
out = {}

# 1) 入池证书: group_means / monotonicity / halflife / autocorr / ic_decay
for rid in ("ws_20260905_152910_1a0022", "ws_20260905_133856_516f5b"):
    p = Path(f"certalpha_runs/workspace/{rid}/report_snapshot.json")
    if not p.exists():
        continue
    c = json.loads(p.read_text(encoding="utf-8"))
    m = c.get("metrics", {})
    keys = ("group_means", "monotonicity", "strict_monotonic", "top_bottom_spread",
            "signal_halflife_days", "autocorr_lags", "ic_decay", "breakeven_holding_days",
            "annual_turnover", "rank_ic", "icir", "dsr", "pbo", "holdout_ic", "sharpe",
            "max_drawdown", "ann_ret", "trial_budget_ratio", "trials_sr_std",
            "trials_sr_std_survivor_approx", "in_sample_premium")
    out["cert"] = {k: m.get(k) for k in keys if k in m}
    out["cert_run"] = rid
    break

# 2) 初筛准确率: 分层抽样 + 穷举
try:
    out["strat"] = json.loads(Path("certalpha_runs/prescreen_accuracy_audit.json").read_text(encoding="utf-8"))
except Exception as e:
    out["strat_err"] = str(e)
fv_pass, fv_total = 0, 0
try:
    for line in open("certalpha_runs/ps_fullverify.jsonl", encoding="utf-8"):
        r = json.loads(line)
        fv_total += 1
        if r.get("passed") or r.get("official_passed"):
            fv_pass += 1
except Exception as e:
    out["fv_err"] = str(e)
out["fullverify"] = {"total": fv_total, "passed": fv_pass}

# 3) 漏斗: mine1000 + r24
def funnel(path, fast_key="fast_pass"):
    n = fp = 0
    try:
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            n += 1
            if r.get(fast_key) or r.get("passed_fast") or r.get("quick_pass"):
                fp += 1
    except Exception as e:
        return {"err": str(e)}
    return {"n": n, "fast": fp}

out["mine1000"] = funnel("certalpha_runs/mine1000_zz1000.jsonl")
out["r24"] = funnel("certalpha_runs/mine_r24_zz1000.jsonl")

# 4) DSR sigma: ICIR 横截面分布 (trial_ledger)
try:
    from certalpha import trial_ledger as tl
    import numpy as np
    sers = tl.read_icir_series(domain="confirm") if hasattr(tl, "read_icir_series") else None
    if sers is not None:
        arr = np.asarray([s for s in sers if s is not None], dtype=float)
        out["icir_hist"] = arr.tolist()[:20000]
        out["icir_std"] = float(arr.std(ddof=1))
except Exception as e:
    out["icir_err"] = str(e)

# 5) 组合净值序列 (figure_data.json 已有)
try:
    fd = json.loads(Path("certalpha_runs/figure_data.json").read_text(encoding="utf-8"))
    out["fig1_keys"] = list(fd.keys())
except Exception as e:
    out["fd_err"] = str(e)

# 6) 数据覆盖时间线
out["data"] = {
    "value": 1800, "estimate": 1745, "finance": 1800,
    "quote_days": 2838, "quote_stocks": 430, "confirm_stocks": 981, "confirm_days": 726,
}

Path("certalpha_runs/ppt_fig_data.json").write_text(
    json.dumps(out, ensure_ascii=False, default=str), encoding="utf-8")
# icir_hist 太大, 单独存
if "icir_hist" in out:
    Path("certalpha_runs/ppt_icir_hist.json").write_text(
        json.dumps(out["icir_hist"]), encoding="utf-8")
    del out["icir_hist"]
    Path("certalpha_runs/ppt_fig_data.json").write_text(
        json.dumps(out, ensure_ascii=False, default=str), encoding="utf-8")
print(json.dumps({k: (v if not isinstance(v, list) else f"list[{len(v)}]")
                  for k, v in out.items()}, ensure_ascii=False, indent=1)[:2500])
