"""F2/F4 专项测试: 第五层封存段公信力仪表盘 (2026-09-07).

F4 holdout_power_analysis: MDE/功效曲线/floor_binding 闭式正确性
F2 三级判定: pass/watch/fail 分支 + watch 名单哈希链
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from certalpha.holdout import (holdout_ic_check, holdout_power_analysis,
                               append_watch_entry, read_watchlist, WATCH_FILE)

PASS = FAIL = 0


def check(name, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok  {name}")
    else:
        FAIL += 1
        print(f"FAIL  {name}")


# ---- F4: 解析力分析 ----
p = holdout_power_analysis(n_obs=132, ic_std=0.1, min_abs_ic=0.005)
check("P1 available", p.get("available") is True)
# se = 0.1/sqrt(132) = 0.008703; MDE = 2*se = 0.01741
check(f"P2 MDE≈0.0174 (实际={p['mde_ic_at_z2']})", abs(p["mde_ic_at_z2"] - 0.01741) < 0.0005)
check("P3 MDE>地板 → floor_binding=z_gate", p["floor_binding"] == "z_gate")
# 功效单调递增
pw = p["power_curve"]
check("P4 功效曲线单调", pw["0.005"] < pw["0.01"] < pw["0.02"] < pw["0.03"] < pw["0.05"])
# IC=0.0174≈MDE 时功效≈0.5
check(f"P5 IC=MDE 处功效≈0.5 (实际={pw['0.02']})", abs(pw["0.02"] - 0.5) < 0.15)
# n_for_50: IC=0.02 → (2*0.1/0.02)^2 = 100
check(f"P6 n_for_50(0.02)=100 (实际={p['n_days_for_50pct_power']['0.02']})",
      p["n_days_for_50pct_power"]["0.02"] == 100)
# 长封存段 → MDE 下降, floor 变 binding
p2 = holdout_power_analysis(n_obs=2000, ic_std=0.1, min_abs_ic=0.005)
check("P7 n=2000 → MDE 更小", p2["mde_ic_at_z2"] < p["mde_ic_at_z2"])
check("P8 n=2000 → floor_binding=ic_floor", p2["floor_binding"] == "ic_floor")
# se_inflation 放大 → MDE 放大
p3 = holdout_power_analysis(n_obs=132, ic_std=0.1, se_inflation=2.0)
check("P9 HAC膨胀2x → MDE 2x", abs(p3["mde_ic_at_z2"] - 2 * p["mde_ic_at_z2"]) < 0.0005)
# 退化输入
check("P10 n<2 → unavailable", holdout_power_analysis(1, 0.1).get("available") is False)
check("P11 std<=0 → unavailable", holdout_power_analysis(100, 0.0).get("available") is False)

# ---- F2: 三级判定 ----
rng = np.random.default_rng(7)
dts = pd.bdate_range("2024-01-02", periods=250)
cols = [f"c{i}" for i in range(20)]
# watch 用例: IC 为正但弱(低于地板)
sig = pd.DataFrame(rng.normal(0, 1, (250, 20)), index=dts, columns=cols)
noise = pd.DataFrame(rng.normal(0, 0.02, (250, 20)), index=dts, columns=cols)
fwd_weak = noise + 0.00005 * sig  # 极弱正相关 → IC 为正但 z_hac 不显著
r_watch = holdout_ic_check(sig, fwd_weak, min_abs_ic=0.005, direction=1)
check(f"W1 弱正IC → 条件不足 (实际={r_watch.get('status')})",
      r_watch.get("tri_state") == "insufficient" and r_watch["passed"] is False)
check("W2 watch 附带 power 读数", isinstance(r_watch.get("power"), dict))
# 关闭三级 → 回退二值 fail
r_two = holdout_ic_check(sig, fwd_weak, min_abs_ic=0.005, three_level=False, direction=1)
check(f"W3 旧二态开关不能把不显著当作失效 (实际={r_two.get('status')})",
      r_two.get("tri_state") == "insufficient")
# 显著负 IC → fail (不 watch)
fwd_neg = noise - 0.02 * sig
r_neg = holdout_ic_check(sig, fwd_neg, min_abs_ic=0.005, direction=1)
check(f"W4 显著负IC → fail (实际={r_neg.get('status')}, ic={r_neg.get('mean_ic')})",
      r_neg.get("status") == "fail" and (r_neg.get("mean_ic") or 0) < 0)
# 强正 IC → pass
fwd_strong = noise + 0.05 * sig
r_pass = holdout_ic_check(sig, fwd_strong, min_abs_ic=0.005, direction=1)
check(f"W5 强正IC → pass (实际={r_pass.get('status')})", r_pass.get("status") == "pass")

# ---- watch 名单哈希链 ----
with tempfile.TemporaryDirectory() as td:
    import certalpha.holdout as H
    orig = H.SEAL_DIR
    try:
        H.SEAL_DIR = td
        e1 = append_watch_entry({"factor_id": "f1", "expression": "rank(close)"})
        e2 = append_watch_entry({"factor_id": "f2", "expression": "rank(volume)"})
        check("L1 首条 prev_hash 为空", e1["prev_hash"] == "")
        check("L2 次条 prev_hash=首条哈希链", e2["prev_hash"] != "" and e2["prev_hash"] != e2["entry_hash"])
        wl = read_watchlist()
        check("L3 读回2条", len(wl) == 2 and wl[0]["factor_id"] == "f1")
        check("L4 每条带 entry_hash", all("entry_hash" in w for w in wl))
    finally:
        H.SEAL_DIR = orig

print(f"\nF2/F4 仪表盘: {PASS} passed, {FAIL} failed")
_status = "pass" if not FAIL else "fail"
print(f'{{"passed": {PASS}, "total": {PASS + FAIL}, "status": "{_status}"}}')
sys.exit(1 if FAIL else 0)
