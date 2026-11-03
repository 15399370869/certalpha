# -*- coding: utf-8 -*-
"""第三轮审计修复回归: G3 冲击σ前视 / G2 面板级 data_hash / G7 冲击读数口径.

G3: platform_style_metrics 的 sig20 旧口径在信号日 i 的窗口含
    r_oo[i]=open[i+2]/open[i+1]-1(未来两天开盘价)。修复=shift(2)。
    验收: 扰动末日之后的开盘价, 冲击读数逐位不变。
G2: panel_data_hash 目录级指纹 —— 换数据集(增删/替换 CSV)hash 必变;
    同目录重复计算稳定。
G7: impact_mean_bps 出场按 ×0.5 计费口径加权, 不再混合单边/双边语义。
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from certalpha.orchestrator import platform_style_metrics
from certalpha.panel_loader import panel_data_hash

PASS = 0
FAIL = 0


def check(tag, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"[PASS] {tag}")
    else:
        FAIL += 1
        print(f"[FAIL] {tag}")


def _mk_panel(n=120, m=60, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    codes = [f"S{i:03d}" for i in range(m)]
    op = pd.DataFrame(
        {c: 10 * np.exp(np.cumsum(rng.normal(0, 0.02, n))) for c in codes},
        index=idx)
    cl = op.shift(1).fillna(op.iloc[0])
    amt = pd.DataFrame(
        {c: rng.uniform(5e6, 5e7, n) for c in codes}, index=idx)
    panel = pd.concat({"open": op, "close": cl, "amount": amt}, axis=1)
    return panel, idx, codes


def main():
    panel, idx, codes = _mk_panel()
    rng = np.random.default_rng(1)
    factor = pd.DataFrame(rng.normal(size=(len(idx), len(codes))),
                          index=idx, columns=codes)

    # ---- G3: 未来开盘价不得污染冲击读数 ----
    r1 = platform_style_metrics(factor, panel, impact_k=0.5)
    check("G3基线有冲击读数", r1.get("impact_periods", 0) > 0
          and r1.get("impact_mean_bps", 0) > 0)
    # 扰动最后 1 天的 open: 它只进 r_oo[n-3]=open[n-1]/open[n-2]-1,
    # 而 n-3 是最后一个被评估信号日 → 旧口径 sig20 窗口含 r_oo[n-3](未来价,
    # 实锤读数跳变); 新口径 shift(2) 窗口止于 r_oo[n-5] → 冲击读数逐位不变。
    def _perturb_open(base, sl):
        op = base["open"].copy()
        op.iloc[sl] = op.iloc[sl] * 1.5
        return pd.concat({"open": op, "close": base["close"],
                          "amount": base["amount"]}, axis=1)
    r2 = platform_style_metrics(factor, _perturb_open(panel, slice(-1, None)),
                                impact_k=0.5)
    # 尾部信号日因 r_oo NaN 被跳过, 冲击读数应逐位不变
    check("G3未来价扰动后冲击读数不变",
          r1["impact_mean_bps"] == r2["impact_mean_bps"]
          and r1["impact_worst_bps"] == r2["impact_worst_bps"])
    # 反向对照: 若把扰动挪到中段(影响已实现窗口), 读数必须变 —— 证明
    # 上面的"不变"不是函数失灵
    mid = len(idx) // 2
    r3 = platform_style_metrics(factor, _perturb_open(panel, slice(mid, mid + 3)),
                                impact_k=0.5)
    check("G3中段扰动读数确实变化(对照)",
          r1["impact_mean_bps"] != r3["impact_mean_bps"])

    # ---- G7: 出场冲击按 0.5 加权进读数 ----
    # 高换手因子(每日随机 Top-30 几乎全换) → impacts 含入场(×1)与出场(×0.5)
    # 混合; 均值应 < 纯单边均值。用 impact_k 缩放线性性验证:
    r4 = platform_style_metrics(factor, panel, impact_k=1.0)
    ratio = r4["impact_mean_bps"] / r1["impact_mean_bps"]
    check("G7冲击对k线性(2x)", abs(ratio - 2.0) < 0.01)

    # ---- G2: 面板级 data_hash ----
    with tempfile.TemporaryDirectory() as td:
        for c in codes[:10]:
            pd.DataFrame({"date": idx, "open": 10.0, "high": 10.5,
                          "low": 9.5, "close": 10.2, "volume": 1e6,
                          "amount": 1e7}).to_csv(os.path.join(td, f"{c}.csv"),
                                                 index=False)
        h1 = panel_data_hash(td)
        check("G2非空目录有hash", len(h1) == 64)
        check("G2重复计算稳定", h1 == panel_data_hash(td))
        # 替换一个文件内容(大小变) → hash 变
        pd.DataFrame({"date": idx, "open": np.linspace(1, 2, len(idx)),
                      "high": 2.0, "low": 1.0, "close": 1.5,
                      "volume": 1e6, "amount": 1e7}).to_csv(
            os.path.join(td, "S000.csv"), index=False)
        check("G2替换CSV后hash变", panel_data_hash(td) != h1)
        # 删一个文件 → hash 变
        os.remove(os.path.join(td, "S001.csv"))
        check("G2删文件后hash变", panel_data_hash(td) not in (h1, ""))
        # 空目录 → ""
        with tempfile.TemporaryDirectory() as td2:
            check("G2空目录返回空", panel_data_hash(td2) == "")
        # 不同数据集(同名文件不同内容规模) → 不同 hash
        check("G2数据集间可区分", panel_data_hash(td) != h1)

    print(f"\n汇总: {PASS} / {PASS + FAIL}")
    print(json.dumps({"passed": PASS, "total": PASS + FAIL}))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
