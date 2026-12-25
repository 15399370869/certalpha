"""另类数据因子测试: 龙虎榜 PIT 时序对齐 + 无前视 + 稀疏累积.

A1 缺列/非法日期报错
A2 PIT 铁律: 上榜日 T 的净买额在 T 日因子=0(盘后公布), T+1 才可见
A3 稀疏累积: 无上榜=0, 上榜后累积, lookback 窗口滑出后归零
A4 归一: 净买额/累计成交额(大票不占优)
A5 无前视: 因子值不依赖未来龙虎榜(构造未来记录验证全 0)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from certalpha.alt_factor import smart_money_panel, smart_money_factor

results = []
def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)

dates = pd.bdate_range("2024-01-01", periods=40)
codes = ["000001", "600519", "300750"]

# ---- A1 缺列/非法日期 ----
bad = pd.DataFrame({"代码": ["000001"], "龙虎榜净买额": [1e6]})
try:
    smart_money_panel(bad, dates, codes)
    check("A1a 缺上榜日列报错", False)
except ValueError as e:
    check(f"A1a 缺上榜日列报错({str(e)[:30]})", "缺列" in str(e))
badd = pd.DataFrame({"代码": ["000001"], "龙虎榜净买额": [1e6], "上榜日": ["not-a-date"]})
try:
    smart_money_panel(badd, dates, codes)
    check("A1b 非法日期报错", False)
except ValueError as e:
    check(f"A1b 非法日期报错({str(e)[:30]})", "非法日期" in str(e))

# ---- A2 PIT 铁律 ----
lhb = pd.DataFrame({
    "代码": ["000001"], "龙虎榜净买额": [1e6],
    "上榜日": ["2024-01-10"],
})
net = smart_money_panel(lhb, dates, codes, lookback=5)
d10 = pd.Timestamp("2024-01-10")
d11 = dates[dates.get_loc(d10) + 1]
check("A2a 上榜日T当天因子=0(盘后公布)", float(net.loc[d10, "000001"]) == 0.0)
check(f"A2b T+1起可见({net.loc[d11, '000001']:.0f})", float(net.loc[d11, "000001"]) > 0)

# ---- A3 稀疏累积 + lookback 滑出(lookback=5 → 窗口≈15自然日) ----
lhb3 = pd.DataFrame({
    "代码": ["000001", "000001", "600519"],
    "龙虎榜净买额": [1e6, 2e6, 5e5],
    "上榜日": ["2024-01-10", "2024-01-15", "2024-01-19"],
})
net3 = smart_money_panel(lhb3, dates, codes, lookback=5)
d16 = dates[dates.get_loc(pd.Timestamp("2024-01-15")) + 1]
check(f"A3a 累积(1e6+2e6={net3.loc[d16, '000001']:.0f})",
      abs(float(net3.loc[d16, "000001"]) - 3e6) < 1)
# 远未来: 1-10 与 1-15 均已滑出 15 自然日窗口 → 000001 归零
d_far = dates[-1]
check(f"A3b lookback滑出后归零({net3.loc[d_far, '000001']:.0f})",
      abs(float(net3.loc[d_far, "000001"])) < 1)
check("A3c 无上榜股票=0", float(net3.loc[d16, "300750"]) == 0.0)

# ---- A4 归一 ----
close = pd.DataFrame(100.0, index=dates, columns=codes)
amt = pd.DataFrame(1e9, index=dates, columns=codes)   # 大票成交额大
amt["300750"] = 1e8
fac = smart_money_factor(lhb3, close, amt, lookback=5)
# 300750 无上榜 → 0; 000001 净买额 3e6 / 累计成交额 5e9 = 6e-4 量级
check("A4a 无上榜股票因子=0", float(fac.loc[d16, "300750"]) == 0.0)
check(f"A4b 净买额被成交额归一({fac.loc[d16, '000001']:.2e})",
      0 < float(fac.loc[d16, "000001"]) < 1e-3)

# ---- A5 无前视: 未来记录不影响过去 ----
# 只有"2024-01-30"上榜的记录, 则 1-29 之前所有日因子=0
lhb_fut = pd.DataFrame({"代码": ["000001"], "龙虎榜净买额": [1e6], "上榜日": ["2024-01-30"]})
netf = smart_money_panel(lhb_fut, dates, codes, lookback=10)
before = dates[dates < pd.Timestamp("2024-01-30")]
check("A5 未来龙虎榜不泄漏到过去(全0)",
      float(netf.loc[before, "000001"].abs().sum()) == 0.0)

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
if __name__ == "__main__":
    sys.exit(0 if all(ok for _, ok in results) else 1)
