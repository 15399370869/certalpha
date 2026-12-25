# -*- coding: utf-8 -*-
"""P1-3 辅助指标四项冻结定义测试 (10-02 审计, 全合成件)。

冻结口径 (certalpha/auxiliary_metrics.py):
  pooled_icir = mean(IC)/std(IC, ddof=1), **不乘 √252**;
  pooled_ic_positive_ratio = count(IC>0)/count(有效);
  pooled_top1_annual = mean(top1_ret)×252 (Top1=截面前10%组);
  pooled_top_bottom_annual = mean(top1−bottom1)×252;
  跨折 pooled = 三折日序列拼接后重算, 非三折单值平均; 全部 diagnostic。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from certalpha import auxiliary_metrics as am  # noqa: E402

passed = failed = 0


def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"  PASS {name}")
    else:
        failed += 1
        print(f"  FAIL {name} {detail}")


# ---- A: IC 两项 ----
ic = pd.Series([0.01, 0.02, 0.03, -0.01])
_m, _s = float(ic.mean()), float(ic.std(ddof=1))
v = am.pooled_icir(ic)
check("A1 pooled_icir = mean/std(ddof=1)", v is not None and abs(v - _m / _s) < 1e-12,
      f"{v} vs {_m / _s}")
check("A2 不乘 √252 (比赛口径)", v is not None and abs(v - _m / _s * np.sqrt(252)) > 1.0,
      f"icir={v:.4f} x15.87={_m / _s * np.sqrt(252):.4f}")
check("A3 ic_positive_ratio = 3/4",
      abs(am.ic_positive_ratio(ic) - 0.75) < 1e-12)
check("A4 有效日<2 → icir=None; 有效日=0 → ratio=None",
      am.pooled_icir([0.05]) is None and am.ic_positive_ratio([]) is None)
check("A5 NaN/inf 剔除后重算",
      abs(am.pooled_icir([0.01, np.nan, 0.03, np.inf])
          - float(np.mean([0.01, 0.03]) / np.std([0.01, 0.03], ddof=1))) < 1e-12)

# ---- B: top_bottom_daily 官方截面语义 ----
T, N = 3, 120
rng = np.random.default_rng(7)
pred = pd.DataFrame(rng.normal(size=(T, N)),
                    index=pd.date_range("2024-05-06", periods=T, freq="B"),
                    columns=[f"s{i:03d}" for i in range(N)])
y = pd.DataFrame(rng.normal(loc=0.001, scale=0.02, size=(T, N)),
                 index=pred.index, columns=pred.columns)
lim = pd.DataFrame(0.0, index=pred.index, columns=pred.columns)
# 第 1 行: 5 只涨停, 且让涨停的恰是 y 最大者 → 必须被剔除
big5 = y.iloc[0].nlargest(5).index
lim.loc[pred.index[0], big5] = 1.0
y.loc[pred.index[0], big5] = 0.50                    # 涨停巨额收益作诱饵
# 第 3 行只放 50 只可交易 → n<100 日剔除
lim.loc[pred.index[2], lim.columns[50:]] = 1.0
tb = am.top_bottom_daily(pred, y, lim)
check("B1 n<100 日剔除 (第3行不在)", pred.index[2] not in tb.index
      and pred.index[0] in tb.index, str(list(tb.index)))
n0 = 115                                              # 120 − 5 涨停
k = max(1, n0 // 10)                                  # 11
# Top1 组 = **按预测**排序的前 k 只 (可交易截面内), 收益取这些股票的 y 均值
_trad = [c for c in pred.columns
         if lim.loc[pred.index[0], c] == 0 and pd.notna(y.loc[pred.index[0], c])]
_pr = pred.loc[pred.index[0], _trad]
_top_ids, _bot_ids = _pr.nlargest(k).index, _pr.nsmallest(k).index
exp_top = float(y.loc[pred.index[0], _top_ids].mean())
exp_bot = float(y.loc[pred.index[0], _bot_ids].mean())
check("B2 Top1 = 按预测排序前 floor(n/10) 只的 y 均值 (涨停诱饵不入)",
      abs(tb.loc[pred.index[0], "top1"] - exp_top) < 1e-12,
      f"{tb.loc[pred.index[0], 'top1']} vs {exp_top}")
check("B3 Bottom1 对称 = 后 k 只均值",
      abs(tb.loc[pred.index[0], "bottom1"] - exp_bot) < 1e-12)
check("B4 涨停诱饵 (y=0.50) 未进 Top1",
      tb.loc[pred.index[0], "top1"] < 0.50)

# ---- C: auxiliary_report 跨折 pooled = 拼接重算 (非三折单值平均) ----
f1 = {"top1": pd.Series([0.10, 0.10, 0.10]), "bottom1": pd.Series([0.0, 0.0, 0.0])}
f2 = {"top1": pd.Series([0.50, 0.50]), "bottom1": pd.Series([0.0, 0.0])}
rep = am.auxiliary_report({"1": [0.01, 0.02], "2": [0.03]},
                          {"1": f1, "2": f2})
pooled = rep["pooled"]
_concat_mean = (0.10 * 3 + 0.50 * 2) / 5             # 0.26
_two_fold_avg = (0.10 + 0.50) / 2                     # 0.30 (错误口径)
check("C1 pooled_top1_annual = 拼接日序列×252 (0.26×252≠0.30×252)",
      abs(pooled["top1_annual"] - _concat_mean * 252) < 1e-9
      and abs(pooled["top1_annual"] - _two_fold_avg * 252) > 1.0,
      f"{pooled['top1_annual']} vs {_concat_mean * 252} / {_two_fold_avg * 252}")
check("C2 pooled_icir 用两折全部有效日 (n_ic_days=3)",
      pooled["n_ic_days"] == 3
      and abs(pooled["icir"] - float(np.mean([0.01, 0.02, 0.03])
                                     / np.std([0.01, 0.02, 0.03], ddof=1))) < 1e-12)
check("C3 per_fold 披露每折四项+n_days",
      rep["per_fold"]["1"]["n_ic_days"] == 2
      and rep["per_fold"]["1"]["top1_annual"] is not None
      and rep["per_fold"]["2"]["n_tb_days"] == 2)
check("C4 rule 声明拼接口径 + 不乘√252 + diagnostic",
      "拼接" in rep["rule"] and "√252" in rep["rule"] and "diagnostic" in rep["rule"],
      rep["rule"][:80])
rep2 = am.auxiliary_report({"1": [0.01], "2": [0.02]})
check("C5 缺预测面 → top_status=unavailable (不伪造日序列)",
      rep2["pooled"]["top1_annual"] is None
      and "unavailable" in rep2["pooled"].get("top_status", ""))

print(f"\n[{failed == 0 and 'ALL PASS' or 'FAIL'}] {passed}/{passed + failed}")
print(f'{{"passed": {passed}, "total": {passed + failed}, "skipped": 0, '
      f'"status": "{"pass" if failed == 0 else "fail"}", "static_only": false}}')
sys.exit(0 if failed == 0 else 1)
