"""冒烟测试: 用合成数据验证三模块的真实行为(不是测准确率, 是测检测器本身).

用例
----
A1 干净动量(shift对齐)     -> 前视检测必须通过(不误报)
A2 作弊因子(shift(-1)偷看) -> 前视检测必须报 True(否则检测器无效)
A2b 同日可算信号           -> 不误报(执行滞后属标签/回测契约, 见下注)
B1 强信号因子              -> 预筛必须 PASS
B2 纯噪声因子              -> 预筛必须 FAIL
C1 FactorSpec 合同校验     -> 缺经济逻辑/PBO无族 必须被抓出; JSON往返一致

[A2b 注] 截断重算法检测的是「t日因子值是否依赖>t日数据」。
"当日收盘算信号却当日收盘成交"的泄漏发生在执行对齐层——
因子值在t日本身因果可算, 黑盒无法从因子函数判定成交时点,
因此由 LabelSpec(horizon 从 t+1 起算)+回测层「下一bar成交」
铁律强制约束。这是职责边界, 不是检测器缺陷。
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from certalpha.lookahead import detect_lookahead
from certalpha.prescreen import prescreen
from certalpha.spec import FactorSpec, LabelSpec, OOSMetrics, summarize_rejections

rng = np.random.default_rng(42)
n_days, n_stk = 250, 30
dates = pd.bdate_range("2025-01-01", periods=n_days)
cols = [f"S{i:03d}" for i in range(n_stk)]

# 潜在截面alpha: AR(1)持久信号驱动未来收益(iid信号无法预测 iid 噪声之外的未来)
latent_alpha = rng.normal(0, 1, (n_days, n_stk))
for t in range(1, n_days):
    latent_alpha[t] += 0.85 * latent_alpha[t - 1]
rets = pd.DataFrame(
    0.012 * latent_alpha / latent_alpha.std() + rng.normal(0, 0.02, (n_days, n_stk)),
    index=dates, columns=cols)
prices = 100 * np.exp(rets.cumsum())
panel = pd.DataFrame(np.log(prices), index=dates, columns=cols)
fwd5 = prices.shift(-5) / prices - 1

results = []

def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)

t0 = time.perf_counter()

# ---------- A1 干净动量 ----------
def mom_clean(p):
    return (np.exp(p) / np.exp(p).shift(20) - 1).shift(1).iloc[20:]

r = detect_lookahead(mom_clean, panel)
check(f"A1 干净动量 无前视 (worst={r['worst_diff']:.2e} tol={r['tol']:.2e})", not r["lookahead"])

# ---------- A2 shift(-1) 作弊 ----------
def cheater(p):
    return np.exp(p).shift(-1) / np.exp(p) - 1

r = detect_lookahead(cheater, panel)
check(f"A2 shift(-1)作弊被拦截 (violations={len(r['violations'])})", r["lookahead"])

# ---------- A2b 同日可算信号 -> 不误报 ----------
def late_signal(p):  # 只用 <=t 数据, 但未做执行滞后
    return np.exp(p) / np.exp(p).shift(20) - 1

r2 = detect_lookahead(late_signal, panel)
check("A2b 同日可算信号不误报(执行滞后由标签契约管)", not r2["lookahead"])
elapsed = time.perf_counter() - t0
print(f"     [前视检测3次合计 {elapsed:.2f}s]")

# ---------- B1/B2 预筛 ----------
strong_factor = lambda p: pd.DataFrame(latent_alpha, index=dates, columns=cols)
noise_factor = lambda p: pd.DataFrame(rng.normal(0, 1, (n_days, n_stk)), index=dates, columns=cols)

pr = prescreen(strong_factor, panel, fwd5)
check(f"B1 强信号 PASS (ic={pr.mean_rankic}, icir={pr.icir}, cov={pr.coverage})", pr.passed)

pr = prescreen(noise_factor, panel, fwd5)
check(f"B2 纯噪声 FAIL ({'; '.join(pr.failures)})", not pr.passed)

# ---------- C FactorSpec ----------
spec = FactorSpec(factor_id="f_001", hypothesis="低波动异象", economic_rationale="",
                  expression="ts_std(close,20)/close", lookahead_checked=False,
                  oos=OOSMetrics(pbo=0.3))
problems = spec.validate()
check("C1 缺economic_rationale被拒", any("economic_rationale" in p for p in problems))
check("C2 PBO无参数族范畴错误被拒", any("pbo" in p.lower() for p in problems))

spec2 = FactorSpec(factor_id="f_002", hypothesis="h", economic_rationale="r",
                   expression="e", lookahead_checked=True, label=LabelSpec(),
                   oos=OOSMetrics(dsr=2.1))
check("C3 合法spec零问题", spec2.validate() == [])
rt = FactorSpec.from_json(spec2.to_json())
check("C4 JSON往返一致", rt.factor_id == spec2.factor_id and rt.oos.dsr == 2.1)

summary = summarize_rejections([
    {"family": "momentum", "reason_code": "oos_flip"},
    {"family": "momentum", "reason_code": "corr_dup"},
    {"family": "lowvol", "reason_code": "oos_flip"},
])
check("C5 rejection摘要只含统计不含叙事",
      summary["total"] == 3 and summary["family_share_top"][0][0] == "momentum")

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
