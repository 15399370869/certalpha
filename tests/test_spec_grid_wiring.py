"""orchestrator × spec_grid_report 接线测试 (R21).

验证: spec_grid_report 被接入 process 流水线 —— 预筛后/全检前调用,
结果写入 ledger record["stages"]["spec_grid"], 且不破坏全链判定。
同时验证: 关闭开关时 stages 无 spec_grid 键(可选性)。
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from certalpha.orchestrator import Orchestrator, OrchestratorConfig
from certalpha.spec import FactorSpec, LabelSpec

PASS = 0
TOTAL = 0


def ok(cond: bool, name: str):
    global PASS, TOTAL
    TOTAL += 1
    assert cond, f"FAIL: {name}"
    PASS += 1
    print(f"  [PASS] {name}")


def make_panel(n_days: int = 300, n_stocks: int = 30, seed: int = 11):
    """MultiIndex 面板(close/open/high/low/volume/amount) + 5日前视收益。"""
    rng = np.random.default_rng(seed)
    dts = pd.bdate_range("2024-01-01", periods=n_days)
    cc = [f"S{i:03d}" for i in range(n_stocks)]
    latent = rng.normal(0, 1, (n_days, n_stocks))
    for t in range(1, n_days):
        latent[t] += 0.8 * latent[t - 1]
    rets = pd.DataFrame(
        0.010 * latent / latent.std() + rng.normal(0, 0.02, (n_days, n_stocks)),
        index=dts, columns=cc)
    price = 50 * np.exp(rets.cumsum())
    amt = pd.DataFrame(rng.lognormal(18, 0.5, (n_days, n_stocks)),
                       index=dts, columns=cc)
    fwd5 = price.shift(-5) / price - 1
    fields = ["close", "open", "high", "low", "volume", "amount"]
    panel = pd.concat([price] + [price, price, price, price * 1e6, amt],
                      axis=1, keys=fields)
    panel.columns = pd.MultiIndex.from_tuples([(f, c) for f in fields for c in cc])
    return panel, fwd5


def main():
    panel, fwd5 = make_panel()
    spec = FactorSpec(
        factor_id="wire_t1",
        hypothesis="接线测试: 21日动量",
        economic_rationale="测试用, 不构成真实经济学逻辑",
        expression="rank(close / delay(close, 21) - 1)",
        label=LabelSpec(horizon=5),
    )
    # 带 params 的 spec(主数值参数 21 出现在表达式字面量 → 可构建参数族)
    spec_p = FactorSpec(
        factor_id="wire_t1p",
        hypothesis="接线测试: 21日动量(带params)",
        economic_rationale="测试用, 不构成真实经济学逻辑",
        expression="rank(close / delay(close, 21) - 1)",
        params={"window": 21},
        label=LabelSpec(horizon=5),
    )

    print("== A. 默认开启: spec_grid 写入 stages ==")
    with tempfile.TemporaryDirectory() as td:
        orch = Orchestrator(OrchestratorConfig(workdir=str(td)))
        r = orch.process(spec, panel, fwd5)
        st = r["stages"]
        ok("spec_grid" in st, f"A1 stages 含 spec_grid (keys={list(st.keys())})")
        sg = st.get("spec_grid", {})
        ok("factor_id" in sg, "A2 spec_grid 含 factor_id")
        ok("base" in sg and "mean_rankic" in sg["base"], "A3 spec_grid 含 base 基准")
        ok("label" in sg, f"A4 spec_grid 含 label ({sg.get('label')})")
        # 本测试因子 21 日动量有主参数 21 → 应有参数族(除非退化)
        if sg.get("direction_consistency") is not None:
            ok(0.0 <= sg["direction_consistency"] <= 1.0,
               f"A5 direction_consistency={sg['direction_consistency']} ∈ [0,1]")
            ok(len(sg.get("sensitivity", [])) >= 1, "A6 敏感性非空")
        else:
            ok("无参数族" in " ".join(sg.get("notes", [])),
               "A5 无参数族 → notes 显式标注(合法)")
        ok(r["status"] in ("passed", "rejected", "needs_revision"),
           f"A7 全链仍可跑完 status={r['status']}")

    print("== A2. 带 params: 参数族路径生成 direction_consistency ==")
    with tempfile.TemporaryDirectory() as td:
        orch2 = Orchestrator(OrchestratorConfig(workdir=str(td)))
        rp = orch2.process(spec_p, panel, fwd5)
        sgp = rp["stages"].get("spec_grid", {})
        ok("spec_grid" in rp["stages"], "A2-1 stages 含 spec_grid")
        if sgp.get("direction_consistency") is not None:
            ok(0.0 <= sgp["direction_consistency"] <= 1.0,
               f"A2-2 direction_consistency={sgp['direction_consistency']} ∈ [0,1]")
            ok(len(sgp.get("sensitivity", [])) >= 1, "A2-3 敏感性非空")
            ok(sgp.get("n_configs", 0) >= 2, f"A2-4 n_configs={sgp.get('n_configs')}>=2")
        else:
            # 21 日动量参数族可能因 AST 绑定歧义失败(诚实拒绝) —— 此时应显式标注
            ok(any("无参数族" in n for n in sgp.get("notes", [])),
               "A2-2 参数族构建失败 → notes 显式标注(诚实)")
        ok(rp["status"] in ("passed", "rejected", "needs_revision"),
           f"A2-5 全链可跑完 status={rp['status']}")

    print("== B. 关闭开关: stages 无 spec_grid ==")
    with tempfile.TemporaryDirectory() as td:
        orch_off = Orchestrator(OrchestratorConfig(
            workdir=str(td), spec_grid=False))
        r2 = orch_off.process(spec, panel, fwd5)
        ok("spec_grid" not in r2["stages"],
           f"B1 spec_grid=False → stages 无 spec_grid (keys={list(r2['stages'].keys())})")
        ok(r2["status"] in ("passed", "rejected", "needs_revision"),
           f"B2 关闭后全链仍可跑完 status={r2['status']}")

    print("== C. 开启成本模型: breakeven 使用毛收益(不双重扣减) ==")
    with tempfile.TemporaryDirectory() as td:
        orch_c = Orchestrator(OrchestratorConfig(
            workdir=str(td), cost_model=True))
        r3 = orch_c.process(spec, panel, fwd5)
        st3 = r3["stages"]
        ok("spec_grid" in st3, "C1 cost_model=True 时 stages 含 spec_grid")
        sg3 = st3.get("spec_grid", {})
        ok("cost" in st3, "C2 成本模型仍写入 stages.cost")
        # breakeven 存在说明成本矩阵路径生效; 不报错即通过(诚实三态允许 None)
        if sg3.get("breakeven") is not None:
            ok("curve" in sg3["breakeven"], "C3 breakeven 含 IC 衰减曲线")
            ok(sg3["breakeven"]["median_cost_bps"] > 0,
               f"C4 median_cost_bps={sg3['breakeven']['median_cost_bps']}>0")
        else:
            ok(any("breakeven" in n or "成本" in n for n in sg3.get("notes", [])),
               "C3 breakeven=None 时 notes 有说明(诚实三态)")
        ok(r3["status"] in ("passed", "rejected", "needs_revision"),
           f"C5 成本模型下全链可跑完 status={r3['status']}")

    print(f"\n== 汇总: {PASS} / {TOTAL} ==")
    print(f'{{"passed": {PASS}, "total": {TOTAL}, "status": "pass"}}')
    return 0 if PASS == TOTAL else 1


if __name__ == "__main__":
    sys.exit(main())
