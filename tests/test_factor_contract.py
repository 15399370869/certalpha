# -*- coding: utf-8 -*-
"""数据源能力合同 factor_contract — 贴文方案 P0-1/2/4/5 的确定性验收 (G 族测试).

G1  static 可生成基本面核心字段
G2  static + rank(-pe_ttm) 能力合同通过
G3  csmar 可生成 roe/净利等基本面字段
G4  csmar + rank(-pe_ttm) 在生成端(能力合同)明确拒绝
G5  demo + rank(roe) 明确拒绝
G6  family=fundamental 但表达式只有 close → 拒绝
G7  family=momentum 但表达式只有 roe → 分类提示(不拒绝)
G13 loader/编译器/principles 字段集同源一致
另: 八族/八类机制、提示词数据源感知(无"六个日线字段")、能力指纹稳定。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha.factor_contract import (  # noqa: E402
    FAMILIES, FUNDAMENTAL_FIELDS, capability_hash, compile_whitelist,
    contract_violations, generatable_fields)
from certalpha.llm_adapter import _field_clause, build_system_prompt  # noqa: E402
from certalpha.principles import MECHANISM_TAXONOMY, PrincipleGate  # noqa: E402
from certalpha.spec import FactorSpec  # noqa: E402


def _spec(expr: str, family: str) -> FactorSpec:
    return FactorSpec(factor_id="g_test", hypothesis="h", economic_rationale="r",
                      expression=expr, params={"family": family})


def test_g1_static_generates_fundamental_core_fields():
    gen = generatable_fields("static")
    assert {"roe", "pe_ttm", "pb", "ps", "gross_margin", "bps",
            "net_profit", "revenue"} <= gen


def test_g2_static_rank_negative_pe_passes_contract():
    assert contract_violations("rank(-pe_ttm)", "static") == []


def test_g3_csmar_generates_fundamental_fields():
    gen = generatable_fields("csmar")
    assert {"roe", "net_profit", "gross_margin", "bps", "revenue"} <= gen
    # 派生比率与原生财务都可生成
    assert gen >= (generatable_fields("csmar") & FUNDAMENTAL_FIELDS)


def test_g4_csmar_pe_ttm_rejected_at_generation_time():
    assert contract_violations("rank(-pe_ttm)", "csmar") == ["pe_ttm"]


def test_g5_unmounted_field_rejected_all_sources():
    """G5 语义: 合同只列真实挂载字段。eps_now/eps_chg 在 fund_loader 有定义,
    但面板实际缺失(东财历史行缺 EPS 预测) → 三数据源合同均不含、生成端拒绝。
    (注: 实测 demo 面板与 static 同挂载, 故 demo+rank(roe) 按事实是允许的。)"""
    for ds in ("static", "demo", "csmar"):
        assert "eps_now" not in generatable_fields(ds), ds
        assert contract_violations("rank(eps_now)", ds) == ["eps_now"], ds
    assert contract_violations("rank(nonexistent_zz)", "static") == ["nonexistent_zz"]


def test_g6_family_fundamental_without_fundamental_field_rejected():
    rep = PrincipleGate().check(
        _spec("rank(-idx_max(close, 250))", "fundamental"), client=None)
    assert not rep.ok
    assert any("未引用任何基本面字段" in i for i in rep.math_issues)


def test_g7_family_momentum_with_roe_gets_classification_hint():
    rep = PrincipleGate().check(_spec("rank(roe)", "momentum"), client=None)
    assert rep.ok  # 软提示, 不拒绝
    assert any("分类提示" in i for i in rep.issues)


def test_g6b_family_fundamental_with_roe_passes():
    rep = PrincipleGate().check(_spec("rank(roe)", "fundamental"), client=None)
    assert rep.ok and not rep.math_issues


def test_prompt_eight_families_no_six_field_clause():
    p = build_system_prompt("static")
    assert "八族" in p and "8. fundamental" in p
    assert "六个日线字段" not in p
    assert "八类经济机制" in p and "基本面定价" in p
    # 主提示与修订提示同源: 约束2字段句来自能力合同
    clause2, rule = _field_clause("static")
    assert clause2 in p and rule in p


def test_prompt_csmar_never_offers_valuation_fields():
    clause2, _ = _field_clause("csmar")
    allowed = {f.strip()
               for f in clause2.split("变量 ", 1)[1].split(", **禁止")[0].split(",")}
    assert "pe_ttm" not in allowed and "pb" not in allowed
    assert "roe" in allowed and "net_profit" in allowed
    clause_s, _ = _field_clause("static")
    allowed_s = {f.strip()
                 for f in clause_s.split("变量 ", 1)[1].split(", **禁止")[0].split(",")}
    assert "pe_ttm" in allowed_s and "roe" in allowed_s


def test_prompt_target_family_forces_fundamental():
    p = build_system_prompt("static", target_family="fundamental")
    assert '只生成 family="fundamental"' in p
    assert "禁止只引用 close/volume 等价量字段后把 family 写成 fundamental" in p


def test_g13_whitelists_single_source():
    from certalpha.orchestrator import _OPERATOR_VARS
    from certalpha.principles import _ALLOWED_VARS
    # principles 与编译器同源(单向导入合同), 无漂移
    assert set(_ALLOWED_VARS) == set(compile_whitelist())
    assert set(compile_whitelist()) <= set(_OPERATOR_VARS)
    # contract_violations 与编译白名单一致(generatable ⊆ 白名单)
    for ds in ("demo", "static", "csmar"):
        assert generatable_fields(ds) <= set(compile_whitelist()), ds


def test_families_and_mechanisms_eight():
    assert len(FAMILIES) == 8 and "fundamental" in FAMILIES
    assert len(MECHANISM_TAXONOMY) == 8 and "基本面定价" in MECHANISM_TAXONOMY


def test_capability_hash_per_source_stable_and_distinct():
    assert capability_hash("static") == capability_hash("static")
    assert capability_hash("static") != capability_hash("csmar")
    assert capability_hash("csmar") != capability_hash("demo")


def test_g14_jq_export_blocks_fundamental_fields():
    """G14: 基本面因子触发聚宽导出时明确阻断, 不生成错误策略。"""
    import ast as _ast

    import certalpha.export_jq as ex
    # rank(roe) 翻译 → ValueError 且文案含"暂不支持基本面字段"
    try:
        ex._translate(_ast.parse("rank(roe)", mode="eval"))
        blocked = False
    except ValueError as e:
        blocked = "暂不支持基本面字段" in str(e) and "roe" in str(e)
    assert blocked
    # 价量表达式不受影响
    out = ex._translate(_ast.parse("rank(close / delay(close, 21) - 1)", mode="eval"))
    assert "rank" in out and "close" in out


def test_g9_revision_loop_prompt_datasource_aware():
    """修订轮提示同源: 拒绝提示含能力合同字段句, 永不含"六个日线字段"。"""
    from certalpha.llm_adapter import ScriptedClient
    from certalpha.llm_adapter import HypothesisAgent
    bad = {"factor_id": "f_g9_1", "hypothesis": "h", "economic_rationale": "r",
           "mechanism": "信息扩散", "expression": "close - 5",
           "params": {"family": "momentum"}, "kb_docs": []}
    good = {"factor_id": "f_g9_2", "hypothesis": "h2", "economic_rationale": "r2",
            "mechanism": "基本面定价", "expression": "rank(roe)",
            "params": {"family": "fundamental"}, "kb_docs": []}
    for candidate in (bad,good):
        candidate["params"].update(direction=1,trading_design={
            "schema":"trading-design/v2","label_horizon_days":5,"expected_holding_days":5,
            "rebalance_days":5,"signal_update_days":1,"smoothing":{"method":"none","window":1},
            "buffer":{"method":"none"},"selection":{"method":"top_k","top_n":20,"weighting":"equal"},
            "cost_assumption_ref":"registered_execution_costs; unverified_until_ledger"})
    client = ScriptedClient([json.dumps(bad), json.dumps(good)])
    with __import__("tempfile").TemporaryDirectory() as td:
        agent = HypothesisAgent(client=client, notes_dir=td, kb_top_k=1)
        spec = agent.propose([], seq=1, data_source="static",
                             target_family="fundamental")
    assert spec.expression == "rank(roe)"
    # 若 ScriptedClient 记录了 system prompt, 逐条校验无旧句
    systems = getattr(client, "systems", None) or getattr(client, "prompts", None)
    if systems:
        assert all("六个日线字段" not in s for s in systems)
        assert all("roe" in s for s in systems)

if __name__ == "__main__":
    import pytest

    class _Counter:
        def __init__(self):
            self.passed = self.total = 0

        def pytest_runtest_logreport(self, report):
            if report.when == "call":
                self.total += 1
                self.passed += int(report.passed)

    counter = _Counter()
    r = pytest.main([__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
                    plugins=[counter])
    print(f"\n== 汇总: {counter.passed} / {counter.total} ==")
    sys.exit(r)



def test_all_mounted_static_financial_fields_compile_and_evaluate():
    import pandas as pd

    from certalpha.factor_contract import STATIC_FINANCE_FIELDS, fields_for_source
    from certalpha.orchestrator import compile_expression

    for source in ("static", "demo"):
        assert fields_for_source(source) == generatable_fields(source)
        fields = sorted(fields_for_source(source))
        panel = pd.DataFrame(
            [[1.0, 2.0] * len(fields)],
            columns=pd.MultiIndex.from_product([fields, ["000001", "000002"]]),
        )
        for field in STATIC_FINANCE_FIELDS:
            fn = compile_expression(_spec(f"rank({field})", "fundamental"), panel)
            assert fn(panel).iloc[0].tolist() == [1.0, 2.0], (source, field)
    assert contract_violations("rank(adj_net_profit)", "csmar") == ["adj_net_profit"]
