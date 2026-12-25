"""Offline tests for paper-candidate structural review. No panel, no model."""

import pytest

from certalpha.paper_formula_review import compare_formula


@pytest.mark.parametrize(
    "base,proposal,expected",
    [
        ("rank(roe+pb)", "rank( pb + roe )", "exact"),
        ("rank(roe+pb+amount)", "rank(amount+(pb+roe))", "exact"),
        ("rank(roe+pb+amount)", "rank(amount-(pb+roe))", "distinct"),
        ("rank(roe+pb)", "rank(roe+pb+amount)", "distinct"),
        ("rank(roe+pb)", "rank(2+roe+pb)", "same_order"),
        ("rank(roe*pb)", "rank(2*roe*pb)", "same_order"),
        ("rank(roe+pb)", "rank(2*roe+pb)", "distinct"),
        ("rank(ts_mean(roe,5))", "rank(ts_sum(roe,5)/5)", "algebraic"),
        ("rank(close/delay(close,5)-1)", "rank((close-delay(close,5))/delay(close,5))", "algebraic"),
        ("rank(pb)", "rank(3*pb+2)", "same_order"),
        ("rank(pb)", "rank(2-3*pb)", "opposite_order"),
        ("rank(pb)", "rank(-rank(-pb))", "same_order"),
        ("rank(ts_mean(roe,5))", "rank(ts_sum(roe,60)/60)", "window_only"),
        ("rank(corr(close,volume,5))", "rank(corr(close,volume,30))", "window_only"),
        ("ts_quantile(close,10,0.3)", "ts_quantile(close,30,0.3)", "window_only"),
        ("ts_quantile(close,10,0.3)", "ts_quantile(close,10,0.6)", "parameter_only"),
        ("slp(close,0.8)", "slp(close,0.4)", "parameter_only"),
        ("0.8*rank(roe)+rank(pb)", "0.2*rank(roe)+rank(pb)", "parameter_only"),
        ("rank(-pb)", "rank(1/pb)", "distinct"),
        ("ts_mean(roe,5)", "ts_mean(pb,6)", "distinct"),
        ("rank(close)", "ts_rank(close,5)", "distinct"),
        ("rank(roe)+rank(pb)", "rank(roe)*rank(pb)", "distinct"),
    ],
)
def test_structural_comparison(base, proposal, expected):
    got = compare_formula(proposal, {"对照": base})
    assert got["kind"] == expected
    assert got["match"] == ("对照" if expected != "distinct" else "")


@pytest.mark.parametrize(
    "expr,template",
    [
        ("rank(-ts_std(close/delay(close,1)-1, 20))", "低波动"),
        ("rank(-ts_std(close/delay(close,1)-1, 60))", "低波动"),
        ("rank(close/delay(close,22)-1)", "动量"),
        ("rank(close/delay(close,21)-1)", "动量"),
        ("rank(-(close/delay(close,22)-1))", "反转"),
        ("rank(-ts_delta(close,21))", "反转"),
        ("rank(-(close/delay(close,10)-1))", "反转"),
        ("rank(1/pb)", "账面市值比"),
        ("rank(-pb)", "市净率"),
        ("rank(-total_mv)", "市值"),
        ("rank(roe)", "ROE"),
    ],
)
def test_classic_is_a_separate_dimension(expr, template):
    out = compare_formula(expr, {})
    assert template in out["classic"]
    assert out["kind"] == "distinct" and out["match"] == ""
    assert not out["redundancy"]


def test_closest_reference_wins_even_when_later():
    expr = "rank(roe)"
    out = compare_formula(expr, {"同序": "roe", "原式": expr, "反向": "-roe"})
    assert out["kind"] == "exact" and out["match"] == "原式" and out["classic"]


@pytest.mark.parametrize(
    "expr",
    [
        "rank(rank(pb))",
        "rank(ts_mean(roe,1))",
        "rank(close+0)",
        "rank(roe*1)",
        "rank(close+pb-pb)",
        "rank(close+0*pb)",
        "rank(close+(roe-roe))",
        "rank(-(-pb))",
        "rank(roe+roe)",
        "ts_mean(roe,+1)",
    ],
)
def test_redundancy_is_reported_without_claiming_economic_results(expr):
    result = compare_formula(expr, {})
    assert result["redundancy"] and all(isinstance(x, str) for x in result["redundancy"])


def test_do_not_condemn_nontrivial_operator_nesting():
    result = compare_formula("rank(ts_mean(rank(roe)*rank(1/pb),5))", {"基线": "rank(1/pb)"})
    assert result == {"kind": "distinct", "match": "", "classic": "", "redundancy": []}


def test_limits_and_powers():
    with pytest.raises(ValueError):
        compare_formula("roe", {str(i): "pb" for i in range(65)})
    assert compare_formula("rank(roe**2)", {"原式": "rank(roe)"})["kind"] == "distinct"
    assert compare_formula("rank(roe**2)", {"原式": "rank(roe**2)"})["kind"] == "exact"


@pytest.mark.parametrize(
    "expr,kind",
    [
        ("rank(roe)**2", "same_order"),
        ("rank(rank(roe)**0.5)", "same_order"),
        ("rank(roe)*rank(roe)", "same_order"),
        ("sign(rank(roe))*rank(roe)", "same_order"),
        ("rank(rank(roe)*sign(rank(roe)))", "same_order"),
        ("-rank(roe)**3", "opposite_order"),
        ("rank(-roe)**2", "opposite_order"),
        ("(-rank(roe))**2", "distinct"),
        ("rank(roe)**0", "distinct"),
        ("rank(roe)**pb", "distinct"),
        ("rank(roe)*sign(rank(pb))", "distinct"),
        ("rank(roe)**2*rank(pb)", "distinct"),
        ("rank(roe)*rank(roe)*rank(pb)", "distinct"),
    ],
)
def test_only_root_strict_order_on_the_same_positive_rank(expr, kind):
    assert compare_formula(expr, {"基准": "rank(roe)"})["kind"] == kind


@pytest.mark.parametrize(
    "expr",
    [
        "rank(roe)**2*rank(pb)",
        "rank(roe)*rank(roe)*rank(pb)",
        "rank(rank(pb)+rank(roe)**2)",
    ],
)
def test_preserve_non_linear_weights_inside_a_combination(expr):
    refs = {"组合": "rank(roe)*rank(pb)", "加总": "rank(roe)+rank(pb)"}
    assert compare_formula(expr, refs)["kind"] == "distinct"


@pytest.mark.parametrize(
    "expr,refs",
    [
        ("rank(close,20)", {}),
        ("rank(close-close)", {}),
        ("rank(roe)", {"错误基线": "delay(close,-5)"}),
    ],
)
def test_invalid_formula_rejected_before_comparison(expr, refs):
    with pytest.raises(ValueError):
        compare_formula(expr, refs)
