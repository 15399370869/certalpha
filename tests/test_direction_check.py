"""假设-公式方向检查(方案 §3.3) — 含验收用例 1: 反转假设×正向公式必须冲突。"""
from certalpha.direction_check import check_direction

# 真实案例因子(08 论文证据链): 反转型结构
REVERSAL_EXPR = "rank(-((close/delay(close,1)-1)*(volume/ts_mean(volume,20))))"


def test_case1_reversal_claim_vs_momentum_formula_conflicts():
    # 验收用例1: 假设写反转, 公式却正向(ts_delta 无负号)选高收益 → 必须修订
    d = check_direction("rank(ts_delta(close,20))",
                        mechanism="短期反转效应, 过度反应后均值回复",
                        hypothesis="超跌反弹", expected_sign="positive")
    assert d["verdict"] == "conflict"
    assert any("冲突" in r for r in d["reasons"])


def test_reversal_with_variable_volume_weight_needs_human():
    d = check_direction(REVERSAL_EXPR,
                        mechanism="overreaction to information → reversal",
                        hypothesis="放量过度反应后反转", expected_sign="positive")
    assert d["verdict"] == "needs_human"


def test_momentum_claim_with_momentum_formula_passes():
    d = check_direction("rank(ts_delta(close, 60))",
                        mechanism="动量延续效应", expected_sign="positive")
    assert d["verdict"] == "pass"


def test_no_info_is_never_auto_pass():
    # 语义无法判定 → 待人工确认, 不许模型自签通过
    d = check_direction("rank(volume/ts_mean(volume,20))",
                        mechanism="量价背离", hypothesis="")
    assert d["verdict"] == "needs_human"


def test_negative_sign_without_inversion_words_needs_human():
    d = check_direction("rank(ts_delta(close,20))",
                        mechanism="动量延续", expected_sign="negative")
    assert d["verdict"] == "needs_human"


def test_negative_sign_with_short_words_passes():
    d = check_direction("rank(ts_delta(close,20))",
                        mechanism="动量延续, 做空腿使用", expected_sign="negative")
    assert d["verdict"] == "pass"


def test_ambiguous_text_needs_human():
    d = check_direction("rank(ts_delta(close,20))",
                        mechanism="既有动量也有反转", expected_sign="positive")
    assert d["verdict"] == "needs_human"


def test_mixed_sign_terms_needs_human():
    d = check_direction("rank(ts_delta(close,20) - ts_delta(close,60))",
                        mechanism="动量", expected_sign="positive")
    assert d["verdict"] == "needs_human"


def test_returns_structure_on_syntax_error():
    d = check_direction("rank(((", mechanism="反转")
    assert d["verdict"] == "needs_human"


def test_unsafe_transformations_do_not_receive_automatic_direction_pass():
    for expr in ("rank(abs(ts_delta(close,20)))", "rank(ts_delta(volume,20))",
                 "rank(close / delay(volume,1) - 1)",
                 "rank(ts_delta(close,20) * volume)"):
        d = check_direction(expr, mechanism="动量", expected_sign="positive")
        assert d["verdict"] == "needs_human", (expr, d)


def test_price_return_and_constant_sign_still_supported():
    assert check_direction("rank(close/delay(close,5)-1)",
        mechanism="动量", expected_sign="positive")["verdict"] == "pass"
    assert check_direction("rank(-2 * ts_delta(close,5))",
        mechanism="反转", expected_sign="positive")["verdict"] == "pass"


if __name__ == "__main__":
    # run_all 直跑入口: pytest 执行 + 末行 JSON 汇总 {passed,total,status}
    import json as _json
    import sys as _sys

    import pytest as _pytest

    class _Counter:
        def __init__(self):
            self.total = 0
            self.passed = 0

        def pytest_collection_finish(self, session):
            self.total = len(session.items)

        def pytest_runtest_logreport(self, report):
            if report.when == "call" and report.passed:
                self.passed += 1

    _c = _Counter()
    _rc = _pytest.main(
        [__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
        plugins=[_c],
    )
    _ok = int(_rc) == 0 and _c.total > 0 and _c.passed == _c.total
    print(_json.dumps({"passed": _c.passed, "total": _c.total,
                       "status": "pass" if _ok else "fail"}))
    _sys.exit(0 if _ok else 1)

