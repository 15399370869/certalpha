"""Numerical reference cases use synthetic prices only."""
import json
from unittest.mock import Mock

import pytest

from certalpha.costeer_development import develop, validate
from certalpha.intent_probe import inspect_factor


VOL = "ts_std(close/delay(close,1)-1,20)"
RET = "(close/delay(close,20)-1)"


@pytest.mark.parametrize("family,leg,sign", [
    ("lowvol",VOL,"-"), ("momentum",RET,""), ("reversal",RET,"-"),
])
def test_reference_distinguishes_sign_and_exposes_scores(family, leg, sign):
    good = f"rank({sign}{leg})"
    bad = f"rank({'' if sign else '-'}{leg})"
    def evaluate(expr):
        assert validate(expr,"static")["ok"]
        return inspect_factor(dict(family=family, expected_window=20, expression=expr))
    passed, failed = evaluate(good), evaluate(bad)
    assert passed["allowed"] and not failed["allowed"]
    cases = passed["reference"]["cases"]
    assert len(cases) == 2 and cases[0]["expected_order"] == cases[1]["expected_order"][::-1]
    for case in cases:
        assert case["ordering_ok"] and case["early_nonmissing"] == 0
        assert sorted(case["reference_scores"],key=case["reference_scores"].get,reverse=True) == case["expected_order"]
        assert sorted(case["effective_scores"],key=case["effective_scores"].get,reverse=True) == case["expected_order"]
    assert not failed["reference"]["cases"][0]["ordering_ok"]


def test_window_and_missing_values():
    task = dict(research_intent="过去20日收益波动率越低，选股分数越高")
    def inspect(expr):
        return inspect_factor({**task,"expression":expr})
    assert not inspect("rank(-ts_std(close/delay(close,1)-1,10))")["allowed"]
    # Price-level std has 20 prices after 19 returns, one session too early.
    early = inspect("rank(-ts_std(close,20))")
    assert not early["allowed"] and early["reference"]["cases"][0]["early_nonmissing"] == 3
    late = inspect("delay(rank(-ts_std(close/delay(close,1)-1,20)),1)")
    assert not late["allowed"] and late["reference"]["cases"][0]["first_window_missing"] == 3
    assert inspect("rank(-" + VOL + ")")["reference"]["cases"][0]["first_window_missing"] == 0


def test_real_costeer_corrects_low_volatility_from_numerical_feedback():
    client = Mock()
    good = f"rank(-{VOL})"
    client.chat.return_value = json.dumps({"expression":good})
    result = develop(client,"过去20日收益波动率越低，选股分数越高",f"rank({VOL})","static")
    assert result["accepted"] and result["expression"] == good
    wrong, fixed = result["attempts"]
    assert not wrong["ok"] and fixed["ok"]
    assert wrong["intent_probe"]["reference"]["cases"][0]["effective_scores"] == {"A":1,"B":2,"C":3}
    assert fixed["intent_probe"]["reference"]["cases"][0]["effective_scores"] == {"A":3,"B":2,"C":1}
    assert wrong["reason"] in json.loads(client.chat.call_args.args[1])["开发反馈"][0]["reason"]
    assert result["evaluation"] == "dsl_contract_ast_and_synthetic_reference"
