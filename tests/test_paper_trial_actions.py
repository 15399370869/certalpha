"""Only the exact same-basis issuer record may resolve this diagnostic conflict."""
import pandas as pd
import pytest

from certalpha import paper_trial_actions as actions, pit_data


def _pair():
    common = dict(Stkcd="600016", Finyear=2017., Schedu=3., Ddadt="2018-06-29",
                  Regdt="2018-07-04", Exdistdt="2018-07-05", DistributionBaseShares=36485348752.,
                  Perspt=None, Trfojb="登记在册的本公司全体A股股东。")
    transfer = dict(common, Disye=2., Rank=1., Annocont="10转增2股", Pertran=.2, Atperdiv=None, Btperdiv=None,
                    Paydt="2018-07-06", Divdt=None)
    cash = dict(common, Disye=3., Rank=2., Annocont="10股派0.9元(含税)", Pertran=None, Atperdiv=.09, Btperdiv=.09,
                Paydt=None, Divdt="2018-07-05")
    return pd.DataFrame([cash, transfer])


@pytest.fixture
def pair(monkeypatch):
    frame = _pair()
    monkeypatch.setattr("certalpha.csmar_loader._load_table", lambda *a, **k: frame.copy())
    monkeypatch.setattr("certalpha.csmar_loader.csmar_data_anchor", lambda: "fixture")
    monkeypatch.setattr("certalpha.action_supplements.apply_action_supplements", lambda rows, root: (rows, {}))
    return frame


def test_independent_action_is_bound_to_issuer_and_both_legs(pair):
    before = pair.copy()
    kwargs = dict(codes=["600016"], start="2018-07-05", end="2018-07-05")
    with pytest.raises(ValueError, match="multiple same-day distributions"):
        pit_data.get_corporate_actions(**kwargs)
    result = actions.load_actions(**kwargs)
    [row] = result["rows"]
    assert row["cash_dividend_per_share"] == 0.09 and row["source_rows"] == 2
    assert row["split_numerator"] == 6 and row["split_denominator"] == 5
    assert not row["strict_settlement_ready"]
    proof = result["metadata"]["reconciliation"]
    assert len(proof["source_rows"]) == 2 and proof["source_sha256"] == actions._SHA256
    pd.testing.assert_frame_equal(pair, before)
    with pytest.raises(ValueError, match="multiple same-day distributions"):
        pit_data.get_corporate_actions(**kwargs)


@pytest.mark.parametrize("field,bad", [("DistributionBaseShares", 10), ("Disye", 2), ("Trfojb", "非股东"),
                         ("Atperdiv", .12), ("Divdt", "2018-07-04"), ("Rank", 3), ("Regdt", "2018-07-03")])
def test_mismatched_legs_are_refused(pair, field, bad):
    pair.loc[0, field] = bad
    with pytest.raises(ValueError, match="600016"):
        actions.load_actions(["600016"], "2018-07-04", "2018-07-06")


def test_damaged_notice_or_missing_leg_refused(pair, monkeypatch, tmp_path):
    fake = tmp_path/"damaged.pdf"
    fake.write_bytes(b"test")
    with monkeypatch.context() as ctx:
        ctx.setattr(actions, "_NOTICE", fake)
        with pytest.raises(ValueError, match="指纹"):
            actions.load_actions(["600016"], "2018-07-04", "2018-07-06")
    pair.drop(index=1, inplace=True)
    with pytest.raises(ValueError, match="未同时匹配"):
        actions.load_actions(["600016"], "2018-07-04", "2018-07-06")


def test_unrelated_same_day_conflicts_blocked(pair):
    pair.loc[:, "Stkcd"] = "600017"
    with pytest.raises(ValueError, match="multiple same-day distributions"):
        actions.load_actions(["600017"], "2018-07-04", "2018-07-06")
