"""Impact cost evidence must use observed t-close information, including warmup."""
import numpy as np
import pandas as pd
import pytest

from certalpha import portfolio_execution as pe
from certalpha.execution_core import _impact_bps
from certalpha.trade_journal import validate_journal
from test_portfolio_execution_layer import _panel


def run(monkeypatch, offset, *, flat=False, split=False, missing_amount=False):
    scores, panel = _panel(16, 12)
    code = "000001"
    if flat:
        for field in ("open", "high", "low", "close"):
            panel[field, code] = 20.
    if split:
        # Same economic price, raw quotation halves at the first signal.
        panel.loc[panel.index[offset]:, ("adjustment_factor", code)] = 2.
    if flat:
        panel["amount", code] = (panel["close", code] / panel["adjustment_factor", code].astype(float)
                                 * panel["volume", code].astype(float))
    if missing_amount:
        panel.loc[panel.index[:2], ("amount", code)] = 0.
    seen = []
    original = pe.run_day

    def record(*args, **kwargs):
        if not seen:
            seen.append((kwargs["liquidity"][code], kwargs["policy"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(pe, "run_day", record)
    out = pe.run_portfolio_execution(scores.iloc[offset:], panel.iloc[offset:],
        corporate_actions=[], history_panel=panel.iloc[:offset], top_n=1, capital_cny=1_000_000)
    journal = out["trade_journal"]
    validate_journal(journal)
    assert journal["identity"]["impact_input_version"] == pe.IMPACT_INPUT_VERSION
    assert journal["identity"]["cost_hash"] == pe.execution_campaign_identity(
        panel.iloc[offset:], top_n=1, capital_cny=1_000_000)["identity"]["cost_hash"]
    audit = out["execution"]["impact_history"]
    assert sum(f["impact_cents"] for f in audit["short_history_fills"]) / 100 == audit["short_history_impact_cny"]
    assert sum(f["impact_cents"] for d in journal["days"] for f in d["fills"]) / 100 == out["cost_detail"]["impact_cny"]
    return seen[0], audit, journal["days"][0]["fills"][0]


def test_five_closes_four_returns_charge_cap_on_actual_fills(monkeypatch):
    (liq, policy), audit, fill = run(monkeypatch, 4)
    assert liq.history_days == 4
    assert _impact_bps(policy, liq, 100000) == policy.impact_cap_bps == 100
    assert fill["impact_cents"] > 0
    assert audit["short_history_fill_count"] == 1
    row, = audit["short_history_fills"]
    assert (row["amount_obs"], row["return_obs"]) == (5, 4)
    assert row["exec_date"] == fill["exec_date"] and row["impact_cents"] == fill["impact_cents"]


def test_five_observed_returns_can_be_genuinely_flat(monkeypatch):
    (liq, policy), audit, fill = run(monkeypatch, 5, flat=True)
    assert liq.history_days == 5 and liq.sigma20 == 0
    assert _impact_bps(policy, liq, 100000) == 0
    assert fill["impact_cents"] == audit["short_history_fill_count"] == 0


def test_ex_date_at_history_boundary_preserves_raw_fills(monkeypatch):
    (liq, _), audit, fill = run(monkeypatch, 5, flat=True, split=True)
    assert liq.sigma20 == 0 and liq.history_days == 5
    assert fill["ref_price_cents"] == 1000 and fill["impact_cents"] == 0
    assert audit["short_history_fill_count"] == 0


def test_short_amount_history_also_caps_with_known_volatility(monkeypatch):
    (liq, policy), audit, fill = run(monkeypatch, 5, missing_amount=True)
    assert liq.history_days == 4 and liq.sigma20 > 0
    assert _impact_bps(policy, liq, 100000) == policy.impact_cap_bps
    row = audit["short_history_fills"][0]
    assert (row["amount_obs"], row["return_obs"]) == (4, 5)
    assert fill["impact_cents"] > 0


def test_no_bridging_missing_quotes_or_using_future_data():
    dates = pd.bdate_range("2022-02-01", periods=26)
    close = pd.DataFrame({"A": 10 + np.arange(26, dtype=float)}, index=dates)
    cash = close * 1000
    close.iloc[6] = np.nan
    before = pe._impact_inputs(close, cash, cash, dates[:23])
    close.iloc[23:] *= 100
    cash.iloc[23:] *= 100
    after = pe._impact_inputs(close, cash, cash, dates[:23])
    for a, b in zip(before, after):
        np.testing.assert_allclose(a, b, equal_nan=True)
    adv, shares, sigma, n_cash, n_ret = before
    assert n_cash[-1, 0] == 20 and n_ret[-1, 0] == 18
    expected = close.iloc[2:23, 0].pct_change(fill_method=None).std()
    assert sigma.iloc[-1, 0] == pytest.approx(expected)
    assert np.isnan(sigma.iloc[4, 0])


def test_legacy_diagnostic_discloses_missing_impact_and_uses_warmup():
    from certalpha.orchestrator import platform_style_metrics
    dates = pd.bdate_range("2022-01-03", periods=52)
    x = pd.DataFrame(np.tile(np.arange(1., 21.), (52, 1)), index=dates)
    panel = pd.concat(dict(open=x, close=x, amount=x*100000), axis=1)
    direct = platform_style_metrics(x.iloc[20:], panel.iloc[20:], top_n=3)
    warm = platform_style_metrics(x.iloc[20:], panel.iloc[20:], top_n=3, history_panel=panel.iloc[:20])
    assert direct["impact_short_history_legs"] == 3
    assert direct["impact_mean_bps"] is None
    assert direct["impact_charged_mean_bps"] == direct["impact_cap_bps"]
    assert direct["total_ret"] < warm["total_ret"]
    assert warm["impact_short_history_legs"] == 0
    with pytest.raises(ValueError, match="严格早于"):
        platform_style_metrics(x.iloc[20:], panel.iloc[20:], top_n=3, history_panel=panel)
