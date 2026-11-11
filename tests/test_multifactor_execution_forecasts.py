import json
import sys

import pandas as pd
import pytest

from certalpha.multifactor_runner import file_hash
from scripts.build_multifactor_execution_forecasts import build_forecasts, main


def panel_fixture():
    dates = pd.bdate_range("2024-01-02", periods=9)
    codes = ["000001", "000002"]
    states = {
        "is_listed": True, "is_delisted": False, "is_suspended": False,
        "has_market_row": True, "universe_member": True,
    }
    fields = {name: pd.DataFrame(value, index=dates, columns=codes)
              for name, value in states.items()}
    fields["amount"] = pd.DataFrame(10_000_000., index=dates, columns=codes)
    fields["universe_member"].iloc[6, 0] = False
    fields["is_suspended"].iloc[6, 1] = True
    fields["amount"].iloc[6, 1] = float("nan")
    return pd.concat(fields, axis=1)


PARAMETERS = dict(capital_cny=10_000_000., participation_rate=.05,
                  linear_cost_bps=4., impact_bps_at_capacity=10.)


def test_forecasts_have_causal_history_and_directional_limits():
    panel = panel_fixture()
    frames, coverage = build_forecasts(panel, **PARAMETERS)
    sell = frames["trade:sell_capacity"]
    buy = frames["trade:buy_capacity"]
    assert sell.iloc[:4].eq(0).all().all()
    assert sell.iloc[4, 0] == pytest.approx(.05)
    assert buy.iloc[6, 0] == 0 < sell.iloc[6, 0]
    assert buy.iloc[6, 1] == sell.iloc[6, 1] == 0
    assert frames["trade:quadratic_cost"].iloc[4, 0] == pytest.approx(.02)
    assert coverage["tradable_cells_without_capacity"] == 8
    panel.loc[panel.index[-2]:, ("amount", "000001")] = 80_000_000
    changed, _ = build_forecasts(panel, **PARAMETERS)
    for key, frame in frames.items():
        pd.testing.assert_frame_equal(changed[key].iloc[:-2], frame.iloc[:-2])


def test_unexplained_gap_is_rejected():
    panel = panel_fixture()
    panel.loc[panel.index[4], ("amount", "000001")] = float("nan")
    with pytest.raises(ValueError, match="成交额缺失"):
        build_forecasts(panel, **PARAMETERS)


def test_command_publishes_receipt_with_verifiable_forecasts(tmp_path, monkeypatch):
    from pathlib import Path

    source = tmp_path / "panel.parquet"
    panel_fixture().to_parquet(source)
    output = tmp_path / "forecasts"
    monkeypatch.setattr(sys, "argv", [
        "build_multifactor_execution_forecasts", "--panel", str(source),
        "--output", str(output), "--data-version", "test-source",
        "--capital-cny", "10000000", "--participation-rate", ".05",
        "--linear-cost-bps", "4", "--impact-bps-at-capacity", "10",
    ])
    main()
    receipt = json.loads((output / "receipt.json").read_text(encoding="utf8"))
    assert receipt["source_sha256"] == file_hash(source)
    expected, _ = build_forecasts(panel_fixture(), **PARAMETERS)
    for key, frame in expected.items():
        path = Path(receipt["inputs"][key])
        assert file_hash(path) == receipt["sha256"][key]
        pd.testing.assert_frame_equal(pd.read_parquet(path), frame, check_freq=False)
    with pytest.raises(FileExistsError):
        main()
