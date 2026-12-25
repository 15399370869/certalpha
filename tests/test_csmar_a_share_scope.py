"""Known-answer checks for daily CSMAR market-type filtering."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_pku_csmar_data import apply_a_share_scope


def test_filters_b_shares_and_unknowns_per_day_without_filling():
    dates = pd.date_range("2023-01-01", periods=2)
    cols = ["a", "b", "unknown", "changes_type"]
    types = pd.DataFrame([[1, 2, np.nan, 8], [4, 8, 99, 16]], index=dates, columns=cols)
    close = pd.DataFrame(10., index=dates, columns=cols)
    flag = pd.DataFrame(True, index=dates, columns=cols)
    got = apply_a_share_scope({"market_type": types, "close": close,
                               "universe_member": flag, "is_tradable": flag})
    assert got["close"].notna().to_numpy().tolist() == [[True, False, False, False],
                                                         [True, False, False, True]]
    assert got["universe_member"].to_numpy().tolist() == [[True, False, False, False],
                                                           [True, False, False, True]]
    assert got["is_tradable"].equals(got["universe_member"])
    pd.testing.assert_frame_equal(got["market_type"], types)


def test_axis_mismatch_fails_closed():
    types = pd.DataFrame([[1]], columns=["a"])
    with pytest.raises(ValueError, match="未对齐"):
        apply_a_share_scope({"market_type": types, "close": pd.DataFrame([[1]], columns=["b"])})
