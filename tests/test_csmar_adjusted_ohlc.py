"""Known-answer checks for same-day adjusted OHLC price relationships."""
import pandas as pd
import pytest

from certalpha import csmar_loader


def test_ohlc_use_same_day_adjustment_factor(monkeypatch):
    raw = pd.DataFrame({
        "Stkcd": ["000001", "000001"], "Trddt": ["2020-01-02", "2020-01-03"],
        "PreClosePrice": [10., 11.], "Clsprc": [11., 9.9],
        "Opnprc": [10.5, 10.8], "Hiprc": [12., 11.], "Loprc": [10., 9.5],
        "Dretwd": [.1, -.1], "Dnshrtrd": [100., 110.], "Dnvaltrd": [1000., 1100.],
        "LimitStatus": [0, 0], "Trdsta": [1, 1],
    })
    monkeypatch.setattr(csmar_loader, "_load_table", lambda *a, **kw: raw.copy())
    monkeypatch.setattr(csmar_loader, "universe_mask_from_events",
                        lambda dates, codes, **kw: pd.DataFrame(True, index=dates, columns=codes))
    bundle = csmar_loader.load_price_bundle("2020-01-01", "2020-01-03")
    code = "000001"
    for i in range(2):
        close = bundle.close.iloc[i][code]
        assert bundle.open_.iloc[i][code] / close == pytest.approx(raw.Opnprc.iloc[i] / raw.Clsprc.iloc[i])
        assert bundle.high.iloc[i][code] / close == pytest.approx(raw.Hiprc.iloc[i] / raw.Clsprc.iloc[i])
        assert bundle.low.iloc[i][code] / close == pytest.approx(raw.Loprc.iloc[i] / raw.Clsprc.iloc[i])
        assert bundle.low.iloc[i][code] <= close <= bundle.high.iloc[i][code]
