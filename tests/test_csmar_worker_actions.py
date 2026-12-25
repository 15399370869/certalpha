from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd

from scripts._ws_run_factor import _real_panel


def test_worker_queries_actions_for_entire_pit_roster(monkeypatch):
    dates = pd.to_datetime(["2016-01-04", "2016-01-05"])
    codes = ["000001", "000002"]
    frame = pd.DataFrame([[1, None], [2, 3]], index=dates, columns=codes)
    panel = pd.concat(dict.fromkeys(["open", "close", "high", "low", "volume", "amount"], frame), axis=1)
    pit = SimpleNamespace(data=panel, field=panel.__getitem__,
                          bundle=SimpleNamespace(codes=codes[:1], meta={}),
                          metadata=dict(source="CSMAR", query_hash="q", contract_hash="c",
                                        universe_type="point_in_time"))
    event = {"instrument": codes[1], "ex_date": "2016-01-05"}
    actions = Mock(return_value={"rows": [event], "metadata": {
        "source": "CSMAR/CD_Dividend", "data_anchor": "test"}})
    monkeypatch.setattr("certalpha.csmar_loader.csmar_available", lambda: True)
    monkeypatch.setattr("certalpha.pit_data.get_panel", lambda **kwargs: pit)
    monkeypatch.setattr("certalpha.pit_data.get_corporate_actions", actions)
    bundle, _, info = _real_panel(data_source="csmar", expression="rank(close)")
    actions.assert_called_once_with(codes=codes, start="2016-01-04", end="2016-01-05")
    assert bundle.codes == codes and bundle.corporate_actions == [event]
    assert info["stocks"] == 2 and info["corporate_action_rows"] == 1
