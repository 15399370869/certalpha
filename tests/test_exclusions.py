# -*- coding: utf-8 -*-
"""排除规则：证券、日期区间及其组合。"""
from types import SimpleNamespace

import pandas as pd
import pytest

from certalpha.exclusions import (parse_exclusions, filter_events, mask_panel)


def test_parse_code_and_ranges():
    assert parse_exclusions("002015")[0].as_dict() == {
        "code": "002015", "start": None, "end": None}
    ex = parse_exclusions("002015@2015-06-26:2015-06-30")[0]
    assert ex.code == "002015"
    assert str(ex.start.date()) == "2015-06-26"
    assert str(ex.end.date()) == "2015-06-30"
    day = parse_exclusions("2015-06-26")[0]
    assert day.code is None
    assert day.start == day.end == pd.Timestamp("2015-06-26")


def test_parse_dict_and_json():
    ex = parse_exclusions({"code": "002015", "start": "2015-06-26",
                           "end": "2015-06-26"})[0]
    assert ex.code == "002015"
    assert parse_exclusions('["600000@2015-01-01:2015-12-31"]')[0].code == "600000"


def test_parse_rejects_bad_input():
    with pytest.raises(ValueError):
        parse_exclusions("abc@2015-06-26")
    with pytest.raises(ValueError):
        parse_exclusions("2015-06-30:2015-06-26")
    assert parse_exclusions("") == []


def test_filter_events_drops_only_matching_rows():
    frame = pd.DataFrame([
        {"code": "002015", "ex_date": "2015-06-26"},
        {"code": "002015", "ex_date": "2016-06-26"},
        {"code": "600000", "ex_date": "2015-06-26"},
    ])
    out = filter_events(frame, parse_exclusions("002015@2015-06-26"))
    assert len(out) == 2
    assert not (out["code"].eq("002015") & out["ex_date"].eq("2015-06-26")).any()


def test_mask_panel_marks_universe_and_tradable():
    idx = pd.date_range("2015-06-24", periods=3)
    cols = ["002015", "600000"]
    universe = pd.DataFrame(True, index=idx, columns=cols)
    tradable = pd.DataFrame(True, index=idx, columns=cols)
    data = pd.concat({"universe_member": universe, "is_tradable": tradable}, axis=1)
    panel = SimpleNamespace(data=data)
    masked = mask_panel(panel, parse_exclusions("002015@2015-06-25:2015-06-25"))
    assert masked == 2
    assert panel.data["universe_member"].loc["2015-06-25", "002015"] == False
    assert panel.data["is_tradable"].loc["2015-06-25", "002015"] == False
    assert panel.data["universe_member"].loc["2015-06-26", "002015"] == True


def test_chat_plan_keeps_exclude():
    from certalpha.chat_workflow import canonical_command
    command = canonical_command({
        "action": "mine_factor", "name": "x", "expression": "rank(close)",
        "hypothesis": "h", "start_date": "2020-01-01", "end_date": "2020-12-31",
        "exclude": ["002015@2015-06-26:2015-06-26"],
    })
    assert command["exclude"] == ["002015@2015-06-26:2015-06-26"]
