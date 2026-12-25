from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.export_joinquant_validation import export_bundle


ROOT = Path(__file__).resolve().parents[1]


def test_joinquant_export_protocol_covers_required_pit_surfaces():
    path = ROOT / "profiles" / "pku_certalpha" / "joinquant_export_protocol_v1.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["price"]["fq"] is None
    assert {"open", "high", "low", "close", "volume", "money", "paused"} <= set(doc["price"]["fields"])
    assert doc["extras"] == ["is_st"]
    assert set(doc["membership_apis"]) == {"get_index_stocks", "get_industry_stocks"}
    assert doc["fundamentals"]["required_date_parameter"] == "asof_date"
    assert doc["listing_api"] == "get_all_securities"
    assert "raw_file_sha256" in doc["required_metadata"]


def test_joinquant_exporter_is_validation_only_and_never_logs_credentials():
    source = (ROOT / "scripts" / "export_joinquant_validation.py").read_text(encoding="utf-8")
    for api in ("get_price", "get_extras", "get_index_stocks",
                "get_industry_stocks", "get_fundamentals", "get_all_securities"):
        assert api in source
    assert '"fq": None' in source
    assert '"research_input_mutated": False' in source
    assert '"credentials_recorded": False' in source
    assert "JQDATA_USER" in source and "JQDATA_PASSWORD" in source
    assert '"password":' not in source
    assert '"JQDATA_PASSWORD":' not in source


class _Field:
    def in_(self, values):
        return ("in", tuple(values))


class _Namespace:
    code = market_cap = pe_ratio = pb_ratio = _Field()
    total_operating_revenue = net_profit = total_assets = total_liability = _Field()


class _Query:
    def filter(self, value):
        self.filter_value = value
        return self


class _FakeJQ:
    __version__ = "fixture-1"
    valuation = income = balance = _Namespace()

    @staticmethod
    def query(*fields):
        assert len(fields) == 8
        return _Query()

    @staticmethod
    def get_price(**params):
        assert params["fq"] is None and params["skip_paused"] is False
        return pd.DataFrame({"time": ["2020-01-02"], "code": ["000001.XSHE"],
                             "open": [10.0], "paused": [0]})

    @staticmethod
    def get_extras(**params):
        assert params["info"] == "is_st"
        return pd.DataFrame({"000001.XSHE": [False]}, index=["2020-01-02"])

    @staticmethod
    def get_index_stocks(index, date):
        return ["000001.XSHE"]

    @staticmethod
    def get_industry_stocks(industry, date):
        return ["000001.XSHE"]

    @staticmethod
    def get_fundamentals(query, date):
        assert getattr(query, "filter_value", None)
        return pd.DataFrame({"code": ["000001.XSHE"], "market_cap": [100.0]})

    @staticmethod
    def get_all_securities(**params):
        return pd.DataFrame({"start_date": ["1991-04-03"], "end_date": ["2200-01-01"]},
                            index=["000001.XSHE"])


def test_joinquant_export_bundle_writes_hashed_raw_files(tmp_path):
    manifest = export_bundle(
        _FakeJQ, securities=["000001.XSHE"], start_date="2020-01-02",
        end_date="2020-01-03", asof_dates=["2020-01-02"],
        indexes=["000905.XSHG"], industries=["J66"], out=tmp_path / "jq")
    assert manifest["credentials_recorded"] is False
    assert manifest["research_input_mutated"] is False
    assert manifest["sdk_version"] == "fixture-1"
    assert len(manifest["raw_files"]) == 6
    assert all(len(item["sha256"]) == 64 for item in manifest["raw_files"])
    assert manifest["derived_validation_files"][0]["rows"] == 2
    saved = json.loads((tmp_path / "jq" / "manifest.json").read_text(encoding="utf-8"))
    assert {item["path"] for item in saved["raw_files"]} == {
        "price_unadjusted.csv", "is_st.csv", "index_members.csv",
        "industry_members.csv", "fundamentals_asof.csv",
        "listing_and_delisting.csv",
    }
    observations = [json.loads(line) for line in
                    (tmp_path / "jq" / "observations_joinquant_price.jsonl")
                    .read_text(encoding="utf-8").splitlines()]
    assert {row["field"] for row in observations} == {"open", "is_suspended"}
    assert all(row["source"] == "JOINQUANT_NATIVE" for row in observations)
    assert all(row["adjustment"] == "raw" for row in observations)
