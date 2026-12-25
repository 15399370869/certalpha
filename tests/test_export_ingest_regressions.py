"""Regression cases from the December export and ingestion review."""
import io
import json
import sys
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import openpyxl
import pandas as pd
import pytest

from certalpha.export_jq import export_strategy_from_expression, export_strategy
from certalpha.paper_account_management import target_to_close
from certalpha.workspace_events import status_snapshot
from scripts import ingest_csmar as ing


def platform(code):
    ns = {}
    exec(compile(code, "<export>", "exec"), ns)
    day = pd.Timestamp("2020-01-03")
    members = ["B", "A", "C"]
    close = pd.DataFrame([[30., 10., float("nan")]], index=[day], columns=["A","B","C"])
    ns.update(get_index_stocks=lambda index, date: list(members),
              get_close_panel=lambda stocks, count, end_date, fields: {"close":close.reindex(columns=stocks)},
              log=SimpleNamespace(warn=lambda *a: None, info=lambda *a: None))
    return ns, members, SimpleNamespace(previous_date=day)


def test_export_scores_members_and_missing():
    code = export_strategy_from_expression("rank(close)")
    assert "每个因子均已通过" not in code
    ns, members, ctx = platform(code)
    scores = ns["compute_scores"](ctx)
    assert scores["A"] == pytest.approx(2**-.5) and scores["B"] == pytest.approx(-2**-.5)
    assert pd.isna(scores["C"])
    members.reverse()
    pd.testing.assert_series_equal(scores.sort_index(), ns["compute_scores"](ctx).sort_index())
    members.remove("A")
    assert "A" not in ns["compute_scores"](ctx)
    members[:] = ["B"]
    assert ns["compute_scores"](ctx) is None
    ns, _, ctx = platform(export_strategy_from_expression("rank(amount)"))
    assert ns["compute_scores"](ctx) is None


def test_pool_export_scores(tmp_path):
    pool = tmp_path/"pool.jsonl"
    pool.write_text(json.dumps({"spec_json":json.dumps({"factor_id":"test","hypothesis":"test","expression":"rank(close)"})}), encoding="utf8")
    out = tmp_path/"export.py"
    export_strategy(str(pool),str(out))
    ns, _, ctx = platform(out.read_text("utf8"))
    assert ns["compute_scores"](ctx)["B"] == pytest.approx(-2**-.5)


def volume(source, suffix, header, rows):
    w = openpyxl.Workbook()
    for row in [header,header,header,*rows]:
        w.active.append(row)
    buf = io.BytesIO()
    w.save(buf)
    w.close()
    with zipfile.ZipFile(source/(ing.SPEC["TRD_Dalyr"]["stem"]+suffix+ing.TAG+".zip"),"w") as z:
        z.writestr("TRD_Dalyr.xlsx",buf.getvalue())


def test_ingest_publish_and_reject(tmp_path,monkeypatch):
    source=tmp_path/"input";source.mkdir()
    out=tmp_path/"out"
    monkeypatch.setattr(ing,"DL",source)
    monkeypatch.setattr(ing,"OUT",out)
    monkeypatch.setattr(ing,"FLUSH_EVERY",1)
    header=["Stkcd","Trddt","Clsprc","Dnvaltrd"]
    volume(source,"a",header,[["A","2020-01-01",10,1000]])
    volume(source,"b",header[:2]+header[2:][::-1],[["B","2020-01-02",2000,20]])
    def ingest(limit=0):
        return ing.ingest_table("TRD_Dalyr", ing.SPEC["TRD_Dalyr"], limit)
    report=ingest()
    second=out/report["files"][1]["file"]
    assert pd.read_parquet(second).iloc[0]["Clsprc"] == 20
    assert pd.read_parquet(second).iloc[0]["Dnvaltrd"] == 2000
    before={p.name:p.read_bytes() for p in second.parent.iterdir()}
    assert Path(ingest(1)["output_root"]) != out
    volume(source,"b",["Trddt","Clsprc"],[["2020-01-02",99]])
    with pytest.raises(ValueError,match="Stkcd"):ingest()
    assert before=={p.name:p.read_bytes() for p in second.parent.iterdir()}
    volume(source,"b",header,[[None,"2020-01-02",99,122]])
    with pytest.raises(ValueError,match="主键为空"):ingest()
    volume(source,"b",header,[])
    ingest()
    assert not second.exists()


def test_no_data_verify_exit(tmp_path,monkeypatch):
    monkeypatch.setattr(ing,"OUT",tmp_path)
    monkeypatch.setattr(sys,"argv",["ingest","--verify"])
    assert ing.main()==2


def test_receivable_and_old_active_session():
    j={"days":[{"signal_date":"d0","exec_date":"d","targets":[{"instrument":"A","weight":.8}]}],
       "daily":[{"date":"d","equity_cents":10100,"market_value_cents":8000,"cash_cents":2000,"receivable_cents":100}],
       "positions":[{"date":"d","instrument":"A","market_value_cents":8000}]}
    assert target_to_close(j)["stocks"][0]["close"]==pytest.approx(80/101)
    chats=SimpleNamespace(lock=threading.Lock(),sessions={i:{"status":"done" if i else "running"} for i in range(201)})
    snap=status_snapshot(SimpleNamespace(lock=threading.Lock(),runs={}),chats)
    assert snap["active_chats"]==1 and any(row["id"]=="0" for row in snap["chats"])

def test_cli_smoke_keeps_full_table_and_manifest(tmp_path, monkeypatch):
    source = tmp_path / "input"
    source.mkdir()
    out = tmp_path / "full"
    monkeypatch.setattr(ing, "OUT", out)
    volume(source, "a", ["Stkcd", "Trddt", "Clsprc"],
           [["A", "2020-01-01", 10], ["B", "2020-01-01", 20]])
    args = ["ingest", "--tables", "TRD_Dalyr", "--downloads", str(source)]
    monkeypatch.setattr(sys, "argv", args)
    assert ing.main() == 0
    old_manifest = (out / "manifest.json").read_bytes()
    monkeypatch.setattr(sys, "argv", args + ["--limit", "1"])
    assert ing.main() == 0
    assert (out / "manifest.json").read_bytes() == old_manifest
    smoke, = tmp_path.glob("full_smoke_*")
    assert len(pd.read_parquet(smoke / "TRD_Dalyr/2020_p000.parquet")) == 1
    assert len(pd.read_parquet(out / "TRD_Dalyr/2020_p000.parquet")) == 2


def test_market_cap_queries_signal_history(monkeypatch):
    from types import ModuleType
    jq = ModuleType("jqdata")
    calls = []
    jq.valuation = SimpleNamespace(code=SimpleNamespace(in_=lambda _: None), market_cap="cap")
    jq.query = lambda *args: SimpleNamespace(filter=lambda _: None)
    def fundamentals(q, date):
        calls.append(str(date))
        return pd.DataFrame({"code":["A","B"],"market_cap":[20.,10.]})
    jq.get_fundamentals = fundamentals
    monkeypatch.setitem(sys.modules, "jqdata", jq)
    ns, _, ctx = platform(export_strategy_from_expression("rank(total_mv)"))
    ns["get_close_panel"] = lambda *args, **kw: {"close":pd.DataFrame(
        [[10.,20.],[9.,21.]], index=pd.to_datetime(["2020-01-02","2020-01-03"]), columns=["A","B"])}
    result = ns["compute_scores"](ctx)
    assert calls == ["2020-01-02","2020-01-03"]
    assert result["A"] > result["B"] and pd.isna(result["C"])
