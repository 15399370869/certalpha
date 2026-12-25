"""Offline probes for the 2026-12-10 second review. Run with project CPython."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import openpyxl
import pandas as pd
from certalpha.export_jq import export_strategy_from_expression
from certalpha.paper_account_management import target_to_close
from certalpha.workspace_events import status_snapshot, is_busy
from scripts import ingest_csmar as ing


def export_probes():
    code = export_strategy_from_expression("rank(close)", name="临时审查公式")
    ns = {}
    exec(compile(code, "<local-generated-strategy>", "exec"), ns)
    # Mock only the platform-provided data and order functions. No platform access.
    day = pd.Timestamp("2020-01-03")
    close = pd.DataFrame([[8.]], columns=["510300.XSHG"], index=[day])
    ns.update(g=SimpleNamespace(panels={"close":close}), _build_total_mv=lambda *_: None,
              log=SimpleNamespace(info=lambda *a:None,warn=lambda *a:None))
    ctx = SimpleNamespace(previous_date=day, portfolio=SimpleNamespace(positions={}))
    weights = {}
    ns.update(_tradable=lambda *a: True,_order_to_target_percent=lambda c,s,w: weights.update({s:w}))
    score = ns["compute_scores"](ctx).dropna().to_dict()
    ns["_execute_impl"](ctx)
    # Simulate the next index membership. The initial panel contains A but not C.
    ns.update(STOCK_POOL="000300.XSHG",get_index_stocks=lambda *a,**kw:["B","C"],
              g=SimpleNamespace(panels={"close":pd.DataFrame([[30.,10.]],columns=["A","B"],index=[day])}))
    unequal_scores=ns["compute_scores"](ctx).dropna().to_dict()
    observed=list(unequal_scores)
    control=ns["g"].panels["close"].rank(axis=1)
    control=control.sub(control.mean(axis=1),axis=0).div(control.std(axis=1)+1e-12,axis=0).iloc[-1].to_dict()
    money = {}
    exec(compile(export_strategy_from_expression("rank(amount)"), "<local-amount>", "exec"), money)
    money.update(g=SimpleNamespace(panels={"close":pd.DataFrame([[1.,1.]],index=[day],columns=["A","B"]),
                "volume":pd.DataFrame([[100.,1.]],index=[day],columns=["A","B"])}), _build_total_mv=lambda *_:None)
    return {"unconfirmed_expression_header_claims_strict_confirmation":"每个因子均已通过" in code and "严格确认" in code,
            "default_score":score,"mock_order_targets":weights,"current_index_members":ns["_resolve_pool"](ctx),
            "scored_columns_after_index_change":observed,"two_distinct_prices_scores":unequal_scores,"explicit_row_alignment_control":control,"scores_for_missing_money":money["compute_scores"](ctx).dropna().to_dict()}


def workbook(folder, name, header, rows):
    w=openpyxl.Workbook(); s=w.active
    for row in [header,header,header,*rows]: s.append(row)
    buf=io.BytesIO();w.save(buf);w.close()
    with zipfile.ZipFile(folder/(name+ing.TAG+".zip"),"w") as z:z.writestr("TRD_Dalyr.xlsx",buf.getvalue())


def ingestion_probes(tmp):
    source=tmp/"input";source.mkdir()
    spec=ing.SPEC["TRD_Dalyr"]
    def write(name,head,rows):workbook(source,spec["stem"]+name,head,rows)
    def parquet_names(out):return sorted((out/"TRD_Dalyr").glob("*.parquet"))
    def ingest(out,limit=0):
        with patch.object(ing,"DL",source),patch.object(ing,"OUT",out),patch.object(ing,"FLUSH_EVERY",2),contextlib.redirect_stdout(io.StringIO()):
            return ing.ingest_table("TRD_Dalyr",spec,limit)
    head=["Stkcd","Trddt","Clsprc","Dnvaltrd"]
    write("01",head,[["A","2020-01-02",10,1000],["B","2020-01-02",20,2000],["C","2020-01-02",30,3000]])
    out=tmp/"partitions";ingest(out);smoke=ingest(out,1)
    stale=[p.name for p in parquet_names(out) if p.name not in {Path(f["file"]).name for f in smoke["files"]}]
    rows_on_disk=sum(len(pd.read_parquet(p)) for p in parquet_names(out))
    write("01",["Trddt","Clsprc"],[["2020-01-02",10],["2020-01-02",20]])
    missing=ingest(tmp/"missing")
    write("01",head,[["A","2020-01-02",10,1000]])
    write("02",["Stkcd","Trddt","Dnvaltrd","Clsprc"],[["B","2020-01-02",2000,20]])
    out=tmp/"swapped";ingest(out);second=pd.read_parquet(parquet_names(out)[0]).iloc[1]
    verify_out=tmp/"empty-verify"
    with patch.object(ing,"OUT",verify_out),patch.object(ing,"DL",source),patch.object(sys,"argv",["ingest_csmar.py","--verify"]),contextlib.redirect_stdout(io.StringIO()):
        verify_exit=ing.main()
    verdicts=[v["verdict"] for v in json.loads((verify_out/"manifest.json").read_text("utf8"))["assertions"].values()]
    return {"empty_verify_exit":verify_exit,"empty_verify_verdicts":verdicts,"smoke_manifest_rows":smoke["rows_kept"],"rows_read_by_directory_glob":rows_on_disk,
            "stale_parts":stale,"missing_key_input":2,"missing_key_kept":missing["rows_kept"],"marked_duplicate":missing["rows_dup"],
            "second_source_close":20,"second_source_turnover":2000,"stored_close":float(second["Clsprc"]),"stored_turnover":float(second["Dnvaltrd"])}


def account_and_stream():
    j={"days":[{"signal_date":"2020-01-02","exec_date":"2020-01-03","targets":[{"instrument":"A","weight":0.8}]}],
       "daily":[{"date":"2020-01-03","market_value_cents":8000,"cash_cents":2000,"equity_cents":10000}],
       "positions":[{"date":"2020-01-03","instrument":"A","market_value_cents":8000}]}
    before=target_to_close(j)
    j["daily"][0].update(receivable_cents=100,equity_cents=10100)
    runner=SimpleNamespace(lock=threading.Lock(),runs={})
    chats=SimpleNamespace(lock=threading.Lock(),sessions={str(i):{"status":"running" if i==0 else "done"} for i in range(201)})
    snap=status_snapshot(runner,chats)
    return {"target_visible_without_receivable":bool(before),"target_visible_with_receivable":bool(target_to_close(j)),
            "global_busy":is_busy(runner,chats),"running_chats_in_status_stream":sum(c["status"]=="running" for c in snap["chats"])}


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as d:
        print(json.dumps({"export":export_probes(),"ingestion":ingestion_probes(Path(d)),"account_and_stream":account_and_stream()},ensure_ascii=False,indent=2))
