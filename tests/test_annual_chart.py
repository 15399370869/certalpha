import json
from pathlib import Path
import pytest
from certalpha import annual_chart as m

def fixture(root):
    import pandas as pd
    folder=root/"data_csmar/FIN_PreDisclosure"
    folder.mkdir(parents=True)
    pd.DataFrame([dict(Stkcd="603324",Stknme="盛剑科技",Accper="2025-12-31",Actudt="2026-04-23")]).to_parquet(folder/"2026_p000.parquet")

def test_disclosure_boundary(tmp_path,monkeypatch):
    fixture(tmp_path)
    monkeypatch.setattr(m,"online_citation",lambda *a:pytest.fail("不应访问网络"))
    assert m.lookup(tmp_path,"603324","2026-04-22")["report"] is None
    assert m.lookup(tmp_path,"603324","2026-04-23")["citation"] is None
    assert m.lookup(tmp_path,"603324","2026-04-24")["citation"]["page"]==22

def test_bad_code(tmp_path):
    with pytest.raises(ValueError):m.lookup(tmp_path,"../x","2026-04-23")

def test_missing_pdf_keeps_date(tmp_path,monkeypatch):
    fixture(tmp_path)
    monkeypatch.setattr(Path,"exists",lambda self:False)
    def missing(*a):raise ValueError("no pdf")
    monkeypatch.setattr(m,"online_citation",missing)
    res=m.lookup(tmp_path,"603324","2026-04-24")
    assert res["citation"] is None and res["report"]["day"]=="2026-04-23"

def test_grounded_review(tmp_path,monkeypatch):
    fixture(tmp_path)
    bars=[dict(date="2026-04-"+d,open=10,high=11,low=8,close=9,volume=100) for d in ["22","23","24"]]
    monkeypatch.setattr(m,"history",lambda *a:bars)
    class Model:
        text='{"focus":["filing","after","before"]}'
        def chat(self,*args):return self.text
    model=Model()
    body=dict(code="603324",start=bars[0]["date"],end=bars[-1]["date"],archive=True,displayed=[list(b.values()) for b in bars])
    result=m.review(tmp_path,body,model)
    assert result["cause"] is None and "第 22 页" in result["observations"][0]
    model.text='{"focus":["invented"]}'
    with pytest.raises(ValueError):m.review(tmp_path,body,model)
    body["displayed"][0][1]=99
    with pytest.raises(ValueError):m.review(tmp_path,body,model)
