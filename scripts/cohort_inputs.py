"""Bind the development panel, event shards and the verified forecast horizon sidecars."""
from dataclasses import dataclass
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from certalpha import forecast_dates
from certalpha.factor_diagnostics import Period
from certalpha.research_cohorts import DEVELOPMENT, VALIDATION, SEARCH, LATER, events
from certalpha.search_evidence_journal import digest
from run_bounded_factor_research import P, inputs, load, sha
from research_sources import fingerprints as extra_inputs, report_counts, EXTRA

RAW = ROOT/"data_csmar"
YEARS = range(2018,2024)
SCHEMAS = {
    "FIN_F_ForecFin":["StockCode","AccPeriod","PubliDate","ForecFinReportType"],
    "FIN_PreDisclosure":["Stkcd","Accper","Actudt"],
    "STK_INDUSTRYCLASS":["Symbol","IndustryClassificationName","IndustryCode","ImplementDate"],
    "TRD_Dalyr":["Stkcd","Trddt","Dsmvtll"],
    "AF_Forecast":["Stkcd","DeclareDate","Rptdt","InstitutionID","ReportID","Feps","Fenddt"],
}


@dataclass
class Sample:
    bucket: int
    period: Period
    sector: pd.DataFrame
    cap: pd.DataFrame
    news: dict

    def coverage(self):
        z = self.period
        eligible = z.eligible.loc[z.ix]
        fields = dict(sector=self.sector,market_cap=self.cap,report_history=z.data["rpt_cnt_3m"],**self.news)
        payload = {k:int(v.where(eligible).count().sum()) for k,v in fields.items()}
        return dict(bucket=self.bucket, start=str(z.start.date()), end=str(z.end.date()),
                    stocks=len(eligible.columns), stock_hash=digest(list(eligible.columns)),
                    eligible=int(eligible.sum().sum()), observations=payload)


def shards(name,year):
    files = sorted((RAW/name).glob(f"{year}_p*.parquet"))
    if not files:
        raise ValueError(f"missing {name} {year}")
    return files


def _sidecar(file,meta):
    entry = meta["files"].get(file.name)
    if not entry or meta["schema"]!=forecast_dates.VERSION or entry[0]!=sha(file):
        raise ValueError("unbound forecast horizon "+file.name)
    key = entry[1]
    if not isinstance(key,str) or len(key)!=64 or not set(key)<=set("0123456789abcdef"):
        raise ValueError("invalid forecast sidecar key")
    side = forecast_dates.CACHE/(key+".parquet")
    if sha(side)!=key:
        raise ValueError("forecast horizon checksum mismatch")
    return side


def bind_inputs():
    files = {**inputs(),**extra_inputs()}
    meta = json.loads((forecast_dates.CACHE/"manifest.json").read_bytes())
    for name in SCHEMAS:
        for year in range(2016 if name=="STK_INDUSTRYCLASS" else YEARS.start,YEARS.stop):
            for p in shards(name,year):
                files[p.relative_to(ROOT).as_posix()] = sha(p)
                if name=="AF_Forecast":
                    side = _sidecar(p,meta)
                    files["forecast_dates/"+p.name] = side.stem
    return dict(panel=P.name,files=files,horizons=forecast_dates.VERSION,clock=events.RULES,
                pandas=pd.__version__,numpy=np.__version__)


def _frames(name,years,codes):
    fields = SCHEMAS[name]
    parts = []
    if name=="AF_Forecast":
        meta = json.loads((forecast_dates.CACHE/"manifest.json").read_bytes())
    for year in years:
        for path in shards(name,year):
            if name=="AF_Forecast":
                # Preserve physical row order until the sidecar is joined.
                data = pd.read_parquet(path,columns=fields)
                target = pd.read_parquet(_sidecar(path,meta),columns=["Fenddt"]).Fenddt
                if len(target)!=len(data):
                    raise ValueError("forecast horizon row mismatch")
                data["Fenddt"] = target.to_numpy()
                data = data[data.Stkcd.isin(codes)]
            else:
                data = pd.read_parquet(path,columns=fields,filters=[(fields[0],"in",list(codes))])
            parts.append(data)
    out = pd.concat(parts,ignore_index=True)
    if out.empty:
        raise ValueError("no matching source rows: "+name)
    return out


def _market(data):
    data = data.copy()
    data["date"] = events.day(data.Trddt)
    data["cap"] = pd.to_numeric(data.Dsmvtll,errors="coerce")
    g = data.groupby(["date","Stkcd"]).cap
    return g.min().where((g.nunique()==1)&(g.count()==g.size())).unstack()


def read_sample(bucket,dates=SEARCH):
    """Load a single specified stock cohort. Callers control the freeze boundary."""
    dates=tuple(dates)
    if type(bucket) is not int or not ((dates==SEARCH and bucket in (*DEVELOPMENT,*VALIDATION))
                                       or (dates==LATER and bucket==1)):
        raise ValueError("unregistered stock group or dates")
    start,end = dates
    warmup = str((pd.Timestamp(start)-pd.Timedelta(days=120)).date())
    data = load(warmup,end,bucket=bucket)
    base = data["close"]
    codes,grid = base.columns,base.index
    if not len(codes) or any(int(c)%17!=bucket for c in codes):
        raise ValueError("wrong stock cohort")
    extra={}
    for key in EXTRA:
        x = pd.read_parquet(P/"panel_train"/f"{key}.parquet",columns=list(codes)).loc[warmup:end]
        extra[key] = x.where(np.isfinite(x)&x.gt(0))
    valid = extra["high"].ge(extra["low"])
    for key in ("high","low"):
        extra[key] = extra[key].where(valid)
    first,last = int(warmup[:4]),int(end[:4])
    edition = 2016 if dates==SEARCH else 2021
    sectors = _frames("STK_INDUSTRYCLASS",range(edition,last+1),codes)
    sector = events.sector_history(sectors,grid,codes,edition)
    cap = _market(_frames("TRD_Dalyr",range(first,last+1),codes)).reindex_like(base)
    cap = cap.where(np.isfinite(cap)&cap.gt(0))
    years = range(YEARS.start,last+1)
    reports = _frames("AF_Forecast",years,codes)
    reports = reports.loc[events.report_day(reports).lt(grid[-1])].copy()
    extra["rpt_cnt_3m"] = report_counts(reports,grid,codes)
    forecasts = _frames("FIN_F_ForecFin",years,codes)
    filings = _frames("FIN_PreDisclosure",years,codes)
    news = dict(guidance=events.pulses(events.guidance(forecasts),grid,codes),
                filing=events.pulses(events.filings(filings),grid,codes),
                revision=events.pulses(events.revisions(reports),grid,codes,forecast=True))
    z = Period({**data,**extra},start,end)
    z.panel = pd.concat([z.panel,pd.concat(extra,axis=1)],axis=1)
    return Sample(bucket,z,sector,cap,news)
