"""Recover forecast horizons without rewriting the licensed source or historic panels."""
from pathlib import Path
from hashlib import sha256
import json
import os
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOME = (ROOT/"data_csmar").resolve().parent if ROOT.name.startswith("certalpha_release_") else ROOT
CACHE = HOME / ".runtime" / "forecast_dates"
FIELDS = ("eps_fwd", "rpt_cnt_3m", "report_active_days_90d")
VERSION = "forecast-horizons-v2"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def publish(original, rebuilt, source_sha, cache=CACHE):
    old = sorted(original.glob("*.parquet"))
    if not old or [p.name for p in old] != sorted(p.name for p in rebuilt.glob("*.parquet")):
        raise ValueError("分片不一致")
    cache.mkdir(exist_ok=True, parents=True)
    out = {"schema": VERSION, "source":source_sha, "files":{}, "rows":0, "valid":0}
    for p in old:
        a, b = pd.read_parquet(p), pd.read_parquet(rebuilt/p.name)
        dates = b.pop("Fenddt")
        prior = a.pop("Fenddt")
        if not a.equals(b) or (prior.notna() & prior.ne(dates)).any():
            raise ValueError("原始分片与重建结果不一致 "+p.name)
        n = pd.to_datetime(dates, errors="coerce").notna().sum()
        if not n:
            raise ValueError("没有可核实预测期限")
        out["rows"] += len(dates)
        out["valid"] += int(n)
        tmp = cache/(p.name+".tmp")
        dates.to_frame().to_parquet(tmp,index=False)
        key = digest(tmp)
        tmp.replace(cache/(key+".parquet"))
        out["files"][p.name] = [digest(p), key]
    tmp = cache/"manifest.tmp"
    tmp.write_text(json.dumps(out, indent=2), "utf8")
    tmp.replace(cache/"manifest.json")
    return out


def read(original, cache=CACHE):
    files = sorted(original.glob("*.parquet"))
    if not files:
        raise FileNotFoundError("AF_Forecast")
    meta = cache/"manifest.json"
    rec = json.loads(meta.read_bytes()) if meta.is_file() else {}
    frames, keys = [], []
    for p in files:
        f = pd.read_parquet(p, columns=["Stkcd","ReportID","DeclareDate","Feps","InstitutionID","Fenddt"])
        source = digest(p)
        entry = rec.get("files",{}).get(p.name)
        recovered = None
        if entry and entry[0] == source and rec.get("schema")==VERSION:
            recovered = entry[1]
            if not isinstance(recovered,str) or len(recovered)!=64 or not set(recovered)<=set("0123456789abcdef"):
                raise ValueError("期限文件编号无效")
            side = cache/(recovered+".parquet")
            if digest(side)!=recovered:
                raise ValueError("期限校验失败")
            dates = pd.read_parquet(side)["Fenddt"]
            if len(dates)!=len(f):
                raise ValueError("期限行数异常")
            f["Fenddt"] = dates.to_numpy()
        keys.append([p.name,source,recovered])
        frames.append(f)
    return pd.concat(frames,ignore_index=True),sha256(json.dumps(keys).encode()).hexdigest()


def panels(f, dates, codes):
    """End of day. [t-89, t] calendar days. EPS targets current calendar-year Dec 31."""
    dates = pd.DatetimeIndex(dates)
    codes = [str(c).zfill(6) for c in codes]
    x = f.loc[f.Stkcd.astype(str).isin(codes)].copy()
    x["eff"] = pd.to_datetime(x.DeclareDate, errors="coerce").dt.normalize()
    x["end"] = pd.to_datetime(x.Fenddt.astype("string"),format="%Y-%m-%d",errors="coerce")
    x["Feps"] = pd.to_numeric(x.Feps, errors="coerce").replace([np.inf,-np.inf],np.nan)
    x = x.dropna(subset=["eff","ReportID"])
    x = x[x.ReportID.astype(str).str.strip()!=""]
    by = {code:g for code,g in x.groupby("Stkcd")}
    out = {k:np.full((len(dates),len(codes)),np.nan,dtype="float32") for k in FIELDS}
    for i,c in enumerate(codes):
        g = by.get(c)
        if g is None:
            continue
        # A repeated report never creates a second publication.
        days = g.groupby("ReportID").eff.min().sort_values().values
        for key,d in (("rpt_cnt_3m",days),("report_active_days_90d",np.unique(days))):
            hi = np.searchsorted(d,dates.values,"right")
            lo = np.searchsorted(d,(dates-pd.Timedelta(days=90)).values,"right")
            out[key][:,i] = np.where(hi>0,hi-lo,np.nan)
        # Only the latest forecast per institution in a 90-day window for this year.
        # Same-day conflicting forecasts have no intraday ordering: omit that institution.
        annual = g[g.end.dt.month.eq(12) & g.end.dt.day.eq(31) & g.eff.le(g.end)]
        annual = annual.dropna(subset=["InstitutionID","Feps"])
        if annual.empty:
            continue
        for year,part in annual.groupby(annual.end.dt.year):
            mask = dates.year == year
            if not mask.any():
                continue
            groups = part.groupby(["eff","InstitutionID"]).Feps
            values = groups.min().where(groups.nunique()==1)
            vals = values.unstack().sort_index()
            # Use a sentinel for conflicting latest observations so ffill cannot revive older estimates.
            vals = vals.mask(groups.size().unstack().notna() & vals.isna(), np.inf)
            timeline = vals.index.union(dates[mask]).sort_values()
            seen = pd.DataFrame(np.broadcast_to(vals.index.values[:,None], vals.shape),
                                index=vals.index, columns=vals.columns).where(vals.notna())
            recent = seen.reindex(timeline).ffill().loc[dates[mask]].gt(dates[mask]-pd.Timedelta(days=90),axis=0)
            table = vals.reindex(timeline).ffill().loc[dates[mask]].where(recent).replace(np.inf,np.nan)
            out["eps_fwd"][mask,i] = table.median(axis=1).to_numpy()
    return {k:pd.DataFrame(v,index=dates,columns=codes) for k,v in out.items()}
