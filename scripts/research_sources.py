"""Read only development inputs. Neither date alone permits same-day use."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_bounded_factor_research import P, load, sha
from certalpha.factor_diagnostics import Period
from certalpha.holdout import MINING_END

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_csmar" / "AF_Forecast"
EXTRA = ("high","low","amount")
YEARS = range(2018,2024)
CLOCK = "max(DeclareDate,Rptdt) in [T-90,T); require both dates"


def shards(year):
    files = sorted(RAW.glob(f"{year}_p*.parquet"))
    if not files:
        raise ValueError(f"missing report year {year}")
    return files


def fingerprints():
    known = {r["rel"]:r["sha256"] for r in json.loads((P/"manifest.json").read_bytes())["files"]}
    files = {}
    for k in EXTRA:
        name = f"panel_train/{k}.parquet"
        files[name] = sha(P/name)
        if files[name]!=known[name]:
            raise ValueError("changed market field "+k)
    for year in YEARS:
        for f in shards(year):
            files[f.relative_to(ROOT).as_posix()] = sha(f)
    return files


def report_counts(frame, dates, codes):
    """Count distinct original publications in [T-90, T). Unknown before first report."""
    disclosed = pd.to_datetime(frame["DeclareDate"],errors="coerce").dt.normalize()
    authored = pd.to_datetime(frame["Rptdt"],errors="coerce").dt.normalize()
    effective = disclosed.where(disclosed.ge(authored),authored).where(disclosed.notna() & authored.notna())
    ids = frame["ReportID"].astype("string").str.strip()
    x = pd.DataFrame(dict(code=frame["Stkcd"], key=ids, day=effective)).dropna()
    x = x[x.code.isin(codes) & x.key.ne("") & x.day.lt(dates[-1])]
    first = x.groupby(["code","key"]).day.min()
    out = pd.DataFrame(np.nan,index=dates,columns=codes)
    for code, rows in first.groupby(level=0):
        days = rows.to_numpy(dtype="datetime64[ns]")
        days.sort()
        hi = days.searchsorted(dates.to_numpy(dtype="datetime64[ns]"))
        lo = days.searchsorted((dates-pd.Timedelta(days=90)).to_numpy(dtype="datetime64[ns]"))
        out[code] = np.where(hi>0,hi-lo,np.nan)
    return out


def period(dates, bucket=1, *, expected=None):
    start,end = dates
    if start < "2019-01-01" or end>MINING_END or start>=end:
        raise ValueError("outside registered source window")
    warmup = str((pd.Timestamp(start)-pd.Timedelta(days=120)).date())
    data = load(warmup,end,bucket=bucket)
    base = data["close"]
    extra = {}
    for k in EXTRA:
        v = pd.read_parquet(P/"panel_train"/f"{k}.parquet",columns=base.columns.tolist()).loc[warmup:end]
        extra[k] = v.where(np.isfinite(v) & v.gt(0))
    valid = extra["high"].ge(extra["low"])
    for k in ("high","low"):
        extra[k] = extra[k].where(valid)
    frame = pd.concat([pd.read_parquet(f,columns=["Stkcd","ReportID","DeclareDate","Rptdt"])
                       for y in YEARS if y<=int(end[:4]) for f in shards(y)],ignore_index=True)
    extra["rpt_cnt_3m"] = report_counts(frame,base.index,base.columns)
    if expected is not None and fingerprints()!=expected:
        raise ValueError("source input fingerprint mismatch")
    study = Period({**data,**extra},start,end)
    study.panel = pd.concat([study.panel,pd.concat(extra,axis=1)],axis=1)
    return study
