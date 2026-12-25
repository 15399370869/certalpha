"""As-of features from dated records. A date alone never grants same-day access."""
import numpy as np
import pandas as pd

GUIDANCE = {"大增":1., "略增":1., "扭亏":1., "大降":-1., "略降":-1., "转亏":-1.}
RULES = dict(report="later of DeclareDate and Rptdt, both required",
             guidance="PubliDate, unambiguous signed ForecFinReportType only",
             filing="first actual Actudt after Accper, same code and quarter once",
             forecast="same code, institution and Dec 31 target, 180d pair, conflict breaks chain",
             clock="strictly after public date, on trading grid, no backfill",
             sector="CSI 2016 development / 2021 later, latest prior ImplementDate",
             size="TRD_Dalyr.Dsmvtll on signal day, thousands of yuan")


def day(values):
    return pd.to_datetime(values,errors="coerce").dt.normalize()


def report_day(frame):
    public, report = day(frame.DeclareDate), day(frame.Rptdt)
    return public.where(public.ge(report),report).where(public.notna() & report.notna())


def revisions(frame):
    """An institution's revision cannot result from switching contributor or fiscal year."""
    cols = ["Stkcd","InstitutionID","ReportID"]
    f = frame[cols].copy()
    for name in cols:
        f[name] = f[name].astype("string").str.strip().replace("",pd.NA)
    f["date"] = report_day(frame)
    f["target"] = day(frame.Fenddt.astype("string"))
    f["eps"] = pd.to_numeric(frame.Feps,errors="coerce").replace([np.inf,-np.inf],np.nan)
    f = f.dropna(subset=[*cols,"date","target"])
    f = f[f.target.dt.month.eq(12) & f.target.dt.day.eq(31) & f.date.lt(f.target)]
    # A duplicate publication of the same report must not manufacture a later revision.
    first = f.groupby([*cols,"target"]).date.transform("min")
    f = f[f.date.eq(first)]
    keys = ["Stkcd","InstitutionID","target"]
    group = f.groupby([*keys,"date"]).eps
    daily = group.min().where(group.nunique()==1).reset_index().sort_values(keys+["date"])
    prior = daily.groupby(keys)[["date","eps"]].shift()
    elapsed = (daily.date-prior.date).dt.days
    good = elapsed.between(1,180) & daily.eps.notna() & prior.eps.notna()
    # Bounded symmetric difference is also defined when either forecast is zero.
    denom = (daily.eps.abs()+prior.eps.abs()).clip(lower=.01)
    daily["value"] = ((daily.eps-prior.eps)/denom).where(good)
    return daily.dropna(subset=["value"])[[*keys,"date","value"]]


def guidance(frame):
    f = pd.DataFrame(dict(Stkcd=frame.StockCode, date=day(frame.PubliDate),
                          period=day(frame.AccPeriod), value=frame.ForecFinReportType.map(GUIDANCE)))
    f = f.dropna(subset=["Stkcd","date","period"])
    # Reinserting an identical row or a second target must not double the daily vote.
    g = f.groupby(["Stkcd","date"]).value
    return g.min().where((g.nunique()==1) & (g.count()==g.size())).dropna().reset_index()


def filings(frame):
    f = pd.DataFrame(dict(Stkcd=frame.Stkcd, date=day(frame.Actudt), period=day(frame.Accper)))
    f = f[f.date.gt(f.period) & f.period.dt.is_quarter_end]
    return f.groupby(["Stkcd","period"],as_index=False).date.min().assign(value=1.)


def pulses(rows, dates, codes, *, forecast=False):
    """Map a dated event to the first following trading close. No artificial warm-up event."""
    out = pd.DataFrame(np.nan,index=dates,columns=codes)
    f = rows.loc[rows.Stkcd.isin(codes) & rows.date.ge(dates[0]) & rows.date.lt(dates[-1])].copy()
    f["signal"] = dates.take(dates.searchsorted(f.date,side="right"))
    if forecast:
        # Only the contemporaneous fiscal year. A December forecast cannot roll to January.
        f = f[f.signal.dt.year.eq(f.target.dt.year)]
        f = f.sort_values("date").drop_duplicates(["Stkcd","InstitutionID","signal"],keep="last")
    if f.empty:
        return out
    grouped = f.groupby(["signal","Stkcd"]).value.median().unstack()
    return grouped.reindex(index=dates,columns=codes).rename_axis(index=dates.name,columns=codes.name)


def sector_history(frame, dates, codes, edition):
    """An ambiguous same-day change resets the classification to unknown."""
    name = f"中证行业分类{edition}年版"
    f = frame.loc[frame.IndustryClassificationName.eq(name)&frame.Symbol.isin(codes)].copy()
    f["date"] = day(f.ImplementDate)
    f = f[f.date.lt(dates[-1])]
    f["sector"] = pd.to_numeric(f.IndustryCode.astype("string").str.extract(r"^(\d{2})\d+$")[0],
                                errors="coerce").astype(float)
    g = f.groupby(["date","Symbol"]).sector
    changes = g.min().where((g.nunique()==1)&(g.count()==g.size()),-1.).unstack()
    # [date + one calendar day, next change); handles intervening holidays too.
    changes.index = pd.DatetimeIndex(changes.index)+pd.Timedelta(days=1)
    grid = changes.reindex(index=dates.union(changes.index).sort_values(),columns=codes).ffill().loc[dates]
    return grid.where(grid.gt(0)).rename_axis(index=dates.name,columns=codes.name)
