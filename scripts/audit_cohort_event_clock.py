"""Verify the historical event clock by censoring the source tables at each quarter end.

Only registered development stocks and development dates are accessed. No search or
validation outcomes are evaluated. The audit does not establish vendor vintage history.
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from cohort_inputs import (ROOT, YEARS, _frames, bind_inputs, events, read_sample,
                           report_counts, sha)
from certalpha.research_cohorts import DEVELOPMENT, SEARCH
from certalpha.research_cohorts.engine import save
from certalpha.search_evidence_journal import digest


def censored_sources(sources, grid, codes):
    """Retain only records public strictly before the current last trading date."""
    now = grid[-1]
    reports, guidance, filings, industries = sources
    # Use separate inequalities here so a bug in the production max-date rule is visible.
    reports = reports.loc[events.day(reports.Rptdt).lt(now) & events.day(reports.DeclareDate).lt(now)]
    guidance = guidance.loc[events.day(guidance.PubliDate).lt(now)]
    filings = filings.loc[events.day(filings.Actudt).lt(now)]
    industries = industries.loc[events.day(industries.ImplementDate).lt(now)]
    return dict(
        guidance=events.pulses(events.guidance(guidance), grid, codes),
        filing=events.pulses(events.filings(filings), grid, codes),
        revision=events.pulses(events.revisions(reports), grid, codes, forecast=True),
        sector=events.sector_history(industries, grid, codes, 2016),
        report_history=report_counts(reports, grid, codes),
    )


def exact_prefix(actual, expected, key):
    if not (expected.index.equals(actual.index) and expected.columns.equals(actual.columns)):
        raise ValueError("clock grid mismatch for " + key)
    if not np.array_equal(actual.to_numpy(), expected.to_numpy(), equal_nan=True):
        raise ValueError("future or same-day source affected " + key)
    return int(actual.size)


def audit_group(bucket):
    if bucket not in DEVELOPMENT:
        raise ValueError("only development stocks are allowed")
    sample = read_sample(bucket, SEARCH)
    z = sample.period
    grid, codes = z.data["close"].index, z.base.columns
    known = dict(**sample.news, sector=sample.sector, report_history=z.data["rpt_cnt_3m"])
    years = range(YEARS.start, z.end.year + 1)
    records = (_frames("AF_Forecast", years, codes), _frames("FIN_F_ForecFin", years, codes),
               _frames("FIN_PreDisclosure", years, codes),
               _frames("STK_INDUSTRYCLASS", range(2016, z.end.year + 1), codes))
    cutoffs = z.ix[~z.ix.to_period("Q").duplicated(keep="last")]
    checkpoints = []
    for cutoff in cutoffs:
        prefix = grid[grid <= cutoff]
        censored = censored_sources(records, prefix, codes)
        cells = {k: exact_prefix(censored[k], x.loc[prefix], k) for k, x in known.items()}
        checkpoints.append(dict(date=str(cutoff.date()), cells=cells))
    live = z.eligible.loc[z.ix]
    pulses = {k: v.loc[z.ix].where(live) for k,v in sample.news.items()}
    overlap = {}
    for a,b in combinations(pulses, 2):
        x,y = pulses[a].notna(), pulses[b].notna()
        overlap[a+"+"+b] = dict(common=int((x & y).to_numpy().sum()), union=int((x | y).to_numpy().sum()))
    counts = {}
    for key, pulse in pulses.items():
        counts[key] = dict(stock_days=int(pulse.count().sum()), stocks=int(pulse.notna().any().sum()),
                           days=int(pulse.notna().any(axis=1).sum()))
        if key != "filing":
            counts[key].update(up=int(pulse.gt(0).to_numpy().sum()), down=int(pulse.lt(0).to_numpy().sum()),
                               flat=int(pulse.eq(0).to_numpy().sum()))
    return dict(bucket=bucket, coverage=sample.coverage(), quarters=checkpoints, pulses=counts, overlap=overlap)


def audit():
    binding = bind_inputs()
    rows = []
    for bucket in DEVELOPMENT:
        row = audit_group(bucket)
        print(f"verified {len(row['quarters'])} quarterly cutoffs in stock group {bucket}", flush=True)
        rows.append(row)
    if bind_inputs() != binding:
        raise ValueError("source changed during clock audit")
    names = ["scripts/cohort_inputs.py","scripts/research_sources.py","scripts/audit_cohort_event_clock.py",
             "certalpha/research_cohorts/events.py"]
    return dict(schema="certalpha.event-clock/1", dates=list(SEARCH), inputs=digest(binding), groups=rows,
                sources={name: sha(ROOT/name) for name in names},
                compared_fields=["guidance","filing","revision","sector","report_history"],
                rule="publication day < signal day", verified=True, validation_access=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = audit()
    save(args.out, dict(data=result, digest=digest(result)))


if __name__ == "__main__":
    main()
