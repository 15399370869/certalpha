"""Inspect actual CSMAR/dated-bar inputs without inventing an adjustment chain."""
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .forward_financial_snapshots import save,sha
from .forward_market_inputs import records,load_csmar
from .forward_state_evidence import read


def inspect_inputs(states,csmar_dir,campaign,out,*,warmup=270):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    day=states['day'];recipe=states['replay'];roster=read(recipe['roster_path'])['roster']
    dated=read(recipe['dated_report_path']);codes=[r['code'] for r in roster]
    sessions={};sources={}
    for year in (int(day[:4])-1,int(day[:4])):
        choices=sorted((Path(campaign)/'market_sources'/day).glob('*/calendar_'+str(year)+'.json'))
        found=False
        for path in reversed(choices):
            try:rows=records(path)
            except (ValueError,KeyError):continue
            if not rows:continue
            sources[str(path.resolve())]=sha(path)
            for row in rows:sessions[row['calendar_date']]=row['is_trading_day']
            found=True;break
        if not found:raise ValueError('warm-up calendar unavailable: '+str(year))
    dates=sorted(d for d,v in sessions.items() if v=='1' and d<=day)[-warmup:]
    if len(dates)!=warmup or dates[-1]!=day:raise ValueError('warm-up calendar incomplete')
    if [d for d in dates if d>=recipe['sessions'][0]]!=[d for d in recipe['sessions'] if dates[0]<=d<=day]:
        raise ValueError('calendar disagrees with frozen sessions')
    anchors,files=load_csmar(csmar_dir,codes,dates[0],day)
    sources.update({str(p.resolve()):sha(p) for p in files})
    rows=[]
    for stock in roster:
        code=stock['code'];hist=anchors.get(code,pd.DataFrame());raw=pd.DataFrame()
        if code in dated['selected']:
            # The state gate already re-derived and byte-verified these receipts.
            raw=pd.read_parquet(Path(dated['selected'][code])/'raw.parquet').set_index('date')
        expected={d for d in dates if d>=stock['listed_date']}
        known=set(hist.index)|set(raw.index);missing=sorted(expected-known)
        overlap=sorted(expected&set(hist.index)&set(raw.index));mismatches=[]
        for date in overlap:
            for field,column in dict(open='Opnprc',high='Hiprc',low='Loprc',close='Clsprc',volume='Dnshrtrd',amount='Dnvaltrd').items():
                a,b=float(hist.at[date,column]),float(raw.at[date,field])
                good=(np.isclose(a,b,rtol=1e-6,atol=1) if field=='amount' else abs(a-b)<=(1 if field=='volume' else .011))
                if not np.isfinite(a) or not np.isfinite(b) or not good:mismatches.append(dict(day=date,field=field,csmar=a,dated=b))
        rows.append(dict(code=code,listed_date=stock['listed_date'],calendar_sessions=warmup,
            expected_listed_sessions=len(expected),observed_listed_sessions=len(expected&known),
            missing_listed_dates=missing,prelisting_sessions=warmup-len(expected),
            csmar_latest=str(hist.index.max()) if not hist.empty else None,
            overlap_rows=len(overlap),overlap_conflicts=mismatches,
            csmar_adjusted_anchor_present=not hist.empty,
            adjustment_chain_status='NOT_PROVEN_NO_DATED_EX_RIGHT_REFERENCE_OR_COMPLETE_ACTION_FEED'))
    # Reuse the existing dictionary-bound settlement adapter within its allowed
    # historical interval. Its development boundary is deliberately preserved.
    from .csmar_settlement import load_csmar_settlement_package
    package=load_csmar_settlement_package(root=Path(__file__).resolve().parents[1],data_dir=csmar_dir,
        codes=codes,start=dates[0],end=min(day,'2026-10-26'),cash_basis='supplier_reported_gross')
    save(out/'csmar_settlement.json',package)
    save(out/'stocks.json',rows)
    summary=dict(day=day,requested=len(codes),warmup_start=dates[0],warmup_sessions=warmup,
        price_date_complete=sum(not r['missing_listed_dates'] for r in rows),
        price_date_incomplete=sum(bool(r['missing_listed_dates']) for r in rows),
        missing_listed_code_dates=sum(len(r['missing_listed_dates']) for r in rows),
        securities_with_overlap_conflicts=sum(bool(r['overlap_conflicts']) for r in rows),
        overlap_pairs=sum(r['overlap_rows'] for r in rows),
        newly_listed_without_csmar_anchor=[r['code'] for r in rows if not r['csmar_adjusted_anchor_present']],
        settlement_accepted_rows=package['accepted_rows'],settlement_rejected_rows=package['rejected_rows'],
        settlement_source_through=min(day,'2026-10-26'),settlement_feed_completeness_certified=False,
        current_day_actions_coverage_certified=False,adjustment_basis_certified=False,
        current_day_state_ready=states['ready'],status='BLOCKED_PRICE_ADJUSTMENT_AND_ACTION_COVERAGE',
        no_missing_prices_filled=True,no_history_states_inferred=True,
        sources_sha256=sources,stocks=str(out/'stocks.json'),settlement=str(out/'csmar_settlement.json'))
    save(out/'summary.json',summary)
    return summary
