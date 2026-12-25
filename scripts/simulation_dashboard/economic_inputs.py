"""Ex-post signal, style and execution diagnostics. Never used for constructing live orders."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
import math
from statistics import mean

import numpy as np
import pandas as pd

from attribution_research import H, batch_analysis
from replay_capitals import load as load_supplement

VERSION = 'economic-inputs/v2'


def digest(item):
    return sha256(json.dumps(item,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()


def avg(items):
    values = [float(x) for x in items if x is not None and math.isfinite(x)]
    return mean(values) if values else None


def finite(x):
    return float(x) if x is not None and pd.notna(x) and math.isfinite(x) else None


def positive(x):
    return finite(x) is not None and x>0


def _get(panel,day):
    return panel.loc[day] if panel is not None and day in panel.index else pd.Series(dtype=float)


def size_panel(project,sources,prior):
    """Do not alter the v1 cache or forward-fill. Conflict invalidates the whole optional input."""
    original=sources.get('size',pd.DataFrame()).reindex(prior)
    try:
        rows,receipt=load_supplement(project)
        if rows is None:
            return original,None,None,None
        rows=rows[rows.Trddt.isin(prior)]
        new=rows.pivot(index='Trddt',columns='Stkcd',values='Dsmvosd').reindex(prior)*1000
        a,b=original.align(new,join='inner')
        same=a.notna() & b.notna()
        if not np.isclose(a.to_numpy()[same],b.to_numpy()[same],atol=10,rtol=1e-7).all():
            raise ValueError('流通市值对账失败')
        return original.combine_first(new),receipt,rows,None
    except (ValueError,OSError,KeyError,TypeError,IndexError):
        return original,None,None,'市值补录缺失、指纹错误或与原始截面冲突，已排除该补录。'


def size_coverage(journal,prior,base,panel):
    positions=defaultdict(dict)
    for p in journal['positions']:
        if p['market_value_cents']>0:
            positions[p['date']][p['instrument']]=p['market_value_cents']
    rows=[]
    for day in prior:
        holdings=positions[day]
        total=sum(holdings.values())
        if not total:
            continue
        def covered(frame):
            values=_get(frame,day)
            return sum(v for code,v in holdings.items() if positive(values.get(code)))/total
        rows.append(dict(date=day,base=covered(base),combined=covered(panel)))
    return dict(days=len(rows),original=sum(r['base']>0 for r in rows),
                available=sum(r['combined']>0 for r in rows),complete=sum(r['combined']==1 for r in rows),
                mean_weight=avg(r['combined'] for r in rows),dates=rows)


def signal_market(prices,signal,supplement,universe):
    # Only same-date close and preclose. Do not infer the signal regime from tomorrow.
    close=_get(prices.get('close'),signal)
    pre=_get(prices.get('preclose'),signal)
    source='回放日线'
    if close.empty and supplement is not None and {'Clsprc','PreClosePrice'}<=set(supplement):
        s=supplement[supplement.Trddt==signal].set_index('Stkcd')
        close=s.Clsprc.reindex(universe)
        pre=s.PreClosePrice.reindex(universe)
        source='同期补录'
    r=(close/pre-1).replace([np.inf,-np.inf],np.nan).dropna()
    if r.empty:
        return dict(state='unknown',count=0,breadth=None,market=None,source='无当日数据')
    breadth=float((r>0).mean())
    return dict(state='broad_up' if breadth>.5 else 'narrow',count=len(r),
                breadth=breadth,market=float(r.mean()),source=source)


def neutral_panel(y,size,sector,codes):
    """Fit only to non-selected peers. Same targets and controls for all four contrasts.

    Conditional outcomes, not re-ranked portfolios. Size and industry use the signal
    date. Joint OLS has industry intercepts and one within-industry log-size slope.
    """
    sample=pd.DataFrame({'y':y,'size':size,'sector':sector}).replace([np.inf,-np.inf],np.nan)
    sample=sample.dropna().loc[lambda t:t['size']>0].copy()
    sample['x']=np.log(sample['size'].astype(float))
    controls=sample.loc[~sample.index.isin(codes)].copy()
    groups=controls.groupby('sector').size()
    controls=controls[controls.sector.isin(groups[groups>=2].index)]
    chosen=sample.loc[sample.index.isin(codes)&sample.sector.isin(controls.sector)]
    if chosen.empty or len(controls)<=controls.sector.nunique()+1:
        return {},len(controls)
    def slope(x,y):
        d=float(x@x)
        return float((x@y)/d) if d>1e-12 else None
    xm,ym=controls.x.mean(),controls.y.mean()
    beta=slope(controls.x-xm,controls.y-ym)
    centers=controls.groupby('sector')[['x','y']].mean()
    centered=controls[['x','y']]-controls.groupby('sector')[['x','y']].transform('mean')
    beta_joint=slope(centered.x,centered.y)
    if beta is None or beta_joint is None:
        return {},len(controls)
    result={}
    for code,r in chosen.iterrows():
        xg,yg=centers.loc[r.sector,['x','y']]
        result[code]=dict(raw=float(r.y),unadjusted=float(r.y-ym),size=float(r.y-ym-beta*(r.x-xm)),
                          industry=float(r.y-yg),joint=float(r.y-yg-beta_joint*(r.x-xg)))
    return result,len(controls)


def _growth(prices,days):
    """Close on day h divided by entry open, chaining subsequent preclose-adjusted days."""
    if not days or not prices:
        return pd.Series(dtype=float)
    first,*rest=days
    x=prices['close'].loc[first]/prices['open'].loc[first]
    if rest:
        x=x*(prices['close'].loc[rest]/prices['preclose'].loc[rest]).prod(axis=0,min_count=len(rest))
    return x.replace([np.inf,-np.inf],np.nan)


def _execution(targets,day,positions,nav,prices,ctx,days):
    """Compare a target basket with post-trade weights and link actual buy lots.

    Weight deviations include non-target positions and cash. Price comparisons
    hold the same fill and exit close fixed; we do not call these causal costs.
    """
    names={r['instrument']:r for r in targets}
    wanted={r['instrument']:float(r['weight']) for r in day['targets']}
    if set(wanted)!=set(names) or len(wanted)!=len(targets) or not nav>0 or any(
            not math.isfinite(v) or v<0 for v in wanted.values()) or sum(wanted.values())>1+1e-8:
        raise ValueError('信号日目标与归档权重不匹配')
    actual={k:v/nav for k,v in positions.items() if v}
    total=sum(abs(wanted.get(k,0)-actual.get(k,0)) for k in actual.keys()|wanted.keys())
    distance=(total+abs(sum(wanted.values())-sum(actual.values())))/2
    detail=[]
    for code,t in names.items():
        rows=[]
        for i in t['buy_indices']:
            fill=ctx['fills'][i]
            if (fill['signal_date'],fill['instrument'],fill['side'])!=(t['signal'],code,'BUY'):
                raise ValueError('实际成交与目标不匹配')
            when=fill['exec_date']
            if when<t['first'] or when not in days:
                raise ValueError('买入成交发生在允许窗口外')
            # Fixed exit at actual fill-day close. Preserve the exact adjusted return path.
            open_price=_get(prices.get('open'),when).get(code)
            close=_get(prices.get('close'),when).get(code)
            p=fill['fill_price_cents']/100
            q=fill['fill_qty']
            ref=_get(prices.get('open'),t['first']).get(code)
            ix,iy=days.index(t['first']),days.index(when)
            if not all(positive(x) for x in [p,q,open_price,close,ref]):
                continue
            chained=1.
            for dt in days[ix+1:iy+1]:
                prev=prices['preclose'].at[dt,code]
                previous_close=prices['close'].at[days[days.index(dt)-1],code]
                if not positive(prev) or not positive(previous_close):
                    chained=None
                    break
                chained*=previous_close/prev
            if chained is None:
                continue
            ideal=close/ref*chained-1
            at_open=close/open_price-1
            execution=close/p-1
            rows.append(dict(index=i,when=when,nominal=fill['notional_cents'],ideal=ideal,
                             actual=execution,delay=at_open-ideal,price=execution-at_open))
        detail.append(dict(instrument=code,target=wanted[code],actual=actual.get(code,0),
                           delayed=bool(t['first_buy'] and t['first_buy']>t['first']),
                           already=t['already_held'],bought=bool(t['first_buy']),fills=rows))
    lots=[f for row in detail for f in row['fills']]
    amount=sum(f['nominal'] for f in lots)
    metrics={k:(sum(f['nominal']*f[k] for f in lots)/amount if amount else None)
             for k in ('ideal','actual','delay','price')}
    return dict(distance=distance,off_target=sum(v for k,v in actual.items() if k not in wanted),
                cash_and_other=1-sum(actual.values()),count=len(targets),bought=sum(d['bought'] for d in detail),
                delayed=sum(d['delayed'] for d in detail),retained=sum(d['already'] and not d['bought'] for d in detail),
                lots=sum(len(t['buy_indices']) for t in targets),matched_lots=len(lots),
                notional_cents=amount,detail=detail,**metrics)


def nonoverlap(rows):
    """Earliest possible window is fixed before inspecting its sign. Endpoints included."""
    selected=[]
    for r in sorted(rows,key=lambda r:(r['first'],r['signal'])):
        if r.get('value') is None or not r.get('end'):
            continue
        if not selected or r['first']>selected[-1]['end']:
            selected.append(r)
    return selected


def _style_results(prices,dates,first,codes,sector,size,targets):
    start=dates.index(first)
    frames,ctrl,ends={},{},{}
    for h in H:
        window=list(dates[start:start+int(h)])
        if len(window)!=int(h) or not prices:
            continue
        outcomes=_growth(prices,window)-1
        for r in targets:
            value=finite(outcomes.get(r['instrument']))
            frozen=r['outcomes'].get(h,{}).get('value')
            if (value is None)!=(frozen is None) or (value is not None and abs(value-frozen)>1e-9):
                raise ValueError('重算价格与原目标收益不一致')
        frames[h],ctrl[h]=neutral_panel(outcomes,size,sector,codes)
        ends[h]=window[-1]
    common=set.intersection(*(set(frames.get(h,{})) for h in H))
    # The per-horizon view also shows recent cohorts before their 10-day labels mature.
    def summarize(data,subset):
        return {k:avg(data[c][k] for c in sorted(subset)) for k in ('raw','unadjusted','size','industry','joint')}
    rows={}
    for h in H:
        current=frames.get(h,{})
        rows[h]=dict(end=ends.get(h),controls=ctrl.get(h,0),count=len(current),common=len(common),
                     observed=summarize(current,current),matched=summarize(current,common))
    return rows


def build_inputs(report,journal,sources,project):
    from review_store import verify
    verify(report)
    if not report['scope'].get('account') or report['kind']!='historical_replay':
        raise ValueError('仅支持有完整信号的历史单因子回放')
    diag,ctx=report['diagnosis'],report['replay_context']
    expected=next((e['locator'] for e in report['evidence'] if e['id']=='journal'),None)
    if not expected or expected!=journal.get('sha256'):
        raise ValueError('持仓账本指纹与报告不匹配')
    dates=tuple(d['date'] for d in ctx['daily'])
    prior=(report['scope']['signal_day'],*dates[:-1])
    if (not dates or tuple(sources['dates'])!=dates or tuple(sources['prior'])!=prior
            or sources['sources']!=diag['sources'] or dates[-1]!=report['scope']['valuation_day']
            or list(dates)!=sorted(set(dates))):
        raise ValueError('历史行情与回放范围不匹配')
    if [d['date'] for d in journal['daily']]!=list(dates) or any(
            d['net_pnl_cents']!=r['pnl_cents'] for d,r in zip(journal['daily'],ctx['daily'],strict=True)):
        raise ValueError('持仓账本与当前报告不匹配')
    panel,supple,df,warning=size_panel(project,sources,prior)
    coverage=size_coverage(journal,prior,sources.get('size'),panel)
    prices=sources.get('prices') or {}
    by_signal=defaultdict(list)
    for r in diag['targets']:
        by_signal[r['signal']].append(r)
    baseline=batch_analysis(diag['targets'])
    positions=defaultdict(dict)
    for p in journal['positions']:
        positions[p['date']][p['instrument']]=p['market_value_cents']
    equities={d['date']:d['equity_cents'] for d in journal['daily']}
    scheduled={d['signal_date']:d for d in journal['days'] if d['targets']}
    if set(by_signal)!=set(scheduled):
        raise ValueError('信号清单与账本日期不符')
    batches=[]
    for signal,targets in sorted(by_signal.items()):
        day=scheduled[signal]
        first=day['exec_date']
        codes=[r['instrument'] for r in targets]
        if any(t['first']!=first for t in targets) or prior[dates.index(first)]!=signal:
            raise ValueError('信号与入场时间错配')
        sector=_get(sources.get('sector'),signal)
        size=_get(panel,signal)
        market=signal_market(prices,signal,df,prices['close'].columns if prices else [])
        style=_style_results(prices,dates,first,codes,sector,size,targets)
        exec_stats=_execution(targets,day,positions[first],equities[first],prices,ctx,dates)
        gaps=[r['opening_gap'] for r in targets if r['opening_gap'] is not None]
        batches.append(dict(signal=signal,first=first,targets=len(codes),market=market,style=style,
                            sector=sum(pd.notna(sector.get(c)) for c in codes),
                            size=sum(positive(size.get(c)) for c in codes),gap=avg(gaps),
                            execution=exec_stats))
    result=dict(version=VERSION,report_sha256=report['report_sha256'],journal_sha256=journal['sha256'],
                sources=diag['sources'],supplement=supple,warning=warning,size_coverage=coverage,
                batches=batches,baseline=baseline)
    return json.loads(json.dumps(result,ensure_ascii=False,allow_nan=False,default=lambda v:v.item()))
