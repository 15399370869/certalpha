"""Audit official suspension/delisting records and reconstruct adjusted-unit accounts."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from certalpha.d2_csmar_contract import training_fields
from certalpha.d2_research_ledger import replay
from certalpha.d2_otc_evidence import daily_evidence
from certalpha.public_factor_catalog import file_sha

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def run(a):
    report=read(a.package/'report.json');manifest=read(a.package/'manifest.json')
    if file_sha(a.package/'panels.npz')!=manifest['panel_sha256']:raise ValueError('panel hash changed')
    pack=np.load(a.package/'panels.npz',allow_pickle=False)
    stocks=pack['stocks'].tolist();mask=(pack['dates']>=a.start)&(pack['dates']<=a.end)
    dates=pd.DatetimeIndex(pd.to_datetime(pack['dates'][mask]));names=[f['factor_id'] for f in report['factors']]
    source_files=[]
    def load(table,cols=None):
        paths=sorted(p for p in (a.root/'data_csmar'/table).glob('*.parquet') if p.name[:4].isdigit() and 2023<=int(p.name[:4])<=2025)
        source_files.extend(paths)
        return pd.concat([pd.read_parquet(p,columns=cols,filters=[('Stkcd','in',stocks)]) for p in paths],ignore_index=True)
    bars=load('TRD_Dalyr',['Stkcd','Trddt','Opnprc','Hiprc','Loprc','Clsprc','Adjprcwd','Dnshrtrd','Dnvaltrd','Markettype'])
    raw,_,_,_=training_fields(bars,dates,stocks)
    daily=load('LIQ_SUSPENSION');events=load('TSR_Stkstat');listing=load('SPT_LTDSTACHG')
    suspended=pd.DataFrame(False,index=dates,columns=stocks);delisted=suspended.copy()
    for r in daily.loc[daily.AllDay.eq('Y')].itertuples():
        day=pd.Timestamp(r.Suspdate)
        if day in dates:suspended.at[day,r.Stkcd]=True
    for r in listing.loc[listing.Stkstatac.eq('终止上市')].itertuples():
        delisted.loc[dates>=pd.Timestamp(r.Execudt),r.Stkcd]=True
    op=raw['open'].to_numpy();cl=raw['close'].to_numpy();vol=raw['volume'].to_numpy()
    # Conservative: no fill on a one-price bar; no claim about queue priority.
    locked=raw['high'].eq(raw['low']).to_numpy()
    tradable=np.isfinite(op)&(op>0)&np.isfinite(vol)&(vol>0)&~suspended.to_numpy()&~delisted.to_numpy()&~locked
    x=pack['x'][mask];x=np.where(pack['eligible'][mask,:,None],x,np.nan)
    w=np.array([report['frozen_d2']['weights'].get(k,0) for k in names]);scores=x[:,:,w>0]@w[w>0]
    otc=[];otc_scope=None
    if a.otc_capture:
        capture=read(a.otc_capture/'manifest.json')
        if file_sha(a.otc_capture/'response.json')!=capture['response_sha256']:raise ValueError('OTC source hash changed')
        otc_days=[d for d in dates.strftime('%Y-%m-%d') if d>=capture['requested_start']]
        otc=daily_evidence(otc_days,read(a.otc_capture/'response.json'),capture)
        otc_scope=dict(observed_days=sum(r['evidence_state']=='OBSERVED_MARKET_PRICE' for r in otc),
            unknown_days=sum(r['evidence_state']=='UNKNOWN' for r in otc),total_days=len(otc),
            source_response_sha256=capture['response_sha256'],source_page=capture['source_page'],
            quality='LIMITED_OTC_DAILY_LAST_TRADE; NOT_MAINBOARD_EQUIVALENT',
            valuation_mapping='UNVERIFIED; observed price does not resolve adjusted-unit NAV',execution_evidence=False)
    result=replay(dates.strftime('%Y-%m-%d').tolist(),stocks,scores,op,cl,tradable,suspended.to_numpy(),delisted.to_numpy(),otc_evidence=otc)
    a.out.mkdir(parents=True,exist_ok=False)
    for key in ('days','fills','positions','blocked'):pd.DataFrame(result[key]).to_csv(a.out/(key+'.csv'),index=False,encoding='utf-8-sig')
    if a.otc_capture:
        pd.DataFrame(otc).to_csv(a.out/'otc_price_evidence.csv',index=False,encoding='utf-8-sig')
        write(a.out/'otc_source_manifest.json',capture)
        write(a.out/'otc_source_response.json',read(a.otc_capture/'response.json'))
    gap=pd.read_csv(a.package/'frozen_d2_return_gaps.csv',dtype={'stock':str})
    audit=[]
    full_dates=pack['dates'].tolist()
    for r in gap.itertuples():
        at=full_dates.index(r.signal_date);missing=[]
        code=r.stock.zfill(6)
        for day in full_dates[at+1:at+3]:
            day=pd.Timestamp(day)
            if day not in dates:continue
            if not np.isfinite(raw['open'].at[day,code]):
                later=raw['open'].loc[day:,code].dropna()
                evidence=events.loc[events.Stkcd.eq(code)&pd.to_datetime(events.Suspdate).le(day)&
                    (pd.to_datetime(events.Resmdate).gt(day)|events.Resmdate.isna())]
                missing.append(dict(date=str(day.date()),full_day_suspension=bool(suspended.at[day,code]),
                    delisted=bool(delisted.at[day,code]),next_observed_open=str(later.index[0].date()) if len(later) else None,
                    events=evidence.where(pd.notna(evidence),None).to_dict('records')))
        audit.append(dict(signal_date=r.signal_date,stock=code,missing_execution_dates=missing,
                          explained=bool(missing) and all(z['full_day_suspension'] or z['delisted'] for z in missing)))
    write(a.out/'gap_audit.json',audit)
    codes=set(gap.stock.str.zfill(6))
    events[events.Stkcd.isin(codes)].to_csv(a.out/'official_events.csv',index=False,encoding='utf-8-sig')
    listing[listing.Stkcd.isin(codes)].to_csv(a.out/'official_listing_changes.csv',index=False,encoding='utf-8-sig')
    summaries=[]
    if a.all_factors:
        for j,name in enumerate(names):
            if not report['factors'][j]['active']:continue
            summary=replay(dates.strftime('%Y-%m-%d').tolist(),stocks,x[:,:,j],op,cl,tradable,suspended.to_numpy(),delisted.to_numpy(),detail=False,otc_evidence=otc)['summary']
            summaries.append(dict(factor_id=name,**{k:v for k,v in summary.items() if k!='unresolved_valuations'}))
            if j%50==0:print('ledger',j,'/',len(names),flush=True)
    pd.DataFrame(summaries).to_csv(a.out/'factor_ledger_metrics.csv',index=False,encoding='utf-8-sig')
    evidence=dict(schema='d2-research-ledger/v1',scope=dict(start=a.start,end=a.end,stocks=stocks,cost_bps=20,
        top_k=20,capital=1000000,units='fractional CSMAR adjusted-price units, not exchange shares',
        policy='prior-close NAV targets; next-open sells then cash-limited buys; daily signals replace targets; confirmed suspension carries accounting mark only; one-price bars blocked; unknown equity blocks new sizing; OTC positive-trade bars are limited-quality observed price evidence, never carried into no-trade days or treated as fills; no delist settlement fabricated',
        limitations='no lot rounding, market-impact or participation cap; research account only'),
        summary=result['summary'],otc_price_evidence=otc_scope,explained_original_gaps=sum(r['explained'] for r in audit),original_gaps=len(audit),
        factor_accounts=len(summaries),factor_accounts_complete=sum(r['status']=='COMPLETED_RESEARCH_LEDGER' for r in summaries),
        source_files_sha256={str(p.relative_to(a.root)):file_sha(p) for p in source_files},
        input_report_sha256=file_sha(a.package/'report.json'),code_sha256=file_sha(__file__),
        ledger_code_sha256=file_sha(Path(__file__).resolve().parents[1]/'certalpha/d2_research_ledger.py'),
        otc_evidence_code_sha256=file_sha(Path(__file__).resolve().parents[1]/'certalpha/d2_otc_evidence.py'),
        artifacts={p.name:file_sha(p) for p in a.out.iterdir() if p.is_file()},production_use_allowed=False)
    write(a.out/'report.json',evidence)
    print(json.dumps(dict(status=result['summary']['status'],unresolved_stocks=sorted({r['stock'] for r in result['summary']['unresolved_valuations']}),
        explained_original_gaps=evidence['explained_original_gaps'],factor_accounts_complete=evidence['factor_accounts_complete'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--package',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--start',default='2024-01-02');p.add_argument('--end',default='2025-12-31');p.add_argument('--all-factors',action='store_true')
    p.add_argument('--otc-capture',type=Path)
    run(p.parse_args())
