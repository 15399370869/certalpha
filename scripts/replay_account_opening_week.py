"""Reconcile the retrospective Nov 5 mark with outstanding orders in the frozen engine."""
import hashlib,json,sys
from pathlib import Path
from decimal import Decimal
from fractions import Fraction
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
O=ROOT/'outputs/account_continuation_20261210'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,val):p.write_text(json.dumps(val,ensure_ascii=False,allow_nan=False),encoding='utf8')
entry=next(x for x in read(ROOT/'certalpha_runs/simulation_dashboard/catalog.json')['datasets'] if x['id']=='full-market-20261103')
R=Path(entry.get('original_root',entry['root']))
C=read(R/'historical_contract/contract.json')
runtime=R.parent/'warmup_strategy_candidate_140100/runtime'
sys.path.insert(0,str(runtime))
from certalpha.factor_forward_accounts import run_portfolio_execution

def actions(end, source_root=O):
    original=read(R/'2026-11-04/actions.json')
    report=read(source_root/'dividend_query.json')
    if f"EX_DIVIDEND_DATE<='{end}'" not in report['params']['filter'] and end>'2026-12-09':
        raise ValueError('dividend coverage not verified for replay end')
    docs=report['result']['result']
    assert docs['pages']==1 and docs['count']==len(docs['data'])
    for x in docs['data']:
        ex=x['EX_DIVIDEND_DATE'][:10];code=x['SECURITY_CODE']
        if not ('2026-11-04'<ex<=end and x['SECUCODE'].endswith(('.SH','.SZ'))):continue
        source=source_root/'baostock_dividends'/(code+'.json')
        matches=[r for r in read(source) if r['dividOperateDate']==ex]
        if len(matches)!=1:raise ValueError(f'cannot verify action {code} {ex}')
        row=matches[0];cash=Decimal(row['dividCashPsBeforeTax'] or '0');shares=Fraction(Decimal(row['dividStocksPs'] or '0'))+Fraction(Decimal(row['dividReserveToStockPs'] or '0'))
        assert abs(cash*10-Decimal(str(x['PRETAX_BONUS_RMB'] or 0)))<Decimal('.0001') and abs(float(shares)*10-float(x['BONUS_IT_RATIO'] or 0))<.0001
        assert row['dividRegistDate']==x['EQUITY_RECORD_DATE'][:10]
        original.append(dict(event_id=f'bs:{code}:{ex}',instrument=code,record_date=row['dividRegistDate'],ex_date=ex,
            cash_dividend_per_share=float(cash),pay_date=row['dividPayDate'] or None,share_available_date=row['dividStockMarketDate'] or None,
            split_numerator=(1+shares).numerator,split_denominator=(1+shares).denominator,source_ref=str(source),cash_tax_basis='gross_before_tax'))
    return original

def run():
    for k,h in C['code_sha256'].items():
        if digest(runtime/k)!=h:raise ValueError('runtime mismatch '+k)
    init=read(ROOT/'certalpha_runs/simulation_dashboard/nov5_replay/nov5_holdings_accounts.json')
    orders=pd.read_csv(R/'all_simulated_orders.csv');codes=set(orders.instrument.str.strip("'"))
    def load(day):
        bundle=read(R/day/'source_bound_bundle.json');p=Path(bundle['panel']['path']);assert digest(p)==bundle['panel']['sha256']
        pf=pq.ParquetFile(p)
        cols=[n for n in pf.schema.names if n.startswith('(') and n.split("'")[3] in codes]
        return pd.read_parquet(p,columns=cols)
    old=load('2026-11-03');nextpanel=load('2026-11-04')
    main=pd.concat([old.tail(1),nextpanel.tail(1)]);history=old.iloc[:-1];del old,nextpanel
    raw=pd.read_parquet(ROOT/'data_csmar/TRD_Dalyr/2026_p_uploaded_20261109.parquet')
    days=['2026-11-05','2026-11-06','2026-11-09']
    for day in days:
        rawday=raw[raw.Trddt.eq(day)].set_index('Stkcd')
        ix=main['close'].columns
        assert not rawday.index.duplicated().any()
        v=rawday.reindex(ix);adj=v.Adjprcwd/v.Clsprc
        fields=dict(open=v.Opnprc*adj,high=v.Hiprc*adj,low=v.Loprc*adj,close=v.Adjprcwd,amount=v.Dnvaltrd,volume=v.Dnshrtrd,
                    adjustment_factor=adj,is_st=v.Trdsta.astype(float).isin([2,3,5,6,8,9,11,12]),is_suspended=v.Dnshrtrd.eq(0),
                    is_one_price_limit_up=v.Hiprc.eq(v.Loprc)&v.LimitStatus.astype(float).eq(1),is_one_price_limit_down=v.Hiprc.eq(v.Loprc)&v.LimitStatus.astype(float).eq(-1),
                    limit_status_known=v.LimitStatus.notna(),has_market_row=v.Clsprc.notna(),is_listed=v.Clsprc.notna(),universe_member=v.Clsprc.notna(),is_delisted=pd.Series(False,index=ix))
        fields['listing_date']=main['listing_date'].iloc[-1]
        for code in ix[v.LimitStatus.isna() & v.Clsprc.notna()]:
            listed=str(fields['listing_date'][code])[:10]
            age=sum(listed<=d<=day for d in C['sessions'])
            if listed>=C['sessions'][0] and 1<=age<=5:
                fields['limit_status_known'].at[code]=True
        dayrow=pd.concat({k:v.to_frame(pd.Timestamp(day)).T for k,v in fields.items()},axis=1)
        main=pd.concat([main,dayrow.reindex(columns=main.columns)])
    records=actions(days[-1]);out=O/'opening_week';out.mkdir(exist_ok=True)
    errors={};rows=[]
    for n,a in enumerate(init):
        ident=a['account'];output=out/(ident+'.json')
        try:
            if not output.exists():
                orig=read(R/'historical_ledger'/(ident+'.json'))['journal']
                targets=orig['days'][0]['targets'];sel=sorted(x['instrument'] for x in targets)
                col=main.columns[main.columns.get_level_values(1).isin(sel)];panel=main.loc[:,col].copy()
                if not panel['close'].notna().all().all():raise ValueError('missing daily price')
                panel.attrs['universe_coverage']=dict(membership_complete=True,scope='original_source_bound_targets')
                scores=pd.DataFrame(np.nan,index=panel.index,columns=sel)
                for t in targets:scores.at[panel.index[0],t['instrument']]=-t['rank']
                result=run_portfolio_execution(scores,panel,corporate_actions=[x for x in records if x['instrument'] in sel],
                     history_panel=history.loc[:,col],protocol_ref=C['protocol_ref'],protocol_registry_path=str(R/'historical_contract/registry.json'),**C['execution'])
                j=result['trade_journal'];assert j['daily'][0]==orig['daily'][0] and j['days'][0]['positions_end']==orig['days'][0]['positions_end'],'Nov4 ledger differs'
                assert len(j['daily'])==4 and j['complete'],'incomplete replay'
                save(output,dict(account=ident,formal_forward_evidence=False,daily=j['daily'],orders=j['orders'],trades=j['trades'],positions=j['positions'],days=j['days']))
            daily=read(output)['daily']
            for d in daily:rows.append(dict(account=ident,**d,nov5_baseline_cents=round(100*a['nov5_equity_cny'])))
        except Exception as e:errors[ident]=f'{type(e).__name__}: {e}'
        if n%50==0:print(n,'errors',len(errors),list(errors.values())[-1:],flush=True)
        if n>=3 and len(errors)==n+1:break
    pd.DataFrame(rows).to_csv(out/'daily.csv',index=False);save(out/'errors.json',errors)
    print('daily rows',len(rows),'errors',len(errors),flush=True)
if __name__=='__main__':run()
