"""Source-bound daily inputs. Raw bars never masquerade as total-return prices.

CSMAR is the historical anchor. Post-anchor total returns include implemented
cash/share distributions; unexplained ex-right references block admission.
"""
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path
from datetime import datetime
import hashlib
import json
import math

import numpy as np
import pandas as pd


RULE_SOURCE = 'https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml'
SZ_RULE_SOURCE = 'https://www.szse.cn/lawrules/service/member/t20260630_621404.html'


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ref(path): return {'path':str(Path(path).resolve()),'sha256':sha(path)}
def write(path, value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,allow_nan=False,indent=2)


def records(path):
    body=read(path)
    if body['error_code']!='0': raise ValueError('provider error: '+str(path))
    return [dict(zip(body['fields'],row)) for row in body['rows']]


def number(value, name):
    if value is None or str(value).strip()=='': raise ValueError('unknown '+name)
    result=float(value)
    if not math.isfinite(result): raise ValueError('nonfinite '+name)
    return result


def dividend(row, code, source):
    """Only implemented records; missing share terms require explicit cash-only text."""
    cash=number(row.get('dividCashPsBeforeTax'),'cash entitlement')
    stocks=row.get('dividStocksPs')
    reserve=row.get('dividReserveToStockPs')
    description=str(row.get('dividCashStock',''))
    # Provider documentation distinguishes bonus shares from reserve conversion.
    bonus=number(stocks,'bonus share entitlement')
    if bonus<0:raise ValueError('negative bonus entitlement')
    if reserve in (None,'') and not ('派' in description and '转' not in description):
        raise ValueError('incomplete share terms')
    if reserve not in (None,'') and number(reserve,'reserve shares')<0:raise ValueError('negative reserve entitlement')
    bonus_decimal=Decimal(str(stocks))+(Decimal(0) if reserve in (None,'') else Decimal(str(reserve)))
    bonus=float(bonus_decimal)
    if cash<0 or bonus<0: raise ValueError('negative entitlement')
    ratio=Fraction(Decimal(1)+bonus_decimal)
    ex=str(row['dividOperateDate']);record=str(row['dividRegistDate'])
    if not record or not ex or record>=ex: raise ValueError('invalid record/ex date')
    result=dict(event_id=f'bs:{code}:{ex}',instrument=code,record_date=record,ex_date=ex,
        cash_dividend_per_share=cash,split_numerator=ratio.numerator,split_denominator=ratio.denominator,
        source_ref=source,cash_tax_basis='gross_before_tax')
    if cash:
        pay=row.get('dividPayDate')
        if not pay or pay<ex: raise ValueError('unknown/invalid payment date')
        result['pay_date']=pay
    if bonus:
        available=row.get('dividStockMarketDate')
        if not available or available<ex: raise ValueError('unknown/invalid share availability')
        result['share_available_date']=available
    return result


def total_return_step(previous_adjusted, previous_raw, close, reference, event=None):
    cash=event['cash_dividend_per_share'] if event else 0.
    ratio=event['split_numerator']/event['split_denominator'] if event else 1.
    expected=(previous_raw-cash)/ratio
    # Vendor ex-right reference is quoted to cents. Rights issues / unknown
    # reorganizations cannot be explained by a cash/share dividend and fail here.
    if abs(reference-expected)>.011:
        raise ValueError('unexplained ex-right reference / missing corporate action')
    return previous_adjusted*(close*ratio+cash)/previous_raw


def price_limits(code, day, listed, sessions, reference):
    if day<'2026-07-06': raise ValueError('current rule version is not applicable')
    age=sum(listed<=d<=day for d in sessions)
    if listed>=sessions[0] and age<=5: return None,None,'IPO_FIRST_FIVE_SESSIONS'
    if reference<=0: raise ValueError('invalid price-limit reference')
    ratio=Decimal('.20') if code.startswith(('30','68')) else Decimal('.10')
    p=Decimal(str(reference))
    quant=lambda x:float(x.quantize(Decimal('.01'),rounding=ROUND_HALF_UP))
    return quant(p*(1+ratio)),quant(p*(1-ratio)),'RULE_DERIVED_20260706'


def load_csmar(directory, codes, start, end):
    fields=['Stkcd','Trddt','Opnprc','Hiprc','Loprc','Clsprc','Dnshrtrd','Dnvaltrd','Adjprcwd']
    files=[p for p in sorted((Path(directory)/'TRD_Dalyr').glob('*.parquet'))
           if p.name[:4].isdigit() and int(start[:4])<=int(p.name[:4])<=int(end[:4])]
    if not files: raise ValueError('CSMAR anchor files missing')
    chunks=[pd.read_parquet(p,columns=fields,filters=[('Stkcd','in',codes),('Trddt','>=',start),('Trddt','<=',end)]) for p in files]
    data=pd.concat(chunks,ignore_index=True)
    if data.duplicated(['Stkcd','Trddt']).any(): raise ValueError('duplicate CSMAR code/date')
    return {str(c):g.set_index('Trddt').sort_index() for c,g in data.groupby('Stkcd')},files


def assemble(report_path, roster_path, csmar_dir, out, *, warmup=270, retained_codes=()):
    """Writes bundle only after full requested-universe validation; failures stay visible."""
    report=read(report_path);roster_body=read(roster_path)
    roster=roster_body.get('roster') if isinstance(roster_body,dict) else roster_body
    day=report['day'];codes=sorted(r['code'] for r in roster)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    issues=[];provenance=[]
    if len(codes)!=len(set(codes)) or not codes: raise ValueError('empty/duplicate roster')
    if any(r['roster_asof']!=day for r in roster): raise ValueError('roster date mismatch')
    missing=sorted((set(codes)|set(retained_codes))-set(report['selected']))
    if set(retained_codes)-set(codes):
        issues.append({'reason':'RETAINED_SECURITY_REQUIRES_VERIFIED_EXIT_STATE','codes':sorted(set(retained_codes)-set(codes))})
    if missing:issues.append({'reason':'MISSING_RAW_CAPTURE','codes':missing})
    if issues:
        result=dict(status='BLOCKED',day=day,expected=len(codes),issues=issues)
        write(out/'admission.json',result);return result
    sources=[ref(report_path),ref(roster_path)]
    for source in report.get('source_files',[]):
        if sha(source['path'])!=source['sha256']:raise ValueError('mixed raw source bytes changed')
        sources.append(source)
    calendar_paths=sorted({c for p in report['selected'].values()
                          for c in Path(p).parent.glob('calendar_*.json')})
    calendar={}
    for path in calendar_paths:
        sources.append(ref(path))
        for row in records(path):
            date=row['calendar_date'];v=row['is_trading_day']
            if date in calendar and calendar[date]!=v:raise ValueError('calendar sources conflict')
            calendar[date]=v
    sessions=sorted(d for d,v in calendar.items() if v=='1' and d<=day)
    if not sessions or sessions[-1]!=day or len(sessions)<warmup:raise ValueError('calendar incomplete')
    dates=pd.DatetimeIndex(sessions[-warmup:]);start=str(dates[0].date())
    anchors,files=load_csmar(csmar_dir,codes,start,day)
    sources.extend(ref(p) for p in files)
    panels={};actions=[];action_sources=[]
    for stock in roster:
        code=stock['code'];folder=Path(report['selected'][code])
        try:
            receipt=read(folder/'success.json')
            if receipt['day']!=day:raise ValueError('stale capture receipt')
            required={'bars.json','adjust.json'}|{'dividends_'+str(y)+'.json' for y in range(int(start[:4]),int(day[:4])+1)}
            if required-set(receipt['files']):raise ValueError('incomplete source receipt')
            for name,expected in receipt['files'].items():
                path=folder/name
                if sha(path)!=expected:raise ValueError('source bytes changed')
                sources.append(ref(path))
            bars=pd.DataFrame(records(folder/'bars.json')).set_index('date').sort_index()
            if bars.index.has_duplicates or bars.index[-1]!=day:raise ValueError('duplicate/stale bars')
            symbol=stock['exchange'].lower()+'.'+code
            if 'code' not in bars or not bars['code'].eq(symbol).all():raise ValueError('provider security identity mismatch')
            events={}
            for path in sorted(folder.glob('dividends_*.json')):
                action_sources.append(ref(path))
                for row in records(path):
                    ex=row.get('dividOperateDate')
                    if not ex or ex>day or ex<start:continue
                    if ex in events:raise ValueError('duplicate corporate event')
                    event_hash=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()
                    events[ex]=dividend(row,code,row.get('source_ref') or 'Baostock/query_dividend_data/'+event_hash)
            rights_path=folder/'historical_rights.json'
            rights_history={}
            if rights_path.exists():
                for right in read(rights_path):
                    ex=right['date']
                    if right['instrument']!=code or ex in rights_history or ex in events:
                        raise ValueError('invalid or conflicting historical rights receipt')
                    rights_history[ex]=right
            hist=anchors.get(code,pd.DataFrame());frames=[];prev_raw=prev_adj=None;overlap=0
            anchor_end=str(hist.index.max()) if not hist.empty else stock['listed_date']
            for change in records(folder/'adjust.json'):
                ex=change.get('dividOperateDate','')
                if anchor_end<ex<=day and ex not in events:
                    raise ValueError('unexplained adjustment event: '+ex)
            if set(rights_history)-set(hist.index):
                raise ValueError('historical rights lacks CSMAR adjusted price anchor')
            # Scan all captured bars, then retain the fixed 270-session warm-up.
            # An existing security needs a real CSMAR anchor, never an arbitrary scale.
            if hist.empty and (stock['listed_date']<str(bars.index[0]) or stock['listed_date']<start):
                raise ValueError('missing CSMAR anchor for existing security')
            for date in sessions:
                if date<start:continue
                if date<stock['listed_date']:continue
                cs=hist.loc[date] if date in hist.index else None
                bar=bars.loc[date] if date in bars.index else None
                if cs is None and bar is None:raise ValueError('missing listed-session bar: '+date)
                if cs is not None:
                    raw={k:number(cs[v],v) for k,v in dict(open='Opnprc',high='Hiprc',low='Loprc',close='Clsprc',volume='Dnshrtrd',amount='Dnvaltrd').items()}
                    adjusted=number(cs['Adjprcwd'],'CSMAR adjusted close')
                    if raw['close']<=0 or adjusted<=0:raise ValueError('invalid CSMAR anchor price')
                    if bar is not None and bar['tradestatus']=='1':
                        for k in ['open','high','low','close']:
                            if abs(raw[k]-number(bar[k],k))>.011:raise ValueError('CSMAR/raw overlap mismatch: '+date+'/'+k)
                        if abs(raw['volume']-number(bar['volume'],'volume'))>1:
                            raise ValueError('CSMAR/share-volume overlap mismatch: '+date)
                        if not np.isclose(raw['amount'],number(bar['amount'],'amount'),rtol=1e-6,atol=1):
                            raise ValueError('CSMAR/CNY-turnover overlap mismatch: '+date)
                        overlap+=1
                    if date in rights_history:
                        right=rights_history[date]
                        if prev_adj is None or bar is None or not np.isclose(
                                prev_adj*raw['close']/number(right['theoretical_reference'],'rights reference'),
                                adjusted,rtol=2e-6,atol=2e-6):
                            raise ValueError('CSMAR historical rights adjusted return mismatch')
                    if prev_raw is not None and bar is not None and date in events:
                        # Historical CSMAR adjusted prices independently anchor
                        # actual shareholder entitlement. Exchange reference may
                        # use a virtual dividend base (e.g. excluded buyback shares).
                        e=events[date];ratio=e['split_numerator']/e['split_denominator']
                        observed=prev_adj*(raw['close']*ratio+e['cash_dividend_per_share'])/prev_raw
                        if not np.isclose(observed,adjusted,rtol=2e-6,atol=2e-6):raise ValueError('CSMAR total-return overlap mismatch')
                else:
                    if bar['tradestatus'] not in {'0','1'}:raise ValueError('unknown trading status')
                    raw={k:number(bar[k],k) for k in ['open','high','low','close','volume','amount']}
                    if raw['close']<=0:raise ValueError('missing observed close / suspension valuation')
                    if prev_raw is None:
                        if date!=stock['listed_date']:raise ValueError('new listing anchor missing')
                        adjusted=raw['close']
                    else:adjusted=total_return_step(prev_adj,prev_raw,raw['close'],number(bar['preclose'],'reference'),events.get(date))
                scale=adjusted/raw['close']
                row={**raw,**{k:raw[k]*scale for k in ['open','high','low','close']},'adjustment_factor':scale}
                row['date']=pd.Timestamp(date);frames.append(row);prev_raw=raw['close'];prev_adj=adjusted
            today=bars.loc[day]
            if today['tradestatus'] not in {'0','1'} or today['isST'] not in {'0','1'}:raise ValueError('unknown daily state')
            # Exchange name is a second current-day ST observation.
            name_st='ST' in stock['name'].upper()
            if name_st!=(today['isST']=='1'):raise ValueError('exchange/vendor ST conflict')
            upper,lower,method=price_limits(code,day,stock['listed_date'],sessions,number(today['preclose'],'limit reference'))
            high=number(today['high'],'high');low=number(today['low'],'low')
            suspended=today['tradestatus']=='0'
            if not suspended and upper is not None and (high>upper+.011 or low<lower-.011):raise ValueError('price outside rule-derived bounds / special regime')
            frame=pd.DataFrame(frames).set_index('date').reindex(dates)
            # Historical states are not asserted from today's roster; used only as
            # feature warm-up. Actual daily states enter the sealed account once.
            for key,value in dict(universe_member=True,is_listed=True,is_delisted=False,listing_date=stock['listed_date'],
                is_suspended=suspended,is_st=name_st,has_market_row=True,limit_status_known=True,
                is_one_price_limit_up=bool(upper is not None and abs(high-low)<1e-8 and abs(high-upper)<.005),
                is_one_price_limit_down=bool(lower is not None and abs(high-low)<1e-8 and abs(low-lower)<.005)).items():
                frame[key]=None;frame.at[dates[-1],key]=value
            panels[code]=frame;actions.extend(events.values())
            provenance.append(dict(code=code,overlap_rows=overlap,anchor='CSMAR' if not hist.empty else 'VERIFIED_IPO_RAW_BASE',
                limit_basis=method,limit_up=upper,limit_down=lower))
        except Exception as exc:issues.append(dict(code=code,reason=str(exc)))
    result=dict(status='BLOCKED' if issues else 'INPUT_ASSEMBLED',day=day,expected=len(codes),assembled=len(panels),issues=issues,
        historical_states_inferred=False,price_limit_rule_sources=[RULE_SOURCE,SZ_RULE_SOURCE],
        price_limit_boundary='Daily-bar rule-derived limits; special regimes fail price-bound/reference consistency checks.',
        cash_tax_basis='gross_before_tax; not investor-specific after-tax dividend returns',provenance=provenance)
    write(out/'admission.json',result)
    if issues:return result
    panel=pd.concat(panels,axis=1).swaplevel(0,1,axis=1).sort_index(axis=1)
    panel.to_parquet(out/'panel.parquet');write(out/'roster.json',roster);write(out/'actions.json',sorted(actions,key=lambda x:x['event_id']))
    sources=list({r['path']:r for r in sources}.values())
    write(out/'coverage.json',dict(through=day,queried_codes=codes,action_sha256=sha(out/'actions.json'),source_files=action_sources))
    write(out/'bundle.json',dict(panel=ref(out/'panel.parquet'),roster=ref(out/'roster.json'),actions=ref(out/'actions.json'),
        action_coverage=ref(out/'coverage.json'),source_files=sources,adjustment_basis='CSMAR_TOTAL_RETURN_EQUIVALENT'))
    return {**result,'bundle':str((out/'bundle.json').resolve())}
