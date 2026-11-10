"""Build MCP-first canonical inputs, retaining every complement and conflict."""
from collections import defaultdict
from pathlib import Path
from datetime import datetime
import json,math,time

import pandas as pd

from .forward_financial_snapshots import sha,save
from .forward_mcp_priority import read,verified_receipt,merge_bars,action_observation
from .forward_market_inputs import records,dividend,assemble
from .forward_csmar_history import load_history, missing_reference_dates


def number(value):
    try:v=float(value)
    except (TypeError,ValueError):return None
    return v if math.isfinite(v) else None


def primary_index(campaign,day,quarantined=None):
    """A successful endpoint in a partial batch remains independently usable."""
    from .forward_signal_timing import collection_allowed
    result={};bindings={}
    contract_path=Path(campaign)/'contract.json'
    timing_contract=read(contract_path) if contract_path.exists() else None
    paths=list((campaign/'market_sources'/day).glob('attempt_*/[0-9]*/*.json'))
    paths+=list((campaign/'primary_gap_sources'/day).glob('*/attempt_*/data.json'))
    for path in sorted(paths):
        if path.name in ('success.json','failure.json','bars_history.json','bars_increment.json'):continue
        try:
            body=read(path)
            if body.get('error_code')!='0' or 'parameters' not in body:continue
            params=body['parameters'];symbol=params.get('code','');code=symbol.split('.')[-1]
            if len(code)!=6 or symbol not in ('sh.'+code,'sz.'+code):continue
            stamp=datetime.fromisoformat(body.get('observed_at_utc',''))
            if stamp.tzinfo is None or not collection_allowed(day,stamp,timing_contract):continue
            endpoint=body.get('endpoint');kind={'query_history_k_data_plus':'bars','query_adjust_factor':'adjust','query_dividend_data':'dividends'}.get(endpoint)
            if not kind:continue
            key=(code,kind,str(params['year']) if kind=='dividends' else '')
            if kind in ('bars','adjust') and params.get('end_date')!=day:continue
            if kind=='bars' and (params.get('adjustflag')!='3' or params.get('frequency')!='d'):continue
            decoded=[dict(zip(body['fields'],v)) for v in body['rows']]
            wrong=[r.get('code') for r in decoded if r.get('code')!=symbol]
            if wrong:
                if quarantined is not None:quarantined.append(dict(path=str(path),sha256=sha(path),requested=symbol,returned=sorted(set(map(str,wrong))),reason='PRIMARY_RESPONSE_SECURITY_MISMATCH'))
                continue
            result[key]=(path,body)
        except (ValueError,KeyError,TypeError):continue
    return result


def calendar(campaign,day,*,warmup=270):
    found={}
    for path in sorted((campaign/'market_sources'/day).glob('attempt_*/calendar_*.json')):
        try:
            r=records(path)
            if r:found[path.name]=(path,r)
        except (ValueError,KeyError):continue
    dates=sorted({r['calendar_date'] for _,rows in found.values() for r in rows if r['is_trading_day']=='1' and r['calendar_date']<=day})[-warmup:]
    if len(dates)!=warmup or dates[-1]!=day:raise ValueError(f'{warmup}-session calendar missing')
    return dates,found


def csmar_events(directory,codes,start,end):
    lookup=defaultdict(list);sources={}
    for path in sorted((Path(directory)/'CD_Dividend').glob('*.parquet')):
        frame=pd.read_parquet(path)
        selected=frame.loc[frame['Stkcd'].isin(codes)&frame['Exdistdt'].between(start,end)&frame['Schedu'].astype(str).isin(['3','3.0'])]
        if selected.empty:continue
        source=str(path.resolve());sources[source]=sha(path)
        for idx,row in selected.iterrows():lookup[(row['Stkcd'],row['Exdistdt'])].append((row.to_dict(),source+'#row='+str(idx)))
    return lookup,sources


def csmar_action(row,event,source):
    cash=number(row.get('Btperdiv'));bonus=number(row.get('Perspt'));transfer=number(row.get('Pertran'))
    description=str(row.get('Annocont') or '')
    if cash is None or abs(cash-event['cash_dividend_per_share'])>1e-8:raise ValueError('CSMAR/MCP cash conflict or unknown')
    # The zero comes from the MCP event, and requires an explicitly cash-only
    # source description. It is not a default for missing entitlement fields.
    cash_only='派' in description and not any(t in description for t in ('送','转','配'))
    if bonus is None and cash_only and event['per_share_bonus']==0:bonus=0.
    if bonus is None or abs(bonus-event['per_share_bonus'])>1e-8:raise ValueError('CSMAR/MCP bonus semantics unknown or conflicting')
    clean=lambda k:None if pd.isna(row.get(k)) else row.get(k)
    result=dict(dividRegistDate=clean('Regdt'),dividOperateDate=event['ex_date'],dividPayDate=clean('Divdt'),
        dividStockMarketDate=clean('Paydt'),dividCashPsBeforeTax=cash,dividStocksPs=bonus,
        dividReserveToStockPs=transfer,dividCashStock=description,source_ref=source)
    dividend(result,event['code'],source)
    return result


def settle_action(event, primary_rows, csmar_rows, mcp_source):
    """Missing fields may be complemented; contradictory observations cannot."""
    code=event['code'];ex=event['ex_date'];observed=[];candidates=[]
    for row,source in primary_rows:
        observed.append(row)
        try:
            dividend(row,code,source)
            candidates.append({**row,'source_ref':source+' + '+mcp_source})
        except (ValueError,TypeError,KeyError):pass
    for row,source in csmar_rows:
        observed.append(dict(dividCashPsBeforeTax=row.get('Btperdiv'),dividStocksPs=row.get('Perspt'),
            dividReserveToStockPs=row.get('Pertran'),dividRegistDate=row.get('Regdt'),
            dividPayDate=row.get('Divdt'),dividStockMarketDate=row.get('Paydt')))
        try:candidates.append(csmar_action(row,event,source+' + '+mcp_source))
        except (ValueError,TypeError,KeyError):pass
    numeric={'dividCashPsBeforeTax':event['cash_dividend_per_share'],'dividStocksPs':event['per_share_bonus'],
             'dividReserveToStockPs':None}
    for field,expected in numeric.items():
        values=[number(r.get(field)) for r in observed];values=[v for v in values if v is not None]
        if expected is not None:values.append(expected)
        if values and max(values)-min(values)>1e-8:
            return None,['ACTION_VALUE_CONFLICT:'+ex+':'+field]
    for field in ('dividRegistDate','dividPayDate','dividStockMarketDate'):
        values={str(r[field]) for r in observed if r.get(field) is not None and not pd.isna(r[field]) and str(r[field]).strip()}
        if len(values)>1:return None,['ACTION_DATE_CONFLICT:'+ex+':'+field]
    return (candidates[0] if candidates else None),[]


def build(campaign,csmar_dir,day,out,*,warmup=270):
    campaign=Path(campaign).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    roster_path=campaign/'daily_sources'/day/'current_roster.json';roster=read(roster_path)['roster'];codes={r['code'] for r in roster}
    recent_path=campaign/'dated_sources'/day/'latest.json';recent=read(recent_path)
    required_path=campaign/'mcp_required'/day/'latest.json';required=read(required_path)
    if recent['day']!=day or required['day']!=day or any(r['roster_sha256']!=sha(roster_path) for r in (recent,required)):
        raise ValueError('mixed source scope mismatch')
    quarantined=[];primary=primary_index(campaign,day,quarantined);dates,calendars=calendar(campaign,day,warmup=warmup);start=dates[0]
    save(out/'quarantined_primary_sources.json',quarantined)
    old_admission=read(campaign/'state_admissions'/day/'latest.json')
    old_readiness=read(old_admission['fallback_readiness'])
    initial_missing={r['code']:r['missing_listed_dates'] for r in read(old_readiness['stocks'])}
    cs,cs_sources=csmar_events(csmar_dir,codes,start,day)
    cs_dates=defaultdict(set)
    for code,ex in cs:cs_dates[code].add(ex)
    from .csmar_settlement import dictionary_binding
    dictionary=dictionary_binding(Path(__file__).resolve().parents[1]/'data/shufe_raw/_dicts/CD_Dividend.txt')
    cs_sources[dictionary['path']]=dictionary['sha256']
    # Bind immutable copies, never mutable latest.json convenience pointers.
    history_bars, history_sources = load_history(csmar_dir, codes, start, day)
    bindings={**cs_sources, **history_sources}
    history_code = Path(__file__).with_name('forward_csmar_history.py').resolve()
    bindings[str(history_code)] = sha(history_code)
    for label,path in [('roster',roster_path),('recent',recent_path),('required',required_path)]:
        pinned=out/(label+'_source.json');pinned.write_bytes(path.read_bytes());bindings[str(pinned)]=sha(pinned)
    canonical=out/'canonical';canonical.mkdir();selected={};jobs={};audit=[];all_conflicts=[]
    for name,(p,_) in calendars.items():(canonical/name).write_bytes(p.read_bytes());bindings[str(p)]=sha(p)
    def bind(p):bindings[str(Path(p).resolve())]=sha(p)
    def need(code,kind,reason,year=None):
        key=code+'_'+kind+('_'+str(year) if year else '')
        jobs.setdefault(key,dict(key=key,code=code,kind=kind,year=year,start=start,end=day,reasons=[]))['reasons'].append(reason)
    for stock in roster:
        code=stock['code'];preferred=[];source_paths=[];issues=[]
        for key,(_,body) in primary.items():
            if key[0]==code and body['parameters']['code']!=stock['exchange'].lower()+'.'+code:raise ValueError('primary parameter exchange mismatch')
        for folder in [required['selected'].get('history/'+code),recent['selected'].get(code)]:
            if not folder:continue
            folder=Path(folder);receipt=verified_receipt(folder)
            for n in receipt['files']:bind(folder/n)
            raw=pd.read_parquet(folder/'raw.parquet')
            ref=str(folder/receipt.get('response_file','response.json'))
            part=[{**r,'source_ref':ref} for r in raw.to_dict('records') if start<=r['date']<=day]
            preferred,_,conflicts=merge_bars(preferred,part,code);all_conflicts+=conflicts
            # merge_bars provenance is carried into the final per-cell receipt.
            for r in preferred:r['source_ref']=r.get('source_ref',ref);r.pop('field_sources',None)
        prior=primary.get((code,'bars',''));complement=[]
        if prior:
            p,body=prior;bind(p)
            for values in body['rows']:
                row=dict(zip(body['fields'],values))
                if row.get('code')!=stock['exchange'].lower()+'.'+code:raise ValueError('primary exchange mismatch')
                if not start<=row['date']<=day:continue
                complement.append(dict(date=row['date'],instrument=code,source_ref=str(p),
                    **{f:number(row.get(f)) for f in ('open','high','low','close','volume','amount','preclose')},
                    tradestatus=row.get('tradestatus'),isST=row.get('isST')))
            if len({r['date'] for r in complement})!=len(complement):raise ValueError('duplicate primary code/date')
        for row in preferred:
            if (row.get('volume') or 0)>0 and (row.get('amount') or 0)>0:row['tradestatus']='1'
        complement.extend(history_bars.get(code, []))
        combined,fills,conflicts=merge_bars(preferred,complement,code);all_conflicts+=conflicts
        for row in combined:
            if row.get('tradestatus') is None and (row.get('volume') or 0)>0 and (row.get('amount') or 0)>0:
                row['tradestatus']='1';row['field_sources']['tradestatus']='derived:positive dated trades'
        # References after the CSMAR anchor are a separate required field. MCP
        # OHLCV never silently stands in for a supplier ex-right reference.
        missing_references = missing_reference_dates(combined, dates, stock['listed_date'])
        if missing_references:need(code,'bars','Missing dated preclose / historical states / remaining raw dates: '+','.join(missing_references))
        missing_old=set(initial_missing.get(code,[]))-{r['date'] for r in combined}
        if missing_old:need(code,'bars','Missing observed historical dates: '+','.join(sorted(missing_old)))
        action_folder=required['selected'].get('actions/'+code);events=[];action_complete=False
        if action_folder:
            folder=Path(action_folder);receipt=verified_receipt(folder)
            for n in receipt['files']:bind(folder/n)
            body=read(folder/receipt['response_file'])
            if body['request']!={'thscode':code+'.'+stock['exchange'],'from':start,'to':day}:raise ValueError('action query scope mismatch')
            observation=action_observation(body['response'],code+'.'+stock['exchange'],start,day)
            events=observation['events'];action_complete=bool(events)
        else:issues.append('MCP_ACTION_QUERY_PENDING')
        yearly={};event_rows=[]
        for year in range(int(start[:4]),int(day[:4])+1):
            item=primary.get((code,'dividends',str(year)))
            if item:
                p,b=item;bind(p);yearly[year]=[dict(zip(b['fields'],v)) for v in b['rows']]
        if not events and len(yearly)!=int(day[:4])-int(start[:4])+1:
            for year in range(int(start[:4]),int(day[:4])+1):
                if year not in yearly:need(code,'dividends','MCP empty/unavailable is not zero-event coverage',year)
        for event in events:
            ex=event['ex_date'];matches=[r for rs in yearly.values() for r in rs if r.get('dividOperateDate')==ex]
            primary_rows=[(r,str(primary[(code,'dividends',str(int(ex[:4])))][0])) for r in matches]
            chosen,problems=settle_action(event,primary_rows,cs.get((code,ex),[]),str(action_folder))
            issues.extend(problems)
            if chosen is None:need(code,'dividends','Missing/conflicting settlement fields for '+ex,int(ex[:4]))
            else:event_rows.append(chosen)
        if not events and len(yearly)==int(day[:4])-int(start[:4])+1:
            action_complete=True
            event_rows=[{**r,'source_ref':str(primary[(code,'dividends',str(y))][0])} for y,rs in yearly.items() for r in rs if start<=str(r.get('dividOperateDate',''))<=day]
        # Full-query disagreements are retained; no source wins by priority alone.
        if events:
            exs={e['ex_date'] for e in events}
            if cs_dates[code]-exs:issues.append('MCP_CSMAR_EVENT_SET_CONFLICT')
            for rs in yearly.values():
                if any(start<=str(r.get('dividOperateDate',''))<=day and r['dividOperateDate'] not in exs for r in rs):
                    issues.append('MCP_PRIMARY_EVENT_SET_CONFLICT')
        folder=canonical/code;folder.mkdir()
        bar_fields=['date','code','open','high','low','close','preclose','volume','amount','tradestatus','isST']
        bars=[]
        for row in combined:
            r={**row,'code':stock['exchange'].lower()+'.'+code}
            bars.append([r.get(k) for k in bar_fields])
        save(folder/'bars.json',dict(error_code='0',endpoint='MCP_FIRST_CANONICAL_WITH_SOURCE_BOUND_COMPLEMENTS',fields=bar_fields,rows=bars))
        save(folder/'field_provenance.json',dict(code=code,rows=combined,filled_cells=fills,conflicts=conflicts,issues=issues))
        adjustments=primary.get((code,'adjust',''))
        if adjustments:
            p,b=adjustments;bind(p);save(folder/'adjust.json',b)
        elif events:
            save(folder/'adjust.json',dict(error_code='0',endpoint='HITHINK_MCP_EVENT_DATES',fields=['code','dividOperateDate'],rows=[[stock['exchange'].lower()+'.'+code,e['ex_date']] for e in events]))
        else:need(code,'adjust','MCP empty/unavailable needs primary adjustment-event query')
        for year in range(int(start[:4]),int(day[:4])+1):
            rs=[r for r in event_rows if str(r.get('dividOperateDate','')).startswith(str(year))]
            fields=sorted({k for r in rs for k in r})
            save(folder/('dividends_'+str(year)+'.json'),dict(error_code='0',endpoint='SOURCE_BOUND_MCP_CSMAR_PRIMARY_EVENT_JOIN',fields=fields,rows=[[r.get(k) for k in fields] for r in rs]))
        ready=bool(combined) and action_complete and not issues and not conflicts and not any(j['code']==code for j in jobs.values())
        if ready:
            save(folder/'success.json',dict(day=day,files={p.name:sha(p) for p in folder.iterdir() if p.is_file()}));selected[code]=str(folder)
        audit.append(dict(code=code,mcp_raw_rows=len(preferred),combined_rows=len(combined),filled_cells=len(fills),mcp_events=len(events),settlement_events=len(event_rows),issues=issues,ready=ready))
    save(out/'stocks.json',audit);save(out/'conflicts.json',all_conflicts)
    gaps=dict(day=day,start=start,roster_sha256=sha(roster_path),jobs=list(jobs.values()))
    save(out/'gap_plan.json',gaps)
    report=dict(day=day,selected=selected,requested=len(roster),captured=len(selected),source_files=[dict(path=p,sha256=h) for p,h in bindings.items()])
    save(out/'canonical_report.json',report)
    result=dict(day=day,status='MIXED_INPUT_BLOCKED',expected=len(roster),canonical_ready=len(selected),
        complement_jobs=len(jobs),conflicts=len(all_conflicts),gap_plan=str(out/'gap_plan.json'),stocks=str(out/'stocks.json'),
        mcp_source_priority=True,bundle=None)
    if len(selected)==len(roster) and not all_conflicts:
        assembled=assemble(out/'canonical_report.json',roster_path,csmar_dir,out/'assembled',warmup=warmup)
        result.update(status=assembled['status'],bundle=assembled.get('bundle'),admission=str(out/'assembled/admission.json'))
    save(out/'result.json',result)
    return result
