"""Build MCP-first canonical inputs, retaining every complement and conflict."""
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from datetime import datetime
import json,math,time

import pandas as pd

from .forward_financial_snapshots import sha,save
from .forward_mcp_priority import read,verified_receipt,merge_bars,action_observation
from .forward_market_inputs import records,dividend,assemble,load_csmar
from .forward_csmar_history import load_history, missing_reference_dates
from .forward_history_evidence import accept_volume_tolerance,adjudicate_volume,load_history_evidence
from .forward_reference_evidence import apply_references,archived_halt_marks,archived_references,dated_reference_rows,load_batched_preclose,load_reference_report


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


def csmar_terms(row, ex_date):
    """Keep CSMAR's send and reserve-conversion fields separate."""
    description = row.get('Annocont')
    description = '' if pd.isna(description) else str(description)
    bonus = number(row.get('Perspt'))
    reserve = number(row.get('Pertran'))
    if '派' in description and not any(token in description for token in ('送', '转', '配')):
        bonus = 0. if bonus is None else bonus
        reserve = 0. if reserve is None else reserve
    return dict(
        dividOperateDate=ex_date, dividRegistDate=row.get('Regdt'),
        dividPayDate=row.get('Divdt'), dividStockMarketDate=row.get('Paydt'),
        dividCashPsBeforeTax=number(row.get('Btperdiv')), dividStocksPs=bonus,
        dividReserveToStockPs=reserve, dividCashStock=description,
    )


def csmar_action(row, event, source):
    chosen, issues = settle_action(event, [], [(row, source)], source)
    if chosen is None:
        raise ValueError(issues[0] if issues else 'CSMAR settlement is incomplete')
    return chosen


def within_mcp_tolerance(observed, chosen):
    observed, chosen = Decimal(str(observed)), Decimal(str(chosen))
    return abs(observed - chosen) <= abs(chosen) * Decimal('.03')


def prefer_mcp_cash(event, observations, mcp_source, parse_number):
    field = 'dividCashPsBeforeTax'
    chosen = parse_number(event.get('cash_dividend_per_share'))
    if chosen is None or chosen < 0:
        raise ValueError('invalid MCP cash entitlement')
    dated_observations = []
    for row, source in observations:
        value = parse_number(row.get(field))
        if value is not None and value < 0:
            raise ValueError('negative observed cash entitlement')
        if value is not None:
            dated_observations.append(dict(source=str(source), value=value))
    receipt = dict(source=str(mcp_source), value=chosen, observations=dated_observations, tolerance=0.03,
                   has_difference=any(abs(r['value'] - chosen) > 1e-8 for r in dated_observations))
    if any(not within_mcp_tolerance(r['value'], chosen)
           for r in dated_observations):
        raise ValueError('cash entitlement differs from MCP by more than 3%')
    normalized = [({**row, field: chosen}, source) for row, source in observations]
    return normalized, receipt


def settle_action(event, primary_rows, csmar_rows, mcp_source, *, mcp_primary_cash=False):
    """Match MCP's aggregate share increase against observed component terms."""
    code, ex = event['code'], event['ex_date']
    observations = list(primary_rows) + [(csmar_terms(row, ex), source) for row, source in csmar_rows]
    result = dict(dividOperateDate=ex)
    if mcp_primary_cash:
        try:
            observations, cash_receipt = prefer_mcp_cash(event, observations, mcp_source, number)
        except ValueError as exc:
            return None, [f'ACTION_CASH_INVALID:{ex}:{exc}']
        if cash_receipt['has_difference'] or not cash_receipt['observations']:
            result['cash_reconciliation'] = cash_receipt
    for field in ('dividCashPsBeforeTax', 'dividStocksPs', 'dividReserveToStockPs'):
        observations_for_field = []
        for row, source in observations:
            value = number(row.get(field))
            text = str(row.get('dividCashStock') or '')
            if value is None and field != 'dividCashPsBeforeTax' and '派' in text and not any(
                    token in text for token in ('送', '转', '配')):
                value = 0.
            if value is not None:
                observations_for_field.append(dict(source=str(source), value=value))
        values = [row['value'] for row in observations_for_field]
        if field == 'dividCashPsBeforeTax' and values:
            values.append(event['cash_dividend_per_share'])
        if values and min(values) < 0:
            return None, [f'ACTION_VALUE_CONFLICT:{ex}:{field}']
        if values and max(values) - min(values) > 1e-8:
            if not mcp_primary_cash or any(not within_mcp_tolerance(value, values[0]) for value in values):
                return None, [f'ACTION_VALUE_CONFLICT:{ex}:{field}']
            result.setdefault('share_component_reconciliation', {})[field] = dict(
                value=values[0], observations=observations_for_field, tolerance=0.03)
        result[field] = values[0] if values else None

    bonus, reserve = result['dividStocksPs'], result['dividReserveToStockPs']
    if bonus is None or reserve is None or result['dividCashPsBeforeTax'] is None:
        return None, [f'ACTION_ENTITLEMENT_MISSING:{ex}']
    combined = Decimal(str(bonus)) + Decimal(str(reserve))
    mcp_combined = event['per_share_bonus']
    combined_matches = (within_mcp_tolerance(combined, mcp_combined) if mcp_primary_cash
                        else abs(float(combined) - mcp_combined) <= 1e-8)
    if not combined_matches:
        return None, [f'ACTION_VALUE_CONFLICT:{ex}:combined_share_entitlement']
    if mcp_primary_cash and abs(float(combined) - mcp_combined) > 1e-8:
        result['share_reconciliation'] = dict(mcp_total=mcp_combined, combined_source_value=float(combined),
                                              tolerance=0.03)
    if bonus == reserve == result['dividCashPsBeforeTax'] == 0:
        return None, [f'ACTION_EVENT_TYPE_UNRESOLVED:{ex}']

    for field in ('dividRegistDate', 'dividPayDate', 'dividStockMarketDate'):
        values = {str(row[field]) for row, _ in observations
                  if row.get(field) is not None and not pd.isna(row[field]) and str(row[field]).strip()}
        if len(values) > 1:
            return None, [f'ACTION_DATE_CONFLICT:{ex}:{field}']
        result[field] = next(iter(values), None)
    result['dividCashStock'] = next((row['dividCashStock'] for row, _ in observations
                                    if row.get('dividCashStock')), '')
    result['source_ref'] = ' + '.join(dict.fromkeys([*(str(source) for _, source in observations), str(mcp_source)]))
    try:
        dividend(result, code, result['source_ref'])
    except (ValueError, TypeError, KeyError) as exc:
        return None, [f'ACTION_SETTLEMENT_INVALID:{ex}:{exc}']
    return result, []


def bound_snapshot_precloses(states,roster_path,bindings):
    """Use the provider set and exact snapshot bytes that passed state replay."""
    from .forward_state_evidence import execution_source_qualified
    from scripts.collect_forward_fallback import normalize
    if not execution_source_qualified(states):
        raise ValueError('single-source snapshot not qualified for reference supplementation')
    roster_path=Path(roster_path).resolve()
    pinned=states['sources_sha256']
    if pinned.get(str(roster_path))!=sha(roster_path):
        raise ValueError('state and reference roster mismatch')
    fallback=Path(states['replay']['fallback_path']).resolve()
    if pinned.get(str(fallback))!=sha(fallback):
        raise ValueError('state snapshot selection changed')
    bindings[str(fallback)]=pinned[str(fallback)]
    run=Path(read(fallback)['run_path'])
    providers=('hithink',) if states.get('source_mode')=='hithink_only' else ('akshare','hithink')
    codes={row['code'] for row in states['rows']}
    quotes={};paths=[]
    for provider in providers:
        folder=run/provider;receipt=verified_receipt(folder)
        for name in ('success.json',*receipt['files']):
            path=(folder/name).resolve()
            digest=sha(path) if name=='success.json' else receipt['files'][name]
            if pinned.get(str(path))!=digest:
                raise ValueError('reference snapshot not bound to admitted states')
            bindings[str(path)]=digest
        response=folder/'response.json';paths.append(str(response.resolve()))
        rows=normalize(read(response)['records'],provider,codes)
        quotes[provider]={r['code']:r['preclose'] for r in rows}
        if set(quotes[provider])!=codes:raise ValueError('incomplete reference snapshot')
    return quotes,paths


def build(campaign,csmar_dir,day,out,*,historical_evidence=None,recent_halts=None,reference_report=None,
          volume_max_relative_error=None,batched_preclose_report=None,warmup=270,csmar_action_paths=()):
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
    readiness={r['code']:r for r in read(old_readiness['stocks'])}
    initial_missing={code:r['missing_listed_dates'] for code,r in readiness.items()}
    cs,cs_sources=csmar_events(csmar_dir,codes,start,day)
    cs_dates=defaultdict(set)
    for code,ex in cs:cs_dates[code].add(ex)
    from .csmar_settlement import dictionary_binding
    dictionary=dictionary_binding(Path(__file__).resolve().parents[1]/'data/shufe_raw/_dicts/CD_Dividend.txt')
    cs_sources[dictionary['path']]=dictionary['sha256']
    # Bind immutable copies, never mutable latest.json convenience pointers.
    history_bars, history_sources = load_history(csmar_dir, codes, start, day)
    bindings={**cs_sources, **history_sources}
    action_evidence = None
    if csmar_action_paths:
        from .forward_csmar_actions import CsmarActionEvidence
        from .forward_state_evidence import verified_states,execution_source_qualified
        action_evidence = CsmarActionEvidence(csmar_action_paths,start,day,roster,read(campaign/'contract.json'))
        bindings.update(action_evidence.refs)
        dividend_source = action_evidence.table_source['dividend']
        for code, rows in action_evidence.rows['dividend'].items():
            for ex, row in rows:
                if str(row['Schedu']) not in ('3','3.0'):
                    continue
                cs.setdefault((code,ex),[]).append((row,dividend_source))
                cs_dates[code].add(ex)
        state_path = Path(old_admission['states']).resolve()
        state = verified_states(state_path)
        if not execution_source_qualified(state) or state['day'] != day or state['blocked'] or {row['code'] for row in state['rows']} != codes:
            raise ValueError('CSMAR complement requires complete source-bound execution states')
        bindings[str(state_path)] = sha(state_path)
        for row in state['rows']:
            code = row['code']
            if any(b['date']==day for b in history_bars.get(code,())):
                history_bars[code].append(dict(date=day,instrument=code,source_ref=str(state_path),
                    tradestatus='0' if row['is_suspended'] else '1',isST='1' if row['is_st'] else '0'))
    history_code = Path(__file__).with_name('forward_csmar_history.py').resolve()
    bindings[str(history_code)] = sha(history_code)
    halts={};volume={};halt_receipts=[];volume_receipts=[]
    if historical_evidence is not None or recent_halts is not None:
        if historical_evidence is None or recent_halts is None:
            raise ValueError('both historical evidence files are required')
        halts,volume,evidence_bindings=load_history_evidence(
            campaign,csmar_dir,roster,dates,historical_evidence,recent_halts,primary_index,
            dated_marks=primary if reference_report is not None else None)
        bindings.update(evidence_bindings)
    references=None;archives={};archive_bindings={};reference_receipts=[];archive_receipts=[]
    snapshot_quotes={};current_halts={};current_halt_receipts=[];snapshot_paths=[]
    batched_preclose={};batched_added=[]
    if batched_preclose_report is not None:
        if reference_report is None:
            raise ValueError('batched pre-close requires dated reference evidence')
        batched_preclose, batch_bindings=load_batched_preclose(batched_preclose_report,day,roster_path,roster)
        bindings.update(batch_bindings)
    if reference_report is not None:
        references,reference_bindings=load_reference_report(reference_report,day,roster_path)
        bindings.update(reference_bindings)
        from .forward_state_evidence import verified_states
        state_path=Path(old_admission['states']).resolve()
        if not csmar_action_paths:state=verified_states(state_path)
        if state['day']!=day or state['requested']!=len(roster) or state['ready']!=len(roster):
            raise ValueError('complete same-day execution states required for reference supplementation')
        snapshot_quotes,snapshot_paths=bound_snapshot_precloses(state,roster_path,bindings)
        bindings[str(state_path)]=sha(state_path)
        for row in state['rows']:
            if row['state_kind']=='FULL_DAY_SUSPENSION' and row['status']=='STATE_READY':
                path=row['state_source_refs']['suspension'];digest=state['sources_sha256'][path]
                if sha(path)!=digest:raise ValueError('same-day halt evidence changed')
                bindings[path]=digest;current_halts[row['code']]=[path]
        if historical_evidence is not None:
            basis=read(historical_evidence)['summary']['basis_day']
            if basis<day:
                archives=primary_index(campaign,basis)
                old_result=read(campaign/'mcp_assembled'/basis/'latest.json')
                old_report=Path(old_result['stocks']).parent/'canonical_report.json'
                archive_bindings={r['path']:r['sha256'] for r in read(old_report)['source_files']}
                bindings[str(old_report)]=sha(old_report)
    for label,path in [('roster',roster_path),('recent',recent_path),('required',required_path)]:
        pinned=out/(label+'_source.json');pinned.write_bytes(path.read_bytes());bindings[str(pinned)]=sha(pinned)
    canonical=out/'canonical';canonical.mkdir();selected={};jobs={};audit=[];all_conflicts=[]
    for name,(p,_) in calendars.items():(canonical/name).write_bytes(p.read_bytes());bindings[str(p)]=sha(p)
    def bind(p):bindings[str(Path(p).resolve())]=sha(p)
    volume_anchors={};volume_anchor_sources=[];tolerance_receipts=[]
    if volume_max_relative_error is not None:
        volume_max_relative_error=Decimal(str(volume_max_relative_error))
        if not volume_max_relative_error.is_finite() or not Decimal('0')<volume_max_relative_error<=Decimal('.03'):
            raise ValueError('historical volume tolerance must be within (0, .03]')
        primary_codes={code for code,kind,_ in primary if kind=='bars'}&codes
        if primary_codes:
            volume_anchors,anchor_files=load_csmar(csmar_dir,primary_codes,start,day)
            volume_anchor_sources=[str(p.resolve()) for p in anchor_files]
            for path in anchor_files:bind(path)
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
        combined,fills,conflicts=merge_bars(preferred,complement,code)
        resolved,conflicts=adjudicate_volume(combined,conflicts,volume.get(code,{}))
        volume_receipts.extend(dict(code=code,**item) for item in resolved)
        accepted=[]
        if prior and volume_max_relative_error is not None:
            accepted,conflicts=accept_volume_tolerance(combined,conflicts,volume_anchors.get(code),
                before=day,limit=volume_max_relative_error,primary_source=str(prior[0]),anchor_sources=volume_anchor_sources)
            tolerance_receipts.extend(accepted)
        for row in combined:
            if row.get('tradestatus') is None and (row.get('volume') or 0)>0 and (row.get('amount') or 0)>0:
                row['tradestatus']='1';row['field_sources']['tradestatus']='derived:positive dated trades'
        historical_halts=halts.get(code,{})
        by_date={r['date']:r for r in combined}
        archive_marks,archive_source=archived_halt_marks(
            archives.get((code,'bars','')),archive_bindings,code,stock['exchange'],historical_halts,day)
        if archive_source:
            bindings[archive_source]=archive_bindings[archive_source]
        for mark in archive_marks:
            date=mark['date'];current=by_date.get(date)
            if current is not None and (current.get('tradestatus')!='0' or any(
                current.get(k) is not None and abs(current[k]-mark[k])>(.011 if k in ('open','high','low','close','preclose') else 0)
                for k in ('open','high','low','close','preclose','volume','amount'))):
                continue
            if current is None:
                current=dict(date=date,instrument=code,field_sources={});by_date[date]=current
            for k,v in mark.items():
                if k not in ('date','instrument','source_ref') and current.get(k) is None and v is not None:
                    current[k]=v;current['field_sources'][k]=archive_source
            archive_receipts.append(dict(code=code,date=date,source=archive_source,halt_sources=historical_halts[date]))
        combined=[by_date[d] for d in sorted(by_date)]
        stock_halts={**historical_halts,**({day:current_halts[code]} if code in current_halts else {})}
        if references is not None:
            for date,sources in stock_halts.items():
                bar=by_date.get(date)
                if bar and bar.get('tradestatus')=='0' and all(bar.get(k) in (None,0) for k in ('volume','amount')):
                    for field in ('volume','amount'):
                        if bar.get(field) is None:
                            bar[field]=0.;bar['field_sources'][field]='verified no trading: '+' + '.join(sources)
        stock_references=[]
        action_folder=required['selected'].get('actions/'+code);events=[];action_complete=False
        if action_folder:
            folder=Path(action_folder);receipt=verified_receipt(folder)
            for n in receipt['files']:bind(folder/n)
            body=read(folder/receipt['response_file'])
            if body['request']!={'thscode':code+'.'+stock['exchange'],'from':start,'to':day}:raise ValueError('action query scope mismatch')
            observation=action_observation(body['response'],code+'.'+stock['exchange'],start,day)
            events=observation['events'];action_complete=bool(events)
        else:issues.append('MCP_ACTION_QUERY_PENDING')
        if references is not None and code in references['selected']:
            receipt=references['selected'][code]
            observed,source=dated_reference_rows(receipt,code,stock['exchange'],day)
            bindings[source]=receipt['sha256']
            older,older_source=archived_references(archives.get((code,'bars','')),archive_bindings,
                                                  code,stock['exchange'],start,day)
            if older_source:
                bindings[older_source]=archive_bindings[older_source]
                added,disputed=apply_references(combined,older,older_source)
                stock_references.extend(added);conflicts.extend(dict(code=code,**item) for item in disputed)
            for date,(fields,batch_source) in batched_preclose.get(code,{}).items():
                bar=by_date.get(date)
                if bar is None:
                    continue
                added,disputed=apply_references([bar],{date:fields},batch_source)
                stock_references.extend(added)
                batched_added.extend(dict(code=code,**item) for item in added)
                conflicts.extend(dict(code=code,**item) for item in disputed)
            ex_dates={e['ex_date'] for e in events}|cs_dates[code]
            for year in range(int(start[:4]),int(day[:4])+1):
                current=primary.get((code,'dividends',str(year)))
                if current:
                    _,response=current
                    ex_dates.update(dict(zip(response['fields'],v)).get('dividOperateDate') for v in response['rows'])
            adjustment=primary.get((code,'adjust',''))
            if adjustment:
                _,response=adjustment
                ex_dates.update(dict(zip(response['fields'],v)).get('dividOperateDate') for v in response['rows'])
            observed={date:row for date,row in observed.items() if date==day or date not in ex_dates}
            quotes=[provider.get(code) for provider in snapshot_quotes.values()]
            added,ref_conflicts=apply_references(combined,observed,source,today=day,current_quotes=quotes)
            stock_references.extend(added)
            reference_receipts.extend(dict(code=code,**item) for item in stock_references)
            conflicts.extend(dict(code=code,**item) for item in ref_conflicts)
        all_conflicts+=conflicts
        # References after the CSMAR anchor are a separate required field. MCP
        # OHLCV never silently stands in for a supplier ex-right reference.
        if references is None:
            missing_references = missing_reference_dates(combined, dates, stock['listed_date'])
            if missing_references:need(code,'bars','Missing dated preclose / historical states / remaining raw dates: '+','.join(missing_references))
        else:
            anchor=readiness[code]['csmar_latest'] or stock['listed_date']
            missing_ref={r['date'] for r in combined if r.get('preclose') is None and
                         (r['date']>anchor or r['date'] in initial_missing.get(code,()))}
            if by_date.get(day,{}).get('preclose') is None:missing_ref.add(day)
            if missing_ref:
                need(code,'bars','Missing dated reference prices: '+','.join(sorted(missing_ref)))
        missing_valuation=set()
        for date,sources in sorted(stock_halts.items()):
            bar=by_date.get(date,{})
            if bar.get('tradestatus')=='1' or any((bar.get(k) or 0)>0 for k in ('volume','amount')):
                status='HALT_CONFLICTS_WITH_TRADING';issues.append(status+':'+date)
            elif bar.get('tradestatus')=='0' and all(number(bar.get(k)) is not None for k in ('open','high','low','close','volume','amount','preclose')) and bar['close']>0 and bar['preclose']>0:
                status='HALT_WITH_OBSERVED_VALUATION'
            else:
                status='HALT_WITHOUT_OBSERVED_VALUATION';missing_valuation.add(date)
            target=current_halt_receipts if date==day else halt_receipts
            target.append(dict(code=code,date=date,status=status,sources=sources))
        if missing_valuation:
            need(code,'bars','Verified full-day halt lacks observed valuation: '+','.join(sorted(missing_valuation)))
        missing_old=set(initial_missing.get(code,[]))-set(by_date)-set(historical_halts)
        if missing_old:need(code,'bars','Missing observed historical dates: '+','.join(sorted(missing_old)))
        yearly={};event_rows=[]
        for year in range(int(start[:4]),int(day[:4])+1):
            item=primary.get((code,'dividends',str(year)))
            if item:
                p,b=item;bind(p);yearly[year]=[dict(zip(b['fields'],v)) for v in b['rows']]
        verified_empty = False
        if action_evidence is not None and action_folder and not events:
            response = body['response']
            # The raw MCP business status is required in addition to the normalized receipt.
            envelope = response.get('structuredContent')
            if envelope is None:
                texts = [part['text'] for part in response.get('content',[]) if part.get('type')=='text']
                envelope = json.loads(texts[0]) if len(texts)==1 else {}
            adjustment = primary.get((code,'adjust',''))
            has_primary_event = bool(cs_dates[code]) or any(
                start <= str(r.get('dividOperateDate','')) <= day for rs in yearly.values() for r in rs)
            if adjustment:
                _, raw_adjustments = adjustment
                has_primary_event |= any(
                    start <= str(dict(zip(raw_adjustments['fields'],v)).get('dividOperateDate','')) <= day
                    for v in raw_adjustments['rows'])
            verified_empty = action_evidence.confirms_empty(code,envelope,has_primary_event,combined)
            action_complete |= verified_empty
            if any(action_evidence.rows[name].get(code) for name in ('distribution','rights','factors')):
                issues.append('MCP_CSMAR_EVENT_SET_CONFLICT')
        rights_history = []
        if not events and not verified_empty and len(yearly)!=int(day[:4])-int(start[:4])+1:
            for year in range(int(start[:4]),int(day[:4])+1):
                if year not in yearly:need(code,'dividends','MCP empty/unavailable is not zero-event coverage',year)
        for event in events:
            ex=event['ex_date'];matches=[r for rs in yearly.values() for r in rs if r.get('dividOperateDate')==ex]
            primary_rows=[(r,str(primary[(code,'dividends',str(int(ex[:4])))][0])) for r in matches]
            if action_evidence and action_evidence.on('rights',code,ex):
                try:
                    rights = action_evidence.historical_rights(event,combined)
                    if primary_rows or cs.get((code,ex)):
                        raise ValueError('Conflicting ordinary distribution on rights ex-date')
                    rights_history.append(rights)
                    continue
                except (ValueError,TypeError,KeyError,ArithmeticError) as exc:
                    issues.append('HISTORICAL_RIGHTS_UNRESOLVED:'+ex+':'+str(exc))
                    need(code,'dividends','Missing/conflicting settlement fields for '+ex,int(ex[:4]))
                    continue
            csmar_rows=cs.get((code,ex),[])
            if action_evidence:
                # Older Parquet exports encode missing scalar fields as NaN.
                csmar_rows=[({key:None if pd.isna(value) else value for key,value in row.items()},source)
                            for row,source in csmar_rows]
                try:
                    primary_rows,csmar_rows=action_evidence.share_terms(event,primary_rows,csmar_rows)
                    primary_rows,csmar_rows=action_evidence.cash_terms(event,primary_rows,csmar_rows)
                except (ValueError,TypeError,ArithmeticError) as exc:
                    issues.append('CSMAR_ACTION_FIELDS_INVALID:'+ex+':'+str(exc))
                    need(code,'dividends','Missing/conflicting settlement fields for '+ex,int(ex[:4]))
                    continue
            chosen,problems=settle_action(event,primary_rows,csmar_rows,str(action_folder),
                                          mcp_primary_cash=True)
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
        save(folder/'field_provenance.json',dict(code=code,rows=combined,filled_cells=fills,conflicts=conflicts,
             issues=issues,verified_historical_halts=historical_halts,volume_adjudications=resolved,
             reference_complements=stock_references,volume_tolerance_acceptances=accepted))
        adjustments=primary.get((code,'adjust',''))
        if adjustments:
            p,b=adjustments;bind(p);save(folder/'adjust.json',b)
        elif verified_empty:
            save(folder/'adjust.json',dict(error_code='0',endpoint='MCP_CSMAR_SCOPED_EMPTY',
                 fields=['code','dividOperateDate'],rows=[]))
        elif events:
            save(folder/'adjust.json',dict(error_code='0',endpoint='HITHINK_MCP_EVENT_DATES',fields=['code','dividOperateDate'],rows=[[stock['exchange'].lower()+'.'+code,e['ex_date']] for e in events]))
        else:need(code,'adjust','MCP empty/unavailable needs primary adjustment-event query')
        if rights_history:
            save(folder/'historical_rights.json',rights_history)
        for year in range(int(start[:4]),int(day[:4])+1):
            rs=[r for r in event_rows if str(r.get('dividOperateDate','')).startswith(str(year))]
            fields=sorted({k for r in rs for k in r})
            save(folder/('dividends_'+str(year)+'.json'),dict(error_code='0',endpoint='SOURCE_BOUND_MCP_CSMAR_PRIMARY_EVENT_JOIN',fields=fields,rows=[[r.get(k) for k in fields] for r in rs]))
        ready=bool(combined) and action_complete and not issues and not conflicts and not any(j['code']==code for j in jobs.values())
        if ready:
            save(folder/'success.json',dict(day=day,files={p.name:sha(p) for p in folder.iterdir() if p.is_file()}));selected[code]=str(folder)
        audit.append(dict(code=code,mcp_raw_rows=len(preferred),combined_rows=len(combined),filled_cells=len(fills),mcp_events=len(events),settlement_events=len(event_rows),issues=issues,ready=ready))
    save(out/'stocks.json',audit);save(out/'conflicts.json',all_conflicts)
    evidence_path=out/'historical_evidence_applied.json'
    save(evidence_path,dict(historical_halts=halt_receipts,volume_adjudications=volume_receipts,
                            reference_complements=reference_receipts,archived_halt_marks=archive_receipts,
                            current_halts=current_halt_receipts,current_reference_snapshot_sources=snapshot_paths,
                            volume_tolerance_acceptances=tolerance_receipts,batched_preclose_complements=batched_added))
    bind(evidence_path)
    gaps=dict(day=day,start=start,roster_sha256=sha(roster_path),jobs=list(jobs.values()))
    save(out/'gap_plan.json',gaps)
    report=dict(day=day,selected=selected,requested=len(roster),captured=len(selected),source_files=[dict(path=p,sha256=h) for p,h in bindings.items()])
    save(out/'canonical_report.json',report)
    result=dict(day=day,status='MIXED_INPUT_BLOCKED',expected=len(roster),canonical_ready=len(selected),
        complement_jobs=len(jobs),conflicts=len(all_conflicts),gap_plan=str(out/'gap_plan.json'),stocks=str(out/'stocks.json'),
        historical_evidence=str(evidence_path),verified_halt_dates=len(halt_receipts),
        halt_valuation_missing=sum(r['status']=='HALT_WITHOUT_OBSERVED_VALUATION' for r in halt_receipts),
        volume_adjudicated=len(volume_receipts),reference_prices_added=len(reference_receipts),
        volume_within_tolerance=len(tolerance_receipts),
        batched_preclose_added=len(batched_added),
        volume_max_relative_error=float(volume_max_relative_error) if volume_max_relative_error is not None else None,
        current_reference_prices_added=sum(r['date']==day for r in reference_receipts),
        current_halt_valuation_missing=sum(r['status']=='HALT_WITHOUT_OBSERVED_VALUATION' for r in current_halt_receipts),
        archived_halt_marks=len(archive_receipts),mcp_source_priority=True,bundle=None)
    if len(selected)==len(roster) and not all_conflicts:
        assembled=assemble(out/'canonical_report.json',roster_path,csmar_dir,out/'assembled',warmup=warmup)
        result.update(status=assembled['status'],bundle=assembled.get('bundle'),admission=str(out/'assembled/admission.json'))
    save(out/'result.json',result)
    return result
