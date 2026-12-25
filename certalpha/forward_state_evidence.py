"""Recompute daily execution states from dated, identity-bound raw observations."""
from datetime import date,datetime
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .forward_market_inputs import price_limits
from .forward_financial_snapshots import sha
from .hithink_increment import envelope, normalize_raw

TZ=ZoneInfo('Asia/Shanghai')


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def dated_day(stamp):
    t=datetime.fromisoformat(stamp)
    if t.tzinfo is None:raise ValueError('observation needs timezone')
    return t.astimezone(TZ).date().isoformat()


def verified_source(folder, bindings, *, required=()):
    folder=Path(folder);receipt=read(folder/'success.json')
    files=receipt.get('files',{'data.json':receipt.get('data_sha256')})
    if not isinstance(files,dict) or not files:raise ValueError('empty source receipt')
    if not set(required).issubset(files):raise ValueError('unbound raw source file')
    for name,expected in files.items():
        path=(folder/name).resolve()
        if not path.is_relative_to(folder.resolve()) or sha(path)!=expected:raise ValueError('source changed or escaped directory')
        bindings[str(path)]=expected
    bindings[str((folder/'success.json').resolve())]=sha(folder/'success.json')
    return receipt


def consistent_price(a,b,field):
    try:a,b=float(a),float(b)
    except (ValueError,TypeError):return False
    if not math.isfinite(a) or not math.isfinite(b):return False
    tol=100 if field=='volume' else max(1,abs(a)*.0001) if field=='amount' else .011
    return abs(a-b)<=tol


HITHINK_SNAPSHOT_POLICY='hithink-verified-snapshot/v1'


def snapshot_providers(report):
    """A missing provider is allowed. A damaged dual receipt cannot be downgraded."""
    ak=Path(report['run_path'])/'akshare'
    if (ak/'success.json').is_file():
        return ('akshare','hithink')
    result=report.get('results',{}).get('akshare')
    if report.get('comparison_path') or (result is not None and result.get('status')!='FAILED'):
        raise ValueError('declared AKShare receipt missing')
    if result is None and any((ak/name).exists() for name in ('response.json','normalized.json')):
        raise ValueError('unaccounted AKShare observation')
    return ('hithink',)


def snapshot_receipt(folder,source,day,roster_sha,codes,bindings):
    receipt=verified_source(folder,bindings)
    files=receipt.get('files',{})
    if receipt['day']!=day or receipt['roster_sha256']!=roster_sha:
        raise ValueError('snapshot scope changed')
    if not {'normalized.json','response.json'}.issubset(files):
        raise ValueError('unbound snapshot files')
    normalized=read(folder/'normalized.json')
    if (dated_day(normalized['observed_at_utc'])!=day or normalized.get('day',day)!=day
            or normalized.get('source',source)!=source):
        raise ValueError('stale snapshot capture or wrong provider')
    if len(normalized['rows'])!=len(codes) or {r['code'] for r in normalized['rows']}!=codes:
        raise ValueError('incomplete or duplicate snapshot')
    response=read(folder/'response.json')
    pattern='catalog_*.json' if source=='hithink' else 'wire_*.body'
    identities={path.name for path in folder.glob(pattern)}
    if not identities or not identities.issubset(files):
        raise ValueError('snapshot identity evidence missing or unbound')
    if source=='hithink':
        pages=list(folder.glob('page_*.json'))
        if response.get('endpoint','HITHINK_MCP/get_a_share_prices_snapshot')!='HITHINK_MCP/get_a_share_prices_snapshot':
            raise ValueError('unexpected Hithink snapshot endpoint')
        if pages or 'endpoint' in response:
            # Compare the collector's aggregate with the receipts of the actual requests.
            raw=[]
            for page in sorted(pages,key=lambda p:int(p.stem.split('_')[1])):
                if page.name not in files:raise ValueError('unbound Hithink page')
                batch=read(page);requested=batch['request']['thscodes'].split(',')
                data=envelope(batch['response'])['data']
                if datetime.fromtimestamp(data['timestamp']/1000,TZ).date().isoformat()!=day:
                    raise ValueError('stale Hithink response')
                if sorted(requested)!=sorted(item['thscode'] for item in data['item']):
                    raise ValueError('Hithink request/response mismatch')
                raw.extend(data['item'])
            if not raw or raw!=response['records']:raise ValueError('Hithink snapshot aggregate mismatch')
    return response['records']


def execution_source_qualified(states):
    """Only call after raw replay. This decides source eligibility, never account admission."""
    if 'source_mode' not in states:
        # Verified dual-provider records predate the single-provider policy.
        return 'source_policy' not in states and 'execution_qualified' not in states
    return (states['source_mode']=='hithink_only'
            and states.get('source_policy')==HITHINK_SNAPSHOT_POLICY
            and states.get('execution_qualified') is True
            and states.get('status')=='STATES_READY' and states.get('blocked')==0
            and states.get('ready')==states.get('requested') and bool(states.get('ready')))


def derive_state(stock, day, *, ak, ths, dated, events, st_member, sessions, catalog_verified=False):
    problems=[];code=stock['code']
    names=['ST' in stock['name'].upper(),st_member]
    if ak is not None and not catalog_verified:names.append('ST' in str(ak.get('name','')).upper())
    st=names[0] if names.count(names[0])==len(names) else None
    if st is None:problems.append('ST_SOURCE_CONFLICT')
    if stock['roster_asof']!=day or stock['exchange'] not in ('SH','SZ') or stock['listed_date']>day:
        problems.append('ROSTER_DATE_OR_IDENTITY_INVALID')
    active=[]
    for event in events:
        begin=str(event.get('停牌时间',''))[:10];end=str(event.get('停牌截止时间') or '')[:10]
        try:
            date.fromisoformat(begin)
            if end:date.fromisoformat(end)
        except ValueError:
            problems.append('SUSPENSION_EVENT_DATE_CONFLICT');continue
        if begin>day or (end and end<begin):
            problems.append('SUSPENSION_EVENT_DATE_CONFLICT');continue
        if end and end<day:
            resume=str(event.get('预计复牌时间') or '')[:10]
            if resume!=day or event.get('停牌期限') not in {'连续停牌','停牌一天'}:
                problems.append('SUSPENSION_EVENT_DATE_CONFLICT')
            # A finished halt does not establish trading. The dated bar and
            # all available snapshots must still establish today's positive trades.
            continue
        active.append(event)
    kinds={e['停牌期限'] for e in active}
    if kinds-{'连续停牌','停牌一天','盘中停牌'} or len(active)>1:problems.append('UNSUPPORTED_OR_DUPLICATE_SUSPENSION_EVENT')
    full=bool(kinds&{'连续停牌','停牌一天'});intraday='盘中停牌' in kinds
    today=[r for r in dated if r['date']==day]
    if len(today)>1:problems.append('DUPLICATE_DATED_BAR')
    bar=today[0] if len(today)==1 else None
    traded=bar is not None and bar['volume']>0 and bar['amount']>0
    suspended=True if full else False if traded else None
    if full and traded:problems.append('FULL_DAY_SUSPENSION_BUT_DATED_TRADES')
    if full and any(float(q.get(f) or 0)>0 for q in (ak,ths) if q is not None for f in ('volume','amount')):
        problems.append('FULL_DAY_SUSPENSION_BUT_SNAPSHOT_TRADES')
    if suspended is None:problems.append('NO_POSITIVE_DATED_TRADING_OR_SUSPENSION_EVIDENCE')
    if traded and not full:
        for field in ('open','high','low','close','volume','amount'):
            if ak is not None and not consistent_price(ak.get(field),ths.get(field),field):problems.append('SNAPSHOT_CONFLICT:'+field)
            if not consistent_price(ths.get(field),bar.get(field),field):problems.append('DATED_BAR_CONFLICT:'+field)
    upper=lower=None;known=False;up=down=False;basis=None
    if full and not traded:
        known=True;basis='NOT_APPLICABLE_FULL_DAY_SUSPENSION'
    elif traded:
        try:
            if ak is not None and not consistent_price(ak.get('preclose'),ths.get('preclose'),'preclose'):raise ValueError('reference sources differ')
            reference=float(ths.get('preclose'))
            if not math.isfinite(reference) or reference<=0:raise ValueError('invalid reference')
            upper,lower,basis=price_limits(code,day,stock['listed_date'],sessions,reference)
            if upper is not None and (bar['high']>upper+.011 or bar['low']<lower-.011):raise ValueError('special price regime')
            known=True
            up=upper is not None and abs(bar['high']-bar['low'])<1e-8 and abs(bar['high']-upper)<.005
            down=lower is not None and abs(bar['high']-bar['low'])<1e-8 and abs(bar['low']-lower)<.005
        except (ValueError,TypeError):problems.append('UNKNOWN_LIMIT_REFERENCE_OR_REGIME')
    return dict(code=code,day=day,exchange=stock['exchange'],name=stock['name'],universe_member=True,is_listed=True,is_delisted=False,
        listing_date=stock['listed_date'],is_suspended=suspended,is_st=st,has_market_row=bar is not None,
        limit_status_known=known,is_one_price_limit_up=bool(up),is_one_price_limit_down=bool(down),
        limit_up=upper,limit_down=lower,limit_basis=basis,intraday_suspension=intraday,
        state_kind='FULL_DAY_SUSPENSION' if full else 'TRADED_WITH_INTRADAY_SUSPENSION' if intraday and traded else 'DATED_TRADING' if traded else 'UNKNOWN',
        quote_missing_treatment='NO_PRICE_OR_VOLUME_IMPUTATION',
        dated_market_bar=bar,
        execution_boundary='Frozen daily-bar execution proxy; exact opening-auction availability not certified',
        status='STATE_READY' if not problems and suspended is not None and known else 'BLOCKED',problems=problems)


def build_states(roster_path, fallback_path, dated_report_path, sessions, capture_contract_path=None, st_catalog_path=None):
    bindings={};roster_path=Path(roster_path).resolve();roster_doc=read(roster_path);day=roster_doc['day']
    timing=None
    if capture_contract_path:
        from .evaluation_protocol import content_hash
        capture_contract_path=Path(capture_contract_path).resolve()
        timing=read(capture_contract_path)
        if timing['sha256']!=content_hash({k:v for k,v in timing.items() if k!='sha256'}):raise ValueError('state contract content changed')
        if timing['sessions']!=sessions or day<timing['first_signal_date']:raise ValueError('state contract scope mismatch')
        bindings[str(capture_contract_path)]=sha(capture_contract_path)
    bindings[str(roster_path)]=sha(roster_path);roster=roster_doc['roster'];source_dir=roster_path.parent
    if not roster or len({r['code'] for r in roster})!=len(roster):raise ValueError('empty/duplicate roster')
    originals={};exchange_sources={}
    for source in ('sh_main','sh_star','sz'):
        folder=source_dir/source;verified_source(folder,bindings,required=('data.json',));body=read(folder/'data.json')
        if sha(folder/'data.json')!=roster_doc['sources'][source] or dated_day(body['retrieved_at'])!=day:raise ValueError('roster source date/hash changed')
        table=body['table']
        exchange_sources[source]=[dict(zip(table['columns'],values)) for values in table['data']]
        for values in table['data']:
            r=dict(zip(table['columns'],values));code=r['A股代码' if source=='sz' else '证券代码']
            if code in originals:raise ValueError('duplicate exchange source identity')
            originals[code]=(source,r['A股简称' if source=='sz' else '证券简称'],str(r['A股上市日期' if source=='sz' else '上市日期'])[:10])
    from .current_shsz_universe import assemble_roster
    expected,_=assemble_roster(exchange_sources,day)
    if roster!=expected:raise ValueError('roster does not cover the complete exchange-defined current universe')
    for stock in roster:
        if originals.get(stock['code'])!=(stock['source'],stock['name'],stock['listed_date']):raise ValueError('roster does not match exchange observation')
        if stock['exchange']!=('SZ' if stock['source']=='sz' else 'SH'):raise ValueError('roster exchange mismatch')
    fallback_path=Path(fallback_path).resolve();fallback=read(fallback_path);run=Path(fallback['run_path'])
    bindings[str(fallback_path)]=sha(fallback_path)
    if fallback['day']!=day:raise ValueError('fallback date mismatch')
    quotes={};codes={r['code'] for r in roster}
    for source in snapshot_providers(fallback):
        folder=run/source
        raw=snapshot_receipt(folder,source,day,sha(roster_path),codes,bindings)
        # Re-normalize raw responses; declared derived rows are not authority.
        from scripts.collect_forward_fallback import normalize
        parsed=normalize(raw,source,codes);quotes[source]={r['code']:r for r in parsed}
        if set(quotes[source])!=codes:raise ValueError('snapshot universe incomplete')
        if source=='akshare':
            for r in raw:
                if r['代码'] in codes:quotes[source][r['代码']]['name']=r['名称']
        else:
            lookup={r['code']:r['exchange'] for r in roster}
            if any(r['thscode']!=r['ticker']+'.'+lookup[r['ticker']] for r in raw if r['ticker'] in codes):raise ValueError('snapshot identity mismatch')
            catalog={}
            for file in folder.glob('catalog_*.json'):
                for item in envelope(read(file))['data']['item']:
                    key=(item['ticker'],item['exchange'])
                    if key in catalog and catalog[key]!=item['thscode']:raise ValueError('ambiguous catalog identity')
                    catalog[key]=item['thscode']
            if any(catalog.get((r['code'],r['exchange']))!=r['code']+'.'+r['exchange'] for r in roster):
                raise ValueError('catalog security identity mismatch')
        if source=='akshare':
            wire={}
            for file in folder.glob('wire_*.body'):
                body=read(file)
                for item in (body.get('data') or {}).get('diff',[]):
                    if item['f12'] in wire:raise ValueError('duplicate wire identity')
                    wire[item['f12']]=item
            if any(str(wire.get(r['code'],{}).get('f13'))!=('1' if r['exchange']=='SH' else '0') for r in roster):
                raise ValueError('AKShare wire exchange mismatch')
    state_sources={}
    for name in (('suspension','limit_up','limit_down') if st_catalog_path else ('st','suspension','limit_up','limit_down')):
        folder=source_dir/name;verified_source(folder,bindings,required=('data.json',));body=read(folder/'data.json')
        if dated_day(body['retrieved_at'])!=day:raise ValueError('stale state observation')
        if name!='st' and body['parameters'].get('date')!=day.replace('-',''):raise ValueError('state requested date mismatch')
        table=body['table'];state_sources[name]=[dict(zip(table['columns'],r)) for r in table['data']]
    if st_catalog_path:
        from .st_sources import current_members
        st_catalog_path=Path(st_catalog_path).resolve()
        st_codes=current_members(read(st_catalog_path),roster,day)
        bindings[str(st_catalog_path)]=sha(st_catalog_path)
    else:
        st_codes={r['代码'] for r in state_sources['st']}
    events={}
    for r in state_sources['suspension']:events.setdefault(r['代码'],[]).append(r)
    limits={}
    for kind in ('limit_up','limit_down'):
        for item in state_sources[kind]:
            if (kind,item['代码']) in limits:raise ValueError('duplicate limit event')
            limits[kind,item['代码']]=item
    dated_report=read(dated_report_path);bindings[str(Path(dated_report_path).resolve())]=sha(dated_report_path)
    if dated_report['day']!=day or dated_report['roster_sha256']!=sha(roster_path):raise ValueError('dated-bar scope mismatch')
    states=[]
    for stock in roster:
        code=stock['code'];bars=[];source_refs=[]
        if code in dated_report['selected']:
            folder=Path(dated_report['selected'][code]);receipt=verified_source(folder,bindings,required=('response.json',))
            body=read(folder/'response.json');request=body['request'];symbol=code+'.'+stock['exchange']
            from .forward_signal_timing import collection_allowed
            if receipt['day']!=day or receipt['thscode']!=symbol or request['thscode']!=symbol or not collection_allowed(day,datetime.fromisoformat(body['observed_at_utc']),timing):raise ValueError('dated-bar identity/date mismatch')
            payload=envelope(body['response'])
            if payload['data']['thscode']!=symbol or request.get('adjust')!='none' or request.get('interval')!='1d':
                raise ValueError('dated response exchange/adjustment mismatch')
            start=pd.Timestamp(dated_report['start'],tz='Asia/Shanghai')
            end=pd.Timestamp(day,tz='Asia/Shanghai')+pd.Timedelta(hours=23,minutes=59,seconds=59)
            if request.get('start')!=int(start.timestamp()*1000) or request.get('end')!=int(end.timestamp()*1000):
                raise ValueError('dated requested window mismatch')
            frame=normalize_raw(payload,code,dated_report['start'],day)
            bars=frame.to_dict('records');source_refs.append(str(folder/'response.json'))
        row=derive_state(stock,day,ak=quotes.get('akshare',{}).get(code),ths=quotes['hithink'][code],dated=bars,
            events=events.get(code,[]),st_member=code in st_codes,sessions=sessions,catalog_verified=bool(st_catalog_path))
        for kind in ('limit_up','limit_down'):
            event=limits.get((kind,code))
            if event and (row['is_suspended'] is not False or not consistent_price(event.get('最新价'),quotes['hithink'][code].get('close'),'close')):
                row['problems'].append('LIMIT_POOL_CONFLICT:'+kind);row['status']='BLOCKED'
        row['state_source_refs']={name:str((source_dir/name/'data.json').resolve()) for name in state_sources}
        if st_catalog_path:row['state_source_refs']['st']=str(st_catalog_path)
        row['dated_bar_sources']=source_refs;states.append(row)
    ready=sum(r['status']=='STATE_READY' for r in states)
    body=dict(schema='forward-state-evidence/v1',day=day,status='STATES_READY' if ready==len(roster) else 'BLOCKED',
        requested=len(roster),ready=ready,blocked=len(roster)-ready,rows=states,sources_sha256=bindings,
        replay=dict(roster_path=str(roster_path),fallback_path=str(fallback_path),
                    dated_report_path=str(Path(dated_report_path).resolve()),sessions=sessions,
                    **({'st_catalog_path':str(st_catalog_path)} if st_catalog_path else {}),
                    **({'capture_contract_path':str(capture_contract_path)} if capture_contract_path else {})),
        no_snapshot_timestamp_promoted_to_trade_date=True,no_absence_from_suspension_list_promoted_to_trading=True)
    if 'akshare' not in quotes:
        body.update(source_mode='hithink_only',source_policy=HITHINK_SNAPSHOT_POLICY,
                    execution_qualified=ready==len(roster))
    return body


def verified_states(path):
    """Recompute derived values, not just the hashes of the declared sources."""
    states=read(path)
    replay=states.get('replay')
    if not replay:raise ValueError('state replay recipe missing')
    rebuilt=build_states(**replay)
    # Replay old refusals without changing their disposition or upgrading the inbox.
    if (rebuilt.get('source_mode')=='hithink_only' and states.get('execution_qualified') is False
            and 'source_policy' not in states):
        rebuilt.pop('source_policy')
        rebuilt['execution_qualified']=False
    if rebuilt!=states:raise ValueError('state derivation changed or was tampered')
    return states


def select_fallback(directory,roster_path):
    """A failed retry must not hide a verified same-day, same-scope observation."""
    roster=read(roster_path);codes={r['code'] for r in roster['roster']};rejected=[]
    single=None
    for path in sorted(Path(directory).glob('attempt_*/result.json'),reverse=True):
        try:
            report=read(path)
            if report['day']!=roster['day']:raise ValueError('wrong fallback day')
            providers=snapshot_providers(report)
            for name in providers:
                snapshot_receipt(Path(report['run_path'])/name,name,roster['day'],sha(roster_path),codes,{})
            # Prefer a complete pair. A newer THS-only retry must not hide a disagreement.
            if 'akshare' in providers:return path,rejected
            if single is None:single=path
        except (ValueError,KeyError,OSError,TypeError,OverflowError) as exc:
            rejected.append(dict(path=str(path),reason=str(exc)))
    if single is not None:return single,rejected
    raise ValueError('no complete same-day source-bound fallback snapshot')
