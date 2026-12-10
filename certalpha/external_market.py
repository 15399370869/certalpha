"""Version-bound external market staging. Never supplies production prices.

Snapshots prove what was captured, not what was historically available.
"""
from __future__ import annotations
import hashlib,json,math,re,shutil,platform,csv
from pathlib import Path
from collections import defaultdict
from datetime import datetime,timezone
import pandas as pd
from .data_cross_validation import (content_hash,load_protocol,SourceObservation,build_validation_report)

FIELDS=('open','high','low','close','volume','amount')
STATES=('universe_member','is_listed','is_delisted','listing_date','is_st','is_suspended','has_market_row','is_one_price_limit_up','is_one_price_limit_down','adjustment_factor')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False),encoding='utf-8')
def timestamp(value):
    t=pd.Timestamp(value)
    if t.tz is None:raise ValueError('timestamp must have timezone')
    return t
def security(value):
    s=str(value)
    if re.fullmatch(r'(sh|sz|bj)\d{6}',s):return s[2:]+'.'+s[:2].upper()
    if re.fullmatch(r'\d{6}\.(SH|SZ|BJ)',s):return s
    raise ValueError('security must include exchange: '+s)
def bound(root,name):
    p=(root/name).resolve()
    if not p.is_relative_to(root.resolve()) or not p.is_file():raise ValueError('missing/outside bundle: '+name)
    return p
def finite(v):
    try:x=float(v)
    except (ValueError,TypeError):return None
    return x if math.isfinite(x) else None

def protocol():
    p=load_protocol()
    # New sources belong only to the staging protocol copy, never old profiles.
    for name,upstream in {'DSA_TENCENT':'TENCENT','DSA_BAOSTOCK':'BAOSTOCK','BAOSTOCK_NATIVE':'BAOSTOCK','EASY_SINA':'SINA','EASY_TENCENT':'TENCENT'}.items():
        p['sources'][name]={'upstream_provider':upstream,'role':'external_staging','usage':'validation_only','authoritative':False}
    p.pop('_protocol_sha256',None)
    p['protocol_id']='external_market_staging_v1';p['protocol_version']='1.0.0'
    p['purpose']='Retrospective external data-quality audit; not a preregistered strategy experiment or formal source admission.'
    p['data_contract']={
        'grain':'source x security_id_with_exchange x session x field x adjustment x query_asof',
        'currency':'CNY','price_unit':'CNY_PER_SHARE','volume_unit':'SHARE','amount_unit':'CNY',
        'availability':'Current-query captures become usable no earlier than retrieval completion; not backdated to trading date.',
        'frequency':'daily bars or explicitly dated EOD snapshots; snapshots cannot backfill historical sessions',
        'same_day_use':'validation only; no assumed 15:00 availability from a later query',
        'adjustment':'raw or qfq_current must be explicit; current qfq is not a historical adjustment vintage',
        'missing':'absent, nonfinite and nonpositive OHLC remain unknown; volume zero does not prove suspension',
        'source_identity':'wrapper names sharing an upstream do not count as independent confirmation',
        'lineage':'wire response when captured -> SDK return -> pinned adapter -> normalized observation -> report; all files SHA256 bound',
        'states':'explicit dated facts only; no inferred False for unknown ST/suspension/listing/limits',
        'corporate_actions':'coverage must include cash dividends, share changes and delisting settlement; cash entitlement and payment availability required',
        'resolution':'quarantine differences, never average or silently replace CSMAR production fields'}
    return p

def validate_plan(plan,p=None):
    p=p if p is not None else protocol()
    if plan.get('schema')!='certalpha.external-market-plan/v1':raise ValueError('unsupported plan')
    timestamp(plan['query_asof'])
    ids=plan['securities'];dates=plan['dates']
    if not ids or len(ids)!=len(set(ids)) or any(security(s)!=s for s in ids):raise ValueError('invalid security roster')
    if not dates or dates!=sorted(set(dates)):raise ValueError('invalid date roster')
    for d in dates:
        if str(pd.Timestamp(d).date())!=d:raise ValueError('invalid session date')
        if pd.Timestamp(d).date()>timestamp(plan['query_asof']).date():raise ValueError('future session')
    if plan.get('scope')!='EXPLORATORY_STAGING':raise ValueError('staging cannot impersonate confirm')
    if not plan.get('sources'):raise ValueError('no sources')
    for source,spec in plan['sources'].items():
        if source not in p['sources']:raise ValueError('unregistered source')
        if spec['frequency'] not in ('daily','snapshot'):raise ValueError('invalid cadence')
        expected=spec['expected_dates']
        if not expected or expected!=sorted(set(expected)) or not set(expected)<=set(dates):raise ValueError('invalid source dates')
        if spec['adjustment'] not in ('raw','qfq_current'):raise ValueError('adjustment must be explicit')

def decode_capture(path,meta):
    rows=[];fixes=0
    required_format={'EASY_SINA':'easy_sina_json','EASY_TENCENT':'easy_tencent_077_json','DSA_TENCENT':'daily_standard_csv','DSA_BAOSTOCK':'daily_standard_csv','BAOSTOCK_NATIVE':'daily_standard_csv'}
    if meta['source'] not in required_format or required_format[meta['source']]!=meta['format']:raise ValueError('source/adapter mismatch')
    if meta['format']=='daily_standard_csv':
        frame=pd.read_csv(path,dtype={'code':str})
        if not {'date',*FIELDS}<=set(frame):raise ValueError('missing daily columns')
        for r in frame.to_dict('records'):
            rows.append({'date':str(pd.Timestamp(r['date']).date()),'security_id':security(meta['security_id']),**{f:finite(r[f]) for f in FIELDS}})
    elif meta['format'] in ('easy_sina_json','easy_tencent_077_json'):
        quotes=json.loads(path.read_text(encoding='utf-8'))
        if meta['format']=='easy_tencent_077_json' and meta.get('sdk_version')!='0.7.7':raise ValueError('Tencent unit repair requires pinned SDK 0.7.7')
        for code,r in quotes.items():
            try:ident=security(code)
            except ValueError:continue
            if meta['format']=='easy_sina_json':
                row={'date':r.get('date'),'security_id':ident,'open':r.get('open'),'high':r.get('high'),'low':r.get('low'),'close':r.get('now'),'volume':r.get('turnover'),'amount':r.get('volume')}
            else:
                row={'date':str(r.get('datetime',''))[:10],'security_id':ident,'open':r.get('open'),'high':r.get('high'),'low':r.get('low'),'close':r.get('now'),'volume':r.get('volume'),'amount':r.get('成交额(万)')}
                if ident.startswith(('688','689')) and finite(row['volume']) is not None:
                    row['volume']=float(row['volume'])/100;fixes+=1
                precise=str(r.get('价格/成交量(手)/成交额','')).split('/')
                if len(precise)==3 and finite(precise[2]) is not None:row['amount']=float(precise[2])
            rows.append({**row,**{f:finite(row[f]) for f in FIELDS}})
    else:raise ValueError('unsupported capture format')
    for row in rows:
        for field in ('open','high','low','close'):
            if row[field] is not None and row[field]<=0:row[field]=None
        for field in ('volume','amount'):
            if row[field] is not None and row[field]<0:raise ValueError('negative '+field)
        p=[row[f] for f in ('open','high','low','close')]
        if all(v is not None for v in p) and not (row['low']<=min(row['open'],row['close'])<=max(row['open'],row['close'])<=row['high']):raise ValueError('invalid OHLC range')
    return rows,fixes

def parse_wire(path,source):
    """Independent positional parser of the SAME captured response, not a requery."""
    text=path.read_bytes().decode('gb18030',errors='replace');out=[]
    pattern=r'(?:var\s+hq_str_|v_)((?:sh|sz|bj)\d{6})="([^"]*)"'
    for code,body in re.findall(pattern,text):
        if not body:continue
        r=body.split(',' if source=='EASY_SINA' else '~')
        if source=='EASY_SINA':
            if len(r)<32:raise ValueError('short Sina response')
            day=r[30];v=dict(open=r[1],high=r[4],low=r[5],close=r[3],volume=r[8],amount=r[9])
        elif source=='EASY_TENCENT':
            if len(r)<38:raise ValueError('short Tencent response')
            day=str(pd.Timestamp(r[30][:8]).date())
            volume=float(r[6])*(1 if code.startswith(('sh688','sh689')) else 100)
            amount=r[35].split('/')
            v=dict(open=r[5],high=r[33],low=r[34],close=r[3],volume=volume,amount=amount[2] if len(amount)==3 else float(r[37])*10000)
        else:raise ValueError('wire parser not registered')
        v={k:finite(x) for k,x in v.items()}
        for f in ('open','high','low','close'):
            if v[f] is not None and v[f]<=0:v[f]=None
        out.append(dict(date=day,security_id=security(code),**v))
    return out

def parser_audit(root,cap,rows,roster,days):
    if not cap.get('wire_files'):return {'status':'NOT_AVAILABLE','reason':'SDK return only; no independent wire reparse','checked_cells':0,'mismatches':[]}
    expected={}
    for name in cap['wire_files']:
        for row in parse_wire(bound(root,name),cap['source']):
            key=(row['date'],row['security_id'])
            if key[0] not in days or key[1] not in roster:continue
            if key in expected:raise ValueError('duplicate wire observation')
            expected[key]=row
    actual={(r['date'],r['security_id']):r for r in rows if r['date'] in days and r['security_id'] in roster}
    differences=[];checked=0
    for key in sorted(set(expected)|set(actual)):
        if key not in expected or key not in actual:
            differences.append({'key':list(key),'reason':'wire/SDK key missing'});continue
        for f in FIELDS:
            a,b=expected[key][f],actual[key][f];checked+=1
            if (a is None)!=(b is None) or (a is not None and abs(a-b)>max(1e-7,1e-12*abs(a))):
                differences.append({'key':list(key),'field':f,'wire':a,'adapter':b})
    return {'status':'PASS' if expected and not differences else 'FAIL','checked_cells':checked,'mismatches':differences}

def create_bundle(destination,plan,captures,*,evidence=None):
    """Copy captures and the actual evaluator code into a NEW immutable version."""
    validate_plan(plan);dest=Path(destination).resolve();dest.mkdir(parents=True,exist_ok=False)
    (dest/'inputs').mkdir();(dest/'code_snapshot').mkdir()
    dump(dest/'plan.json',plan);dump(dest/'protocol.json',protocol())
    items=[]
    for n,cap in enumerate(captures):
        meta={k:v for k,v in cap.items() if k not in ('path','wire_paths')}
        if meta['source'] not in plan['sources']:raise ValueError('source outside roster')
        timestamp(meta['retrieved_at']);timestamp(meta['available_at'])
        if timestamp(meta['available_at'])<timestamp(meta['retrieved_at']):raise ValueError('current-query availability cannot be backdated')
        if timestamp(meta['available_at'])>timestamp(plan['query_asof']):raise ValueError('capture not available at query cutoff')
        if meta['capture_level'] not in ('sdk_return','wire_response'):raise ValueError('capture level required')
        target=dest/'inputs'/f'{n:04d}{Path(cap["path"]).suffix}'
        wires=[]
        for j,path in enumerate(cap.get('wire_paths',[])):
            wire=dest/'inputs'/f'wire_{n:04d}_{j:04d}.bin';shutil.copyfile(path,wire);wires.append(wire.relative_to(dest).as_posix())
        meta['wire_files']=wires
        shutil.copyfile(cap['path'],target);meta.update(path=target.relative_to(dest).as_posix(),sha256=sha(target));items.append(meta)
    dump(dest/'captures.json',items)
    ev=[]
    for n,record in enumerate(evidence or []):
        target=dest/'inputs'/f'evidence_{n:03d}.json';shutil.copyfile(record['path'],target)
        ev.append({'kind':record['kind'],'path':target.relative_to(dest).as_posix(),'sha256':sha(target)})
    dump(dest/'evidence.json',ev)
    dump(dest/'runtime.json',{'python':platform.python_version(),'pandas':pd.__version__})
    here=Path(__file__).parent
    for name in ('external_market.py','data_cross_validation.py','production_anomalies.py'):
        shutil.copyfile(here/name,dest/'code_snapshot'/name)
    (dest/'code_snapshot/__init__.py').write_text('',encoding='utf-8')
    files={p.relative_to(dest).as_posix():sha(p) for p in dest.rglob('*') if p.is_file()}
    manifest={'schema':'external-market-bindings/v1','files':files,'code_sha256':content_hash({k:v for k,v in files.items() if k.startswith('code_snapshot/')}),
        'data_sha256':content_hash({k:v for k,v in files.items() if k.startswith('inputs/')}),'protocol_sha256':files['protocol.json'],'production_use_allowed':False}
    manifest['sha256']=content_hash(manifest);dump(dest/'bindings.json',manifest)
    report=evaluate_bundle(dest)
    dump(dest/'expected_report.json',report)
    with (dest/'coverage.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['source','date','security_id',*FIELDS,'complete']);writer.writeheader()
        for row in report['coverage']:writer.writerow({k:row[k] for k in ('source','date','security_id','complete')}|row['present'])
    dump(dest/'state_and_corporate_gaps.json',report['state_and_corporate_evidence'])
    receipt={'binding_sha256':manifest['sha256'],'expected_report_sha256':sha(dest/'expected_report.json'),
             'outputs':{name:sha(dest/name) for name in ('coverage.csv','state_and_corporate_gaps.json')}}
    receipt['sha256']=content_hash(receipt);dump(dest/'release.json',receipt)
    return report

def verify_bindings(root):
    root=Path(root).resolve();m=json.loads(bound(root,'bindings.json').read_text(encoding='utf-8'))
    if m.get('sha256')!=content_hash({k:v for k,v in m.items() if k!='sha256'}):raise ValueError('binding manifest tampered')
    if m.get('production_use_allowed') is not False:raise ValueError('production authorization forbidden')
    allowed=set(m['files'])|{'bindings.json','expected_report.json','release.json','coverage.csv','state_and_corporate_gaps.json'}
    if any(p.relative_to(root).as_posix() not in allowed for p in root.rglob('*') if p.is_file()):raise ValueError('unlisted file in frozen bundle')
    for name,expected in m['files'].items():
        if sha(bound(root,name))!=expected:raise ValueError('binding mismatch: '+name)
    required={'plan.json','protocol.json','runtime.json','captures.json','evidence.json','code_snapshot/__init__.py','code_snapshot/external_market.py','code_snapshot/data_cross_validation.py'}
    if not required<=set(m['files']):raise ValueError('missing mandatory binding')
    for list_name in ('captures.json','evidence.json'):
        for item in json.loads(bound(root,list_name).read_text(encoding='utf-8')):
            if item['path'] not in m['files'] or item['sha256']!=m['files'][item['path']]:raise ValueError('unbound input')
            if any(path not in m['files'] for path in item.get('wire_files',[])):raise ValueError('unbound wire response')
    code=content_hash({k:v for k,v in m['files'].items() if k.startswith('code_snapshot/')})
    data=content_hash({k:v for k,v in m['files'].items() if k.startswith('inputs/')})
    if code!=m['code_sha256'] or data!=m['data_sha256'] or m['files']['protocol.json']!=m['protocol_sha256']:raise ValueError('false code/data/protocol digest')
    return m

def evidence_report(root,plan,grid):
    from .production_anomalies import market_scope_report, audit_rows, action_rows, combine_reports
    policy_states=[];policy_actions=[]
    state_cells={};ca_cells=set();issues=[];facts=0;events=0
    # Re-read the bound native daily bars, independent of the collector's
    # derived state JSON. A current query never gains historical PIT status.
    daily_st={};native_ids=set()
    for cap in json.loads(bound(root,'captures.json').read_text(encoding='utf-8')):
        if cap['source']!='BAOSTOCK_NATIVE':continue
        ident=security(cap['security_id']);native_ids.add(ident)
        ticker,exchange=ident.split('.')
        with bound(root,cap['path']).open(encoding='utf-8-sig',newline='') as stream:
            for raw in csv.DictReader(stream):
                key=(raw['date'],ident)
                if key not in grid:continue
                if raw.get('code')!=exchange.lower()+'.'+ticker or key in daily_st:
                    raise ValueError('BaoStock historical ST security/date mismatch')
                daily_st[key]={'0':False,'1':True}.get(raw.get('isST'))
    for item in json.loads(bound(root,'evidence.json').read_text(encoding='utf-8')):
        doc=json.loads(bound(root,item['path']).read_text(encoding='utf-8'))
        # Facts are read from bound files. Missing values never become false/zero.
        if item['kind']=='state_observations':
            policy_states.extend(doc.get('rows',[]))
            for row in doc['rows']:
                facts+=1;ident=security(row['security_id']);day=row['date']
                if (day,ident) not in grid:continue
                for field in STATES:
                    val=row.get(field)
                    if val is None:continue
                    if field=='is_st' and ident in native_ids and daily_st.get((day,ident)) is not val:
                        raise ValueError(f'BaoStock daily isST missing or conflicting: {day} {ident}')
                    if field not in ('adjustment_factor','listing_date') and type(val) is not bool:raise ValueError('state must be Boolean or null')
                    if field=='listing_date' and str(pd.Timestamp(val).date())!=val:raise ValueError('bad listing date')
                    if field=='adjustment_factor' and (finite(val) is None or float(val)<=0):raise ValueError('bad adjustment factor')
                    if (day,ident,field) in state_cells:raise ValueError('duplicate state evidence')
                    available=timestamp(row['available_at']);decision=timestamp(day+'T15:00:00+08:00')
                    archival=row.get('vintage_kind') in ('contemporaneous_snapshot','vendor_revision_archive','official_filing')
                    state_cells[(day,ident,field)]=bool(available<=decision and archival and row.get('source_ref'))
        elif item['kind']=='corporate_actions':
            policy_actions.extend(doc.get('events',[]))
            for row in doc.get('events',[]):
                events+=1
                if not {'event_id','security_id','record_date','ex_date','available_at','source_ref'}<=set(row):issues.append('incomplete corporate event');continue
                timestamp(row['available_at'])
                if row['record_date']>=row['ex_date']:raise ValueError('corporate record must precede ex-date')
                if finite(row.get('cash_dividend_per_share')) is None:issues.append('unknown corporate cash entitlement')
                elif float(row['cash_dividend_per_share'])<0:raise ValueError('negative cash entitlement')
                elif float(row['cash_dividend_per_share'])>0:
                    if not row.get('pay_date') or not row.get('cash_available_at'):issues.append('missing dividend payment availability')
                    elif str(timestamp(row['cash_available_at']).date())<row['pay_date']:raise ValueError('cash available before payment')
                if finite(row.get('share_multiplier')) is None or float(row['share_multiplier'])<=0:issues.append('unknown corporate share entitlement')
            for row in doc.get('coverage',[]):
                # A dividend-only query is NOT proof of no splits/delist events.
                required={'cash_dividend','share_change','delisting_settlement'}
                if not row.get('query_complete') or not required<=set(row.get('event_types',[])):continue
                if row.get('vintage_kind') not in ('contemporaneous_snapshot','vendor_revision_archive','official_filing') or not row.get('source_ref'):continue
                available=timestamp(row['available_at']);ident=security(row['security_id'])
                for day,code in grid:
                    if code==ident and row['start']<=day<=row['end'] and available<=timestamp(day+'T15:00:00+08:00'):ca_cells.add((day,code))
        elif item['kind']=='source_provenance':
            pass # Bound evidence only; provenance labels never grant PIT or trading admission.
        else:raise ValueError('unknown evidence type')
    expected=len(grid)*len(STATES);observed=len(state_cells);pit=sum(state_cells.values())
    source='evidence.json'
    source_hash=sha(bound(root,'evidence.json'))
    checks=[market_scope_report(policy_states,grid,source=source,source_sha256=source_hash)]
    first,last=min(d for d,s in grid),max(d for d,s in grid)
    selected=[r for r in policy_actions if (r.get('ex_date'),r.get('security_id')) in grid]
    if selected:checks.append(audit_rows(action_rows(selected),kind='corporate_action',source=source,source_sha256=source_hash,start=first,end=last))
    checks.append(audit_rows([dict(date=d,instrument=s,coverage_complete=(d,s) in ca_cells) for d,s in sorted(grid)],
        kind='coverage',source=source,source_sha256=source_hash,start=first,end=last))
    anomalies=combine_reports(checks)
    return {'state_expected_cells':expected,'state_observed_cells':observed,'state_pit_qualified_cells':pit,'state_missing_cells':expected-observed,
        'state_missing':[{'date':d,'security_id':s,'field':f} for d,s in sorted(grid) for f in STATES if (d,s,f) not in state_cells],
        'corporate_action_expected_security_days':len(grid),'corporate_action_qualified_security_days':len(ca_cells),'corporate_issues':issues,
        'historical_evidence_complete':pit==expected and len(ca_cells)==len(grid) and not issues and anomalies['status']!='BLOCKED',
        'production_anomalies':anomalies,
        'baostock_daily_st':{'verified_security_days':sum(v is not None for v in daily_st.values()),
                             'unknown_security_days':sum(s in native_ids and daily_st.get((d,s)) is None for d,s in grid)},
        'capture_fact_rows':facts,'corporate_event_rows':events}

def normalize_baostock_dividends(doc):
    """Preserve vendor originals; extract dated cash facts without guessing splits/payment time."""
    result={**doc,'events':[],'coverage':[]}
    for query in doc.get('unparsed_vendor_queries',[]):
        if query['error_code']!='0':continue
        for values in query['rows']:
            row=dict(zip(query['columns'],values))
            record,ex=row.get('dividRegistDate',''),row.get('dividOperateDate','')
            if not re.fullmatch(r'\d{4}-\d{2}-\d{2}',record) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}',ex):continue
            result['events'].append({'event_id':content_hash(row),'security_id':query['security_id'],
                'record_date':record,'ex_date':ex,'pay_date':row.get('dividPayDate') or None,
                'cash_dividend_per_share':finite(row.get('dividCashPsBeforeTax')),
                'cash_available_at':None,'share_multiplier':None,'available_at':query['retrieved_at'],
                'source_ref':'Baostock query_dividend_data payload SHA256 '+content_hash(query),
                'vintage_kind':'current_query','status':'PARTIAL_CASH_FACT_NOT_EXECUTION_READY','raw_vendor_row':row})
    return result

def evaluate_bundle(directory):
    root=Path(directory).resolve();m=verify_bindings(root)
    p=load_protocol(bound(root,'protocol.json'))
    plan=json.loads(bound(root,'plan.json').read_text(encoding='utf-8'));validate_plan(plan,p)
    runtime=json.loads(bound(root,'runtime.json').read_text(encoding='utf-8'))
    if runtime!={'python':platform.python_version(),'pandas':pd.__version__}:raise ValueError('runtime version drift')
    captures=json.loads(bound(root,'captures.json').read_text(encoding='utf-8'))
    values={};observations=[];transformations=[];parsing=[];excluded=0
    roster=set(plan['securities']);days=set(plan['dates'])
    for cap in captures:
        if timestamp(cap['available_at'])<timestamp(cap['retrieved_at']) or timestamp(cap['available_at'])>timestamp(plan['query_asof']):raise ValueError('invalid capture availability')
        if cap['source'] not in plan['sources']:raise ValueError('source outside roster')
        if cap['source'].startswith('EASY_') and plan['sources'][cap['source']]['adjustment']!='raw':raise ValueError('snapshot prices must be raw')
        rows,fixes=decode_capture(bound(root,cap['path']),cap)
        parsing.append({'capture':cap['path'],**parser_audit(root,cap,rows,roster,days)})
        transformations.append({'capture':cap['path'],'sdk_version':cap.get('sdk_version'),'star_volume_divide_100':fixes})
        for row in rows:
            if row['security_id'] not in roster or row['date'] not in days:excluded+=1;continue
            if row['date'] not in plan['sources'][cap['source']]['expected_dates']:raise ValueError('unexpected source date')
            for field in FIELDS:
                key=(cap['source'],row['date'],row['security_id'],field)
                if key in values:raise ValueError('duplicate source/date/security/field')
                val=row[field];values[key]=val
                if val is None:continue
                obs={'observation_id':content_hash(list(key)),'source':cap['source'],'upstream_provider':p['sources'][cap['source']]['upstream_provider'],
                    'source_endpoint':cap['endpoint'],'security_id':row['security_id'],'field':field,'effective_at':row['date']+'T15:00:00+08:00',
                    'available_at':cap['available_at'],'query_asof':plan['query_asof'],'retrieved_at_utc':cap['retrieved_at'],'normalized_value':val,
                    'unit':p['fields'][field]['unit'],'adjustment':plan['sources'][cap['source']]['adjustment'] if field in ('open','high','low','close') else 'none',
                    'report_period':None,'revision_id':None,'source_vintage_id':None,'vintage_evidence_kind':'current_query',
                    'raw_response_sha256':cap['sha256'],'adapter_code_sha256':m['files']['code_snapshot/external_market.py'],'immutable_snapshot':True,'usage':'validation_only'}
                observations.append(SourceObservation.from_mapping(obs,protocol=p))
    coverage=[]
    for source,spec in plan['sources'].items():
        for day in spec['expected_dates']:
            for ident in plan['securities']:
                present={f:values.get((source,day,ident,f)) is not None for f in FIELDS}
                coverage.append({'source':source,'date':day,'security_id':ident,'present':present,'complete':all(present.values())})
    cross=build_validation_report(observations,protocol=p) if observations else {'status':'BLOCKED','comparisons':[],'authenticated_historical_vintages':'NOT_CERTIFIED'}
    groups=defaultdict(list)
    for observation in observations:groups[observation.comparison_key()].append(observation)
    numeric_summary={};differences=[]
    for comparison in cross['comparisons']:
        group=groups[tuple(comparison['comparison_key'])]
        if comparison['independent_upstream_count']<int(p['minimum_independent_upstreams']):continue
        span=max(x.normalized_value for x in group)-min(x.normalized_value for x in group)
        field=group[0].field
        summary=numeric_summary.setdefault(field,{'paired_groups':0,'max_absolute_difference':0.0,'quarantined_groups':0})
        summary['paired_groups']+=1;summary['max_absolute_difference']=max(summary['max_absolute_difference'],span)
        if comparison['decision']=='DISAGREEMENT_QUARANTINED':
            summary['quarantined_groups']+=1
            differences.append({'security_id':group[0].security_id,'field':field,'effective_at':group[0].effective_at,
                'values':{x.source:x.normalized_value for x in group},'absolute_span':span,'tolerance':p['fields'][field],
                'decision':'DISAGREEMENT_QUARANTINED'})
    state=evidence_report(root,plan,{(d,s) for d in plan['dates'] for s in plan['securities']})
    complete=all(x['complete'] for x in coverage)
    return {'schema':'certalpha.external-market-report/v1','binding_sha256':m['sha256'],'code_sha256':m['code_sha256'],'data_sha256':m['data_sha256'],
        'protocol_sha256':m['protocol_sha256'],'scope':plan['scope'],'coverage':coverage,'expected_security_days':len(coverage),
        'complete_security_days':sum(x['complete'] for x in coverage),'history_coverage_complete':complete,
        'cross_validation':cross,'numeric_summary':numeric_summary,'numeric_differences':differences,'same_source_parser_checks':parsing,'state_and_corporate_evidence':state,'transformations':transformations,'outside_frozen_scope_rows':excluded,
        'status':'STAGED_BLOCKED' if not complete or not state['historical_evidence_complete'] or cross['status']!='PASS' or any(x['status']!='PASS' for x in parsing) else 'STAGED_REVIEW_REQUIRED',
        'complete_PIT':'NOT_CERTIFIED','production_use_allowed':False,
        'claim_boundary':'Current captured data and code replay only. Frozen receipts are not source authenticity or full historical PIT certification; formal source admission remains separate.'}

def replay_bundle(directory):
    root=Path(directory).resolve();verify_bindings(root)
    receipt=json.loads(bound(root,'release.json').read_text(encoding='utf-8'))
    if receipt['sha256']!=content_hash({k:v for k,v in receipt.items() if k!='sha256'}):raise ValueError('release receipt tampered')
    if receipt['expected_report_sha256']!=sha(bound(root,'expected_report.json')):raise ValueError('expected report tampered')
    if any(sha(bound(root,name))!=digest for name,digest in receipt['outputs'].items()):raise ValueError('derived output tampered')
    result=evaluate_bundle(root);expected=json.loads(bound(root,'expected_report.json').read_text(encoding='utf-8'))
    if receipt['binding_sha256']!=result['binding_sha256'] or result!=expected:raise ValueError('replay report mismatch')
    return {'status':'REPLAY_MATCH','report_sha256':content_hash(result),'binding_sha256':result['binding_sha256'],'production_use_allowed':False}
