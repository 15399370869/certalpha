"""Bounded, explicit-roster public-source capture, no production writes.

Python deps: requests, easyquotation==0.7.7, baostock. --deps can point to an
isolated installed dependency directory. No automatic installation/retries.
Collecting a current query never proves historical publication availability.
"""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import sys
import os
import uuid


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, doc):
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(doc, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def collect(args):
    if args.deps:
        sys.path.insert(0, str(args.deps.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import pandas as pd
    import requests
    from certalpha.external_market import security,validate_plan,normalize_baostock_dividends
    from certalpha import capture_checkpoints as checkpoints
    from certalpha.public_factor_catalog import file_sha
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    validate_plan(plan)
    codes = [security(x) for x in plan['securities']]
    days = plan['dates']
    out = args.out.resolve()
    checkpoints.bind(out, {'plan_sha256': file_sha(args.plan), 'code_sha256': file_sha(Path(__file__))},
                     resume=getattr(args, 'resume', False))
    captures, evidence, failures = [], [], []
    started = now()
    def progress(source, phase, code=None, year=None, status='RUNNING'):
        # Progress is diagnostic only; never a capture spec or admission receipt.
        save(out/'progress.json', dict(status=status, source=source, phase=phase,
            security_id=code, year=year, started_at=started, updated_at=now(),
            completed_captures=len(captures), failure_count=len(failures), usage='diagnostic_only'))
    for source in plan['sources']:
        progress(source, 'source_start')
        try:
            if source in ('EASY_SINA', 'EASY_TENCENT'):
                import easyquotation
                sdk = importlib.metadata.version('easyquotation')
                if sdk != '0.7.7':
                    raise ValueError('adapter requires easyquotation==0.7.7')
                cached = checkpoints.load(out, source)
                if cached is not None:
                    captures.extend(cached)
                    continue
                attempt = uuid.uuid4().hex
                vendor = 'sina' if source == 'EASY_SINA' else 'tencent'
                wire, texts, requests_log = [], [], []
                symbols = [c[-2:].lower() + c[:6] for c in codes]
                batch_size=800 if vendor=='sina' else 60
                for batch in range(0, len(symbols), batch_size):
                    progress(source, 'snapshot_request')
                    url = ('https://hq.sinajs.cn/list=' if vendor == 'sina' else 'https://qt.gtimg.cn/q=') + ','.join(symbols[batch:batch+batch_size])
                    response = requests.get(url, headers={'Referer': 'https://finance.sina.com.cn/'}, timeout=15)
                    response.raise_for_status()
                    raw = out / f'{source}_{attempt}_{batch//batch_size:04d}.bin'
                    raw.write_bytes(response.content)
                    wire.append(str(raw));texts.append(response.content.decode('gb18030', errors='replace'))
                    requests_log.append({'url': url, 'status': response.status_code, 'completed_at': now()})
                returned = easyquotation.use(vendor).format_response_data(texts, prefix=True)
                path = out / f'{source}_{attempt}.json';save(path, returned)
                completed = now()
                captures.append(dict(path=str(path), source=source, format='easy_sina_json' if vendor == 'sina' else 'easy_tencent_077_json', sdk_version=sdk, endpoint=requests_log, capture_level='wire_response', wire_paths=wire, retrieved_at=completed, available_at=completed))
                checkpoints.seal(out, source, [captures[-1]], [path, *map(Path, wire)])
            elif source == 'BAOSTOCK_NATIVE':
                import baostock as bs
                import socket
                socket.setdefaulttimeout(40)
                sdk = importlib.metadata.version('baostock')
                progress(source, 'login')
                login = bs.login()
                if login.error_code != '0':raise RuntimeError('Baostock login failed: ' + login.error_msg)
                states, raw_events = [], []
                try:
                    for code in codes:
                        if code.endswith('.BJ'):
                            failures.append({'source':source,'security_id':code,'reason':'Baostock does not cover Beijing securities'})
                            continue
                        cached = checkpoints.load(out, source + '_' + code)
                        if cached is not None:
                            captures.append(cached['capture'])
                            states.extend(cached['states'])
                            raw_events.extend(cached['events'])
                            continue
                        state_start, event_start = len(states), len(raw_events)
                        attempt = uuid.uuid4().hex
                        vendor_code = code[-2:].lower() + '.' + code[:6]
                        fields = 'date,code,open,high,low,close,volume,amount,tradestatus,isST'
                        query = dict(code=vendor_code, fields=fields, start_date=days[0], end_date=days[-1], frequency='d', adjustflag='3')
                        progress(source, 'daily_history', code)
                        r = bs.query_history_k_data_plus(**query)
                        rows = []
                        while r.error_code == '0' and r.next():rows.append(r.get_row_data())
                        if r.error_code != '0':raise RuntimeError('Baostock daily: ' + r.error_msg)
                        frame = pd.DataFrame(rows, columns=r.fields)
                        path = out / f'{source}_{code}_{attempt}.csv';frame.to_csv(path, index=False)
                        completed = now()
                        captures.append(dict(path=str(path), source=source, format='daily_standard_csv', security_id=code, sdk_version=sdk, endpoint={'api':'query_history_k_data_plus','parameters':query}, capture_level='sdk_return', retrieved_at=completed, available_at=completed))
                        from certalpha.st_sources import historical_entries
                        for day, is_st, suspended in historical_entries(frame.to_dict('records'),vendor_code,days):
                            states.append(dict(date=day,security_id=code,is_st=is_st,is_suspended=suspended,available_at=completed,vintage_kind='current_query',source_ref=f'Baostock query_history_k_data_plus {code}'))
                        for year in sorted({d[:4] for d in days}):
                            progress(source, 'dividends', code, year)
                            r = bs.query_dividend_data(code=vendor_code, year=year, yearType='report')
                            rows=[]
                            while r.error_code=='0' and r.next():rows.append(r.get_row_data())
                            raw_events.append({'security_id':code,'api':'query_dividend_data','parameters':{'code':vendor_code,'year':year,'yearType':'report'},'error_code':r.error_code,'error_msg':r.error_msg,'columns':r.fields,'rows':rows,'retrieved_at':now()})
                            save(out / f'dividend_{code}_{year}_{attempt}.json', raw_events[-1])
                            if r.error_code != '0':
                                raise RuntimeError('Baostock dividend query failed: ' + r.error_msg)
                        checkpoints.seal(out, source + '_' + code,
                            {'capture': captures[-1], 'states': states[state_start:], 'events': raw_events[event_start:]},
                            [path, *out.glob(f'dividend_{code}_*_{attempt}.json')])
                        print('baostock completed', code, len(captures), flush=True)
                finally:
                    progress(source, 'logout')
                    bs.logout()
                path=out/'state_observations.json';save(path,{'rows':states});evidence.append({'kind':'state_observations','path':str(path)})
                path=out/'corporate_actions.json'
                save(path,normalize_baostock_dividends({'unparsed_vendor_queries':raw_events,'status':'DIVIDEND_QUERY_ONLY_NOT_COMPLETE_CORPORATE_COVERAGE'}))
                evidence.append({'kind':'corporate_actions','path':str(path)})
            else:
                failures.append({'source':source,'reason':'capture importer supported; live collector not implemented for this wrapper'})
        except Exception as exc:
            failures.append({'source':source,'reason':type(exc).__name__+': '+str(exc)})
            progress(source, 'source_failed', status='FAILED')
    plan['query_asof']=now()
    save(out/'capture_spec.json',{'plan':plan,'captures':captures,'evidence':evidence})
    save(out/'collection_log.json',{'started_at':started,'ended_at':now(),'failures':failures,'captures':len(captures),'usage':'validation_only','production_writes':False})
    progress(None, 'finished', status='FINISHED_WITH_FAILURES' if failures else 'FINISHED')
    print(json.dumps({'captures':len(captures),'failures':failures,'spec':str(out/'capture_spec.json')}, ensure_ascii=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--deps',type=Path)
    p.add_argument('--resume',action='store_true')
    collect(p.parse_args())
