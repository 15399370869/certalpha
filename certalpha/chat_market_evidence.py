"""Compact, reproducible reads of committed three-source market observations."""
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
RUN = r'[0-9]{8}T[0-9]{12}Z'


def instant(value):
    t = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if t.tzinfo is None:
        raise ValueError('截止时间必须包含时区')
    return t


def market_evidence(*, ref='', code='', day='', as_of=None, project=ROOT):
    base = project/'certalpha_runs/three_source_daily'
    cutoff = instant(as_of) if as_of else datetime.now(timezone.utc)
    if ref:
        m = re.fullmatch(f'({RUN}):([0-9a-f]{{64}})', ref)
        if not m:
            raise ValueError('证据编号格式无效')
        candidates = [base/'runs'/m[1]]
    else:
        candidates = sorted((base/'runs').glob('*'), reverse=True)
    for folder in candidates:
        if not re.fullmatch(RUN, folder.name):
            continue
        receipt_path = folder/'update_receipt.json'
        if not receipt_path.is_file():
            continue
        receipt_bytes = receipt_path.read_bytes()
        receipt = json.loads(receipt_bytes)
        run_status = receipt.get('status')
        if run_status not in ('COMPLETED', 'FAILED', 'COMMITTED_WITH_RECEIPT_ERROR'):
            continue
        if not receipt.get('ended_at') or instant(receipt['ended_at']) > cutoff:
            continue
        if run_status != 'COMPLETED' and not all((folder/name).is_file() for name in
                ('plan.json', 'observations.json', 'cross_source_report.json')):
            continue
        plan_bytes = (folder/'plan.json').read_bytes()
        plan = json.loads(plan_bytes)
        if instant(plan['query_asof']) > cutoff:
            continue
        raw = (folder/'observations.json').read_bytes()
        hashes = [hashlib.sha256(b).hexdigest() for b in (receipt_bytes,plan_bytes,raw)]
        fingerprint = hashlib.sha256(''.join(hashes).encode()).hexdigest()
        ident = folder.name + ':' + fingerprint
        if ref and ref != ident:
            raise ValueError('证据内容已变化')
        rows = json.loads(raw)['rows']
        dates = sorted(plan['dates'])
        stocks = [s.split('.')[0] for s in plan['securities']]
        if dates[-1] > cutoff.astimezone(ZoneInfo('Asia/Shanghai')).date().isoformat():
            raise ValueError('数据日期超过查询截止日')
        result = dict(evidence_id=ident, observed_at=receipt['ended_at'], data_date=dates[-1],
                      run_status=run_status, observations_sha256=hashes[-1])
        if code or day:
            if not ref or code not in stocks or day not in dates:
                raise ValueError('回查需要已登记证据编号及范围内的证券代码、交易日期')
            result['rows'] = [r for r in rows if r['instrument']==code and r['date']==day]
            return result
        from .three_source_gate import evaluate
        report = evaluate(rows, stocks, dates)
        issues = report['failures']
        counts = Counter(i['reason'] for i in issues)
        expected = len(stocks)*(2*len(dates)+1)
        return dict(**result, status=report['status'], stocks=len(stocks), days=len(dates),
                    expected_source_rows=expected, coverage=(expected-counts['MISSING'])/expected,
                    missing=counts['MISSING'], price_conflicts=counts['PRICE_CONFLICT'],
                    invalid=counts['INVALID_PRICE']+counts['INVALID_OHLC'], examples=issues[:5])
    raise ValueError('截止该时点没有已完成的三源对账记录')
