"""Append-only current financial snapshots, never historical availability proof."""
from datetime import date, datetime, timezone
from pathlib import Path
import hashlib
import json

ENDPOINTS = ('stock_zcfz_em', 'stock_lrb_em', 'stock_xjll_em')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)


def periods(day, count=8):
    day = date.fromisoformat(day)
    return sorted([f'{y}-{md}' for y in range(day.year-3, day.year+1)
                   for md in ('03-31', '06-30', '09-30', '12-31')
                   if f'{y}-{md}' <= day.isoformat()], reverse=True)[:count]


def classify(records, roster, period, observed_at):
    """Date-only notices cannot establish same-day intraday availability."""
    stamp = datetime.fromisoformat(observed_at)
    if stamp.tzinfo is None:
        raise ValueError('observation timestamp needs timezone')
    from zoneinfo import ZoneInfo
    day = stamp.astimezone(ZoneInfo('Asia/Shanghai')).date()
    date.fromisoformat(period)
    codes = {r['code'] for r in roster}
    results, seen = [], set()
    for raw in records:
        code = str(raw.get('股票代码', '')).strip()
        if code not in codes:
            continue
        reasons = []
        notice = str(raw.get('公告日期', ''))[:10]
        try:
            pub = date.fromisoformat(notice)
            if pub < date.fromisoformat(period):
                reasons.append('ANNOUNCEMENT_BEFORE_PERIOD_END')
            if pub >= day:
                reasons.append('NOTICE_TIME_NOT_ESTABLISHED_AT_CAPTURE')
        except ValueError:
            reasons.append('MISSING_ANNOUNCEMENT_DATE')
        if code in seen:
            reasons.append('DUPLICATE_CODE_PERIOD')
        seen.add(code)
        payload = json.dumps(raw, ensure_ascii=False, sort_keys=True, allow_nan=False)
        results.append(dict(code=code, report_period=period, announcement_date=notice,
            observed_at_utc=stamp.astimezone(timezone.utc).isoformat(),
            earliest_use_at_utc=stamp.astimezone(timezone.utc).isoformat() if not reasons else None,
            version_sha256=hashlib.sha256(payload.encode()).hexdigest(), values=raw,
            status='OBSERVED_CURRENT_VERSION' if not reasons else 'QUARANTINED', reasons=reasons,
            historical_availability_verified=False, frozen_factor_input_authorized=False))
    duplicates = {r['code'] for r in results if 'DUPLICATE_CODE_PERIOD' in r['reasons']}
    for row in results:
        if row['code'] in duplicates:
            row.update(status='QUARANTINED', earliest_use_at_utc=None)
            if 'DUPLICATE_CODE_PERIOD' not in row['reasons']:
                row['reasons'].append('DUPLICATE_CODE_PERIOD')
    return results


def coverage(rows, roster):
    available = {r['code'] for r in rows if r['status'] == 'OBSERVED_CURRENT_VERSION'}
    codes = {r['code'] for r in roster}
    return dict(requested=len(codes), observed=len(available),
                missing_or_quarantined=sorted(codes-available))


def verified_capture(folder):
    folder = Path(folder)
    receipt = json.loads((folder/'success.json').read_text(encoding='utf-8'))
    if not receipt['files'] or not all(sha(folder/n) == h for n, h in receipt['files'].items()):
        raise ValueError('financial captured bytes changed')
    return json.loads((folder/'normalized.json').read_text(encoding='utf-8'))
