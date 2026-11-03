"""Bounded cross-service comparison; never grants model/data admission."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
from collections import Counter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.hithink_increment import compare_raw, envelope, normalize_raw


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--qlib-calendar', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    receipt = json.loads((args.capture/'receipt.json').read_text(encoding='utf8'))
    for name, expected in receipt['files_sha256'].items():
        target = (args.capture/name).resolve()
        if not target.is_relative_to(args.capture.resolve()) or sha(target) != expected:
            raise ValueError('capture artifact hash mismatch: '+name)
    current = pd.read_parquet(args.capture/'raw_bars.parquet')
    replayed = []
    for item in receipt['results']:
        if item['status'] != 'CAPTURED': continue
        raw_response = json.loads((args.capture/item['code']/'none.json').read_text(encoding='utf8'))
        replayed.append(normalize_raw(envelope(raw_response['response']),item['code'],current.date.min(),current.date.max()))
    keys = ['instrument','date']
    pd.testing.assert_frame_equal(current.sort_values(keys).reset_index(drop=True),
        pd.concat(replayed,ignore_index=True).sort_values(keys).reset_index(drop=True))
    refs, bindings, absent = [], {}, []
    for item in receipt['results']:
        path = args.reference/'stocks'/item['code']/'bars.parquet'
        if not path.exists():
            absent.append(item['code']); continue
        frame = pd.read_parquet(path)
        frame['date'] = pd.to_datetime(frame['date']).dt.strftime('%Y-%m-%d')
        frame['instrument'] = frame['instrument'].astype(str).str.zfill(6)
        frame = frame[frame.date.between(current.date.min(), current.date.max())]
        refs.append(frame); bindings[str(path.resolve())] = sha(path)
    reference = pd.concat(refs, ignore_index=True)
    tolerances = dict(open=.011, high=.011, low=.011, close=.011, volume=.5, amount=1.)
    # Record every discrepancy for investigation; do not silently discard it.
    paired = current.merge(reference, on=['date','instrument'], suffixes=('_new','_ref'), validate='one_to_one')
    mismatches = []
    for field, tolerance in tolerances.items():
        bad = (paired[field+'_new']-paired[field+'_ref']).abs() > tolerance
        for row in paired.loc[bad].to_dict('records'):
            mismatches.append(dict(date=row['date'], instrument=row['instrument'], field=field,
                hithink=row[field+'_new'], reference=row[field+'_ref'], tolerance=tolerance))
    pd.DataFrame(mismatches, columns=['date','instrument','field','hithink','reference','tolerance']).to_csv(args.out/'differences.csv',index=False)
    calendar = args.qlib_calendar.read_text(encoding='utf8').splitlines()
    report = {
        'schema': 'increment-cross-service-audit/v1',
        'scope': 'frozen 240-code D2 context; not all-market coverage',
        'capture_status': dict(Counter(x['status'] for x in receipt['results'])),
        'failed_codes': [x for x in receipt['results'] if x['status'] != 'CAPTURED'],
        'action_status': dict(Counter(x.get('action_status', 'NOT_REQUESTED') for x in receipt['results'])),
        'source_period': [current.date.min(), current.date.max()],
        'post_20260911_rows': int((current.date > '2026-09-11').sum()),
        'post_20260911_sessions': int(current[current.date > '2026-09-11'].date.nunique()),
        'all_overlap': compare_raw(current, reference, tolerances),
        'post_20260911': compare_raw(current[current.date > '2026-09-11'], reference[reference.date > '2026-09-11'], tolerances),
        'reference_absent_codes': absent,
        'qlib': {'calendar_latest': max(calendar), 'calendar_sha256': sha(args.qlib_calendar),
                 'calendar_is_not_feature_coverage': True, 'independent_vendor_lineage_verified': False},
        'bindings': {'capture_receipt_sha256': sha(args.capture/'receipt.json'), 'reference_files': bindings,
                     'code': {f: sha(ROOT/f) for f in ['scripts/audit_hithink_increment.py','certalpha/hithink_increment.py','scripts/collect_hithink_d2_increment.py']}},
        'production_use_allowed': False,
        'claim_boundary': ['Raw bars only; no PIT/company-action completeness claim.',
            'Different services may share upstream data; vendor independence not certified.',
            'Do not splice vendor-adjusted OHLC or volume into frozen CSMAR model.',
            'Current catalog omissions require lifecycle review; not evidence of data corruption.']}
    (args.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:report[k] for k in ['capture_status','post_20260911_rows','post_20260911_sessions','post_20260911','qlib']},ensure_ascii=True))


if __name__ == '__main__': main()
