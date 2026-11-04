"""Preserve source records and diagnose the CSI1000 code-identity mismatch.

The alias replay is diagnostic only: it cannot modify the active snapshot registry
or certify an independent before/after roster. Every invocation needs a new output.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import io
import json
import sys
import zipfile
import xml.etree.ElementTree as ET

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha import csmar_loader as loader
from certalpha.universe_coverage import load_snapshot


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def xlsx_row(archive, workbook, row_number):
    ns = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    with zipfile.ZipFile(archive) as outer:
        blob = outer.read(workbook)
    with zipfile.ZipFile(io.BytesIO(blob)) as book:
        strings = []
        if 'xl/sharedStrings.xml' in book.namelist():
            for _, element in ET.iterparse(book.open('xl/sharedStrings.xml')):
                if element.tag == ns + 'si':
                    strings.append(''.join(t.text or '' for t in element.iter(ns + 't')))
                    element.clear()
        for _, row in ET.iterparse(book.open('xl/worksheets/sheet1.xml')):
            if row.tag != ns + 'row':
                continue
            if int(row.get('r')) == row_number:
                result = {}
                for cell in row:
                    col = ''.join(c for c in cell.get('r', '') if c.isalpha())
                    value = cell.find(ns + 'v')
                    value = value.text if value is not None else ''.join(t.text or '' for t in cell.iter(ns + 't'))
                    result[col] = strings[int(value)] if cell.get('t') == 's' else value
                return {'workbook_sha256': hashlib.sha256(blob).hexdigest(),
                        'row_number': row_number, 'cells': result}
            row.clear()
    raise ValueError('source row missing')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--prior-inspections', type=Path, required=True)
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)

    def save(name, value):
        (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf8')

    source_dir = loader.CSMAR_DIR / 'universe_snapshots'
    paths = list((loader.CSMAR_DIR / 'IDX_Samples').glob('*.parquet'))
    paths += list(source_dir.rglob('*.json'))
    paths += list((loader.CSMAR_DIR / 'AF_Co').glob('*.parquet'))
    before = {str(p): sha(p) for p in paths}
    save('input_hashes.json', before)
    raw = loader._load_table('IDX_Samples')
    event = raw[raw.Indexcd.eq('000852') & raw.Chgsmp01.eq('2016-06-13') & raw.Chgsmp02.eq('601313')]
    if len(event) != 1 or str(event.iloc[0].Chgsmp04) != '2':
        raise ValueError('expected original remove event not found uniquely')
    save('original_remove_record.json', event.to_dict('records'))
    save('raw_security_event_history.json', raw[raw.Indexcd.eq('000852') & raw.Chgsmp02.isin(['601313', '601360'])].to_dict('records'))
    snapshot = load_snapshot(source_dir, '000852', '2015-01-05')
    payload = json.loads((source_dir / 'accepted_v3/000852_2014-12-31_source.json').read_text(encoding='utf8'))
    if '601360' not in snapshot['members'] or '601313' in snapshot['members']:
        raise ValueError('diagnosis assumptions changed')
    row = payload['source_rows']['601360']
    archive = source_dir / 'accepted_v3/sources' / row['archive']
    original_row = xlsx_row(archive, row['workbook'], row['row'])
    if original_row['cells'].get('N') != '601360' or original_row['cells'].get('M') != '2014-12-31':
        raise ValueError('original XLSX contradicts extracted source')
    save('original_resset_row.json', dict(original_row, archive=str(archive), archive_sha256=sha(archive)))
    print('Verified original RESSET XLSX row: 2014-12-31 / 601360', flush=True)
    calendar = loader._load_table('IDX_Idxtrd', year_lo=2015, year_hi=2016)
    dates = pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.Indexcd.eq('000300'), 'Idxtrd01']).unique()).sort_values()
    base = loader.universe_mask_from_events(dates, None, index_code='000852')
    audit = base.attrs['universe_coverage']
    save('production_audit.json', audit)
    pd.DataFrame(audit['daily']).to_csv(out / 'daily_acceptance.csv', index=False, encoding='utf-8-sig')
    for date in ['2016-06-08', '2016-06-13']:
        save('reconstructed_' + date + '.json', {
            'kind': 'RECONSTRUCTED_NOT_INDEPENDENT_ROSTER', 'date': date,
            'members': sorted(base.columns[base.loc[date]])})

    # Never publish the modified in-memory seed as a source-bound accepted snapshot.
    shadow_seed = copy.deepcopy(snapshot)
    shadow_seed['members'] = ['601313' if c == '601360' else c for c in snapshot['members']]
    shadow = loader.universe_mask_from_events(dates, None, index_code='000852', snapshot=shadow_seed)
    shadow_audit = shadow.attrs['universe_coverage']
    save('shadow_daily_counts.json', [{'date': d['date'], 'members': d['reconstructed_members']} for d in shadow_audit['daily']])
    shadow_summary = {
        'status': 'DIAGNOSTIC_ONLY_NOT_ACCEPTED', 'production_promoted': False,
        'mapping': {'601360': '601313'}, 'changed_object': 'in-memory 2014-12-31 seed only',
        'days': len(dates), 'min_members': int(shadow.sum(axis=1).min()), 'max_members': int(shadow.sum(axis=1).max()),
        'event_errors': shadow_audit['event_integrity_errors'],
        'scope': 'Count and event consistency only; independent 2016 before/after lists still missing.'}
    save('shadow_diagnostic.json', shadow_summary)

    # Revalidate archive hashes before reusing earlier full XLSX inventory scans.
    prior = args.prior_inspections / 'index_weights_inspection_20261103'
    inventory = json.loads((prior / 'archive_inventory.json').read_text(encoding='utf8'))
    archive_checks = [{'path': a['path'], 'expected_sha256': a['sha256'], 'actual_sha256': sha(a['path'])} for a in inventory]
    if any(a['expected_sha256'] != a['actual_sha256'] for a in archive_checks):
        raise ValueError('prior inventory source changed; full rescan required')
    conclusion = json.loads((prior / 'conclusions.json').read_text(encoding='utf8'))
    save('independent_roster_availability.json', {
        'status': 'MISSING_2016_PRE_AND_POST_FULL_ROSTERS',
        'validation_mode': 'prior full scan readback with current original ZIP hash verification',
        'inspection_files': {str(prior / n): sha(prior / n) for n in ['archive_inventory.json', 'conclusions.json']},
        'archive_checks': archive_checks, 'target_rows': conclusion['target_rows'],
        'indices_present': conclusion['all_index_codes'],
        'required': ['000852 or 399852 full roster at 2016-06-08 close',
                     '000852 or 399852 full roster at 2016-06-13 close'],
        'available_seed': 'RESSET 2014-12-31; contains post-2018 security identifier 601360',
        'not_independent': ['replayed members', 'alias index events from same CSMAR source', 'shadow alias replay']})
    changed = [p for p, h in before.items() if sha(p) != h]
    daily = pd.DataFrame(audit['daily'])
    blocked = daily[daily.acceptance_status.eq('BLOCKED')]
    save('case.json', {
        'case_id': 'CSI1000_20160613_601313_REMOVE_ABSENT',
        'status': 'BLOCKED_PENDING_INDEPENDENT_ROSTER_RECONCILIATION',
        'reason': '剔除前成员不存在', 'raw_record_preserved': not changed,
        'production_blocked_from': audit['membership_blocked_from'],
        'checked_blocked_end': str(blocked.date.max()), 'checked_blocked_trading_days': len(blocked),
        'root_cause_evidence': 'RESSET 2014 seed uses 601360, while CSMAR 2016 removal uses 601313. Company changed code in 2018.',
        'identity_issue_scope': '2014 seed and replay dates before removal also need historical security-identity correction; earlier count-only PASS is not identity certification.',
        'shadow': shadow_summary,
        'independent_before_after_verification': 'NOT_COMPLETED_MISSING_ROSTERS',
        'production_snapshot_modified': False, 'original_inputs_changed': changed,
        'code_sha256': sha(ROOT / 'certalpha/universe_coverage.py'),
        'script_sha256': sha(Path(__file__)), 'all_fields_pit_certified': False})
    if changed:
        raise RuntimeError('original input changed')
    print(json.dumps({'production': 'BLOCKED', 'blocked_days': len(blocked), 'shadow': shadow_summary}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
