"""Dictionary-bound CD_Dividend import for strict settlement.

Never reuse Paydt semantics from another CSMAR table. Missing entitlements are
unknown, including when the supplier's abbreviated announcement omits a leg.
This adapter establishes field meaning and mechanical validity, not investor
tax treatment, historical publication availability or completeness of a feed.
"""
from collections import Counter
from datetime import date
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

import pandas as pd

from .evaluation_protocol import content_hash


FIELD_MAP = {
    'record_date': ('Regdt', '股权登记日'),
    'ex_date': ('Exdistdt', '除权除息日'),
    'pay_date': ('Divdt', '派息日'),
    'share_available_date': ('Paydt', '红股转增股上市日'),
    'announcement_date': ('Ddadt', '实施方案公告日期'),
    'bonus_per_share': ('Perspt', '送股比'),
    'transfer_per_share': ('Pertran', '转增比'),
    'gross_cash_per_share': ('Btperdiv', '派息比税前'),
    'net_cash_per_share': ('Atperdiv', '派息比税后'),
}
CASH_FIELDS = {'supplier_reported_net': 'Atperdiv', 'supplier_reported_gross': 'Btperdiv'}
KEY_FIELDS = ('Stkcd', 'Finyear', 'Disye', 'Rank')
AUDIT_FIELDS = (*KEY_FIELDS, 'Schedu', 'Ddadt', 'Regdt', 'Exdistdt', 'Divdt',
                'Paydt', 'Perspt', 'Pertran', 'Btperdiv', 'Atperdiv', 'Annocont')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _clean(value):
    if value is None or pd.isna(value):
        return None
    return str(value).strip() or None


def _date(value, field, errors):
    value = _clean(value)
    try:
        if not value or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
            raise ValueError()
        return date.fromisoformat(value).isoformat()
    except ValueError:
        errors.append('missing_or_invalid:' + field)
        return None


def _number(value, field, errors):
    try:
        result = Decimal(_clean(value) or 'NaN')
        if not result.is_finite() or result < 0:
            raise ValueError()
        return result
    except (InvalidOperation, ValueError):
        errors.append('missing_or_invalid:' + field)
        return None


def _identity(row):
    result = [_clean(row.get('Stkcd'))]
    for field in KEY_FIELDS[1:]:
        number = _number(row.get(field), field, [])
        result.append(str(int(number)) if number is not None and number > 0
                      and number == number.to_integral_value() else None)
    return tuple(result)


def dictionary_binding(path):
    path = Path(path)
    text = path.read_text(encoding='utf-8-sig')
    for field, title in FIELD_MAP.values():
        if not re.search(r'^' + field + r'\s+\[' + title + r'\]', text, re.M):
            raise ValueError('CD_Dividend dictionary mismatch: ' + field)
    return {'table': 'CD_Dividend', 'path': str(path.resolve()), 'sha256': _sha(path),
            'fields': {k: v[0] for k, v in FIELD_MAP.items()}}


def normalize_dividends(rows, *, dictionary_path, cash_basis, source_files):
    """Return an auditable package; any rejected row blocks its execution export.

    Input rows must already be selected for the relevant securities/interval.
    Every row carries a source_ref and a full source_sha256 supplied by the file
    loader. Duplicate event keys are quarantined, never added or multiplied.
    """
    if cash_basis not in CASH_FIELDS:
        raise ValueError('an explicit supplier cash scenario is required; no net/gross fallback')
    binding = dictionary_binding(dictionary_path)
    rows = [dict(r) for r in rows]
    keys = [_identity(r) for r in rows]
    counts = Counter(keys)
    accepted, rejected = [], []
    cash_field = CASH_FIELDS[cash_basis]
    for row, key in zip(rows, keys):
        errors = []
        from .special_action_guard import special_action_reason
        special_reason = special_action_reason(key, row)
        if special_reason:
            errors.append('nonstandard_action:' + special_reason)
        if any(x is None for x in key):
            errors.append('missing_event_identity')
        if counts[key] > 1:
            errors.append('duplicate_event_identity')
        code = _clean(row.get('Stkcd')) or ''
        if not re.fullmatch(r'(?:00[0-3]|30[01]|60[0135]|68[89])\d{3}', code):
            errors.append('unsupported_or_unknown_CNY_A_share')
        if _number(row.get('Schedu'), 'Schedu', errors) != 3:
            errors.append('not_implemented')
        ref = row.get('source_ref')
        digest = row.get('source_sha256')
        if not ref or not re.fullmatch(r'[0-9a-f]{64}', str(digest or '')):
            errors.append('missing_source_binding')
        elif source_files.get(str(ref).split('#row=', 1)[0]) != digest:
            errors.append('source_binding_mismatch')
        dates = {f: _date(row.get(f), f, errors) for f in ('Ddadt', 'Regdt', 'Exdistdt')}
        if dates['Regdt'] and dates['Exdistdt'] and dates['Regdt'] >= dates['Exdistdt']:
            errors.append('record_date_not_before_ex_date')
        # Date-only announcements cannot establish knowledge at that day's open.
        if dates['Ddadt'] and dates['Regdt'] and dates['Ddadt'] >= dates['Regdt']:
            errors.append('announcement_not_before_record_date')
        cash = _number(row.get(cash_field), cash_field, errors)
        bonus = _number(row.get('Perspt'), 'Perspt', errors)
        transfer = _number(row.get('Pertran'), 'Pertran', errors)
        pay, release = None, None
        if cash is not None and cash > 0:
            pay = _date(row.get('Divdt'), 'Divdt', errors)
            if pay and dates['Exdistdt'] and pay < dates['Exdistdt']:
                errors.append('payment_before_ex_date')
        if (bonus is not None and bonus > 0) or (transfer is not None and transfer > 0):
            release = _date(row.get('Paydt'), 'Paydt', errors)
            if release and dates['Exdistdt'] and release < dates['Exdistdt']:
                errors.append('share_availability_before_ex_date')
        record = {'event_key': list(key), 'source_ref': ref,
                  'source_sha256': digest,
                  'source_fields': {f: _clean(row.get(f)) for f in AUDIT_FIELDS}}
        if special_reason:
            record['special_action_review'] = {'classification': special_reason,
                'beneficiary_text': _clean(row.get('Trfojb')), 'settlement_certified': False}
        if row.get('supplement_provenance'):
            record['supplement_provenance'] = row['supplement_provenance']
        if errors:
            rejected.append({**record, 'reasons': sorted(set(errors))})
            continue
        ratio = Fraction(1) + Fraction(bonus) + Fraction(transfer)
        accepted.append({**record, 'event_id': 'CSMAR/CD_Dividend/' + content_hash(list(key)),
            'instrument': code, 'record_date': dates['Regdt'], 'ex_date': dates['Exdistdt'],
            'announcement_date': dates['Ddadt'], 'pay_date': pay,
            'share_available_date': release, 'cash_dividend_per_share': str(cash),
            'cash_tax_basis': cash_basis, 'split_numerator': ratio.numerator,
            'split_denominator': ratio.denominator, 'dictionary_sha256': binding['sha256'],
            'fractional_policy': 'require_exact'})
    body = {'schema': 'certalpha.csmar-strict-settlement/v1',
        'status': 'BLOCKED' if rejected else 'MAPPED_FOR_SCENARIO',
        'dictionary': binding, 'source_files_sha256': dict(source_files),
        'cash_basis': cash_basis, 'cash_field': cash_field, 'rows': accepted,
        'rejected': rejected, 'source_rows': len(rows), 'accepted_rows': len(accepted),
        'rejected_rows': len(rejected),
        'reason_counts': dict(sorted(Counter(r for x in rejected for r in x['reasons']).items())),
        'date_mapping_verified': True, 'investor_tax_model_certified': False,
        'historical_publication_verified': False, 'feed_completeness_certified': False,
        'formal_evaluation_authorized': False, 'missing_entitlements_filled_with_zero': False,
        'cash_rule': 'explicit source field only; no fallback; date-only payment usable after pay date'}
    body['sha256'] = content_hash(body)
    return body


def require_settlement_rows(package):
    """Execution export is all-or-nothing; recheck original files on consumption."""
    if package.get('schema') != 'certalpha.csmar-strict-settlement/v1':
        raise ValueError('unknown settlement package schema')
    if package.get('sha256') != content_hash({k: v for k, v in package.items() if k != 'sha256'}):
        raise ValueError('settlement package modified')
    if package['rejected'] or package['rejected_rows'] or package['status'] != 'MAPPED_FOR_SCENARIO':
        raise ValueError('unresolved corporate actions block the whole strict replay')
    if len(package['rows']) != package['source_rows']:
        raise ValueError('settlement row count mismatch')
    # Recheck at consumption, including older packages created before the guard.
    from .special_action_guard import special_action_reason
    for row in package['rows']:
        reason = special_action_reason(row.get('event_key', ()), row.get('source_fields', {}))
        if reason:
            raise ValueError('nonstandard action in settlement package: ' + reason)
    files = {**package['source_files_sha256'], package['dictionary']['path']: package['dictionary']['sha256']}
    for path, digest in files.items():
        if _sha(path) != digest:
            raise ValueError('settlement source changed: ' + path)
    return package['rows']


def load_csmar_settlement_package(*, root, data_dir, codes, start, end, cash_basis):
    """Read development-era exports, retaining source rows and SHA256 lineage.

    Partitions are proposal-announcement years, NOT ex-date years. Therefore all
    earlier partitions must be searched, including ALL (unknown proposal date).
    Ex-date/announcement ambiguity is quarantined instead of dropping the row.
    """
    start, end = date.fromisoformat(start).isoformat(), date.fromisoformat(end).isoformat()
    if start > end:
        raise ValueError('invalid interval')
    if end >= '2026-10-27':
        raise ValueError('development importer cannot access the registered forward interval')
    codes = {str(c).zfill(6) for c in codes}
    paths = [p for p in sorted((Path(data_dir) / 'CD_Dividend').glob('*.parquet'))
             if not p.name[:4].isdigit() or int(p.name[:4]) <= int(end[:4])]
    if not paths:
        raise ValueError('CD_Dividend source missing')
    source_files, selected = {}, []
    excluded = Counter()
    for path in paths:
        ref, digest = str(path.resolve()), _sha(path)
        source_files[ref] = digest
        frame = pd.read_parquet(path)
        required = set(AUDIT_FIELDS) - {'Annocont'}
        if required - set(frame.columns):
            raise ValueError('CD_Dividend schema missing columns: ' + str(sorted(required - set(frame.columns))))
        for idx, row in frame.iterrows():
            if _clean(row['Stkcd']) not in codes:
                excluded['outside_security_set'] += 1
                continue
            schedule = _clean(row['Schedu'])
            if schedule not in ('3', '3.0'):
                # Known not-implemented rows are excluded; unknown state within
                # the interval reaches normalization and is rejected.
                if schedule in ('1', '1.0', '2', '2.0', '4', '4.0'):
                    excluded['not_implemented'] += 1
                    continue
            ex = _date(row['Exdistdt'], 'Exdistdt', [])
            if ex and not start <= ex <= end:
                excluded['outside_ex_date_interval'] += 1
                continue
            selected.append({**row.to_dict(), 'source_ref': f'{ref}#row={idx}', 'source_sha256': digest})
    from .settlement_scope import apply_settlement_scope
    selected, scope_audit = apply_settlement_scope(selected, root=root, start=start)
    source_files.update(scope_audit['source_files_sha256'])
    from .action_supplements import apply_action_supplements
    selected, supplement_audit = apply_action_supplements(selected, root=root)
    source_files.update(supplement_audit['source_files_sha256'])
    package = normalize_dividends(selected,
        dictionary_path=Path(root) / 'data/shufe_raw/_dicts/CD_Dividend.txt',
        cash_basis=cash_basis, source_files=source_files)
    package.update({'event_supplements': supplement_audit, 'scope_exclusions': scope_audit,
        'query': {'start': start, 'end': end, 'codes': sorted(codes),
        'universe_scope': 'security union; includes events outside individual membership dates to cover retained holdings'},
        'excluded_rows': dict(excluded), 'development_only': True,
        'known_ex_date_rows_in_interval': sum(_date(r.get('Exdistdt'), 'Exdistdt', []) is not None for r in selected),
        'undated_rows_quarantined': sum(_date(r.get('Exdistdt'), 'Exdistdt', []) is None for r in selected),
        'labels_accessed': False, 'code_sha256': _sha(__file__)})
    package['sha256'] = content_hash({k: v for k, v in package.items() if k != 'sha256'})
    return package
