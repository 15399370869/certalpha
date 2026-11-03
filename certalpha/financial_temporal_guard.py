"""Fail closed before financial events enter an as-of state machine.

This is a consistency guard, not proof of original publication availability.
The caller supplies effective dates using its frozen table-specific semantics.
"""
import hashlib
from pathlib import Path

import pandas as pd

VERSION = 'financial-temporal-guard/v1'


class FinancialTemporalError(ValueError):
    def __init__(self, violations):
        self.violations = violations
        self.report = {'status': 'BLOCKED', 'policy': VERSION,
                       'violations': violations, 'action': 'STOP_AFFECTED_REQUEST'}
        first = violations[0]
        super().__init__('financial PIT blocked: ' + str(first))


def policy_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def validate_events(frame, *, table, field, codes, end):
    """Validate only requested securities and versions nominally visible by end.

    Unavailable versions stay unavailable. Future (validly dated) versions do
    not block a past query. No dates, versions or values are repaired here.
    """
    scope = frame[frame['code'].isin(codes) & frame['eff'].notna()
                  & frame['eff'].le(pd.Timestamp(end))].copy()
    if scope.empty:
        return
    violations = []

    def add(mask, reason):
        for _, r in scope.loc[mask].iterrows():
            violations.append({'table': table, 'field': field, 'code': r['code'],
                'report_period': str(r['rp']), 'effective_date': str(r['eff']),
                'declaration_date': str(r.get('DeclareDate')),
                'first_publication': str(r.get('_first_publication')),
                'version': str(r['IfCorrect']), 'reason': reason})

    add(scope['eff'].lt(scope['rp']), 'AVAILABILITY_BEFORE_PERIOD_END')
    version = scope['IfCorrect']
    add(version.isna() | version.lt(0) | version.mod(1).ne(0), 'INVALID_VERSION')
    first = scope['_first_publication']
    add(first.notna() & first.lt(scope['rp']), 'FIRST_PUBLICATION_BEFORE_PERIOD_END')
    add(version.gt(0) & first.notna() & scope['eff'].lt(first),
        'CORRECTION_BEFORE_FIRST_PUBLICATION')
    keys = ['code', 'rp', 'eff', 'IfCorrect']
    conflicts = scope.groupby(keys, dropna=False)['value'].transform('nunique').gt(1)
    add(conflicts, 'CONFLICTING_VALUES_FOR_SAME_VERSION')
    if violations:
        raise FinancialTemporalError(violations)
