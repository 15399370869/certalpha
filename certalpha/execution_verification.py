"""Deterministic report comparison and data-availability checks.

Re-running the same engine proves reproducibility, not independent economic
validity. Prefix checks must rebuild signals from raw prefixes separately.
"""
import math
import pandas as pd
from .evaluation_protocol import content_hash


def compare_report(claimed, recomputed, *, atol=0.0, rtol=0.0):
    if not all(math.isfinite(v) and v >= 0 for v in (atol, rtol)):
        raise ValueError('invalid explicit tolerance')
    mismatches = []
    def visit(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                if key not in a or key not in b:
                    mismatches.append({'field': path + '/' + key, 'reason': 'missing_field'})
                else: visit(a[key], b[key], path + '/' + key)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                mismatches.append({'field': path, 'reason': 'length_mismatch'})
            for i, (av, bv) in enumerate(zip(a, b)): visit(av, bv, path + '/' + str(i))
        elif type(a) in (int, float) and type(b) in (int, float):
            if not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a,b,abs_tol=atol,rel_tol=rtol):
                mismatches.append({'field': path, 'claimed': a, 'recomputed': b})
        elif type(a) != type(b) or a != b:
            mismatches.append({'field': path, 'claimed': a, 'recomputed': b})
    visit(claimed, recomputed, '')
    return {'status': 'refuted' if mismatches else 'confirmed', 'atol': atol, 'rtol': rtol,
            'mismatches': mismatches, 'scope': 'provided fields only; not independent engine certification'}


def prefix_replay(runner, raw, cutoffs):
    """Runner consumes ONLY supplied raw data and returns time-indexed orders.

    Caller must bind code, fitted model and raw input hashes. This does not
    sandbox hidden I/O and does not certify unreported intermediate stages.
    """
    full = runner(raw.copy())
    if not isinstance(full, pd.DataFrame) or full.index.has_duplicates:
        raise ValueError('prefix runner must return a unique date-indexed DataFrame')
    reports = []
    for cutoff in cutoffs:
        cutoff = pd.Timestamp(cutoff)
        prefix = runner(raw.loc[:cutoff].copy())
        expected = full.loc[:cutoff]
        try:
            pd.testing.assert_frame_equal(expected, prefix, check_exact=True)
            status, mismatch = 'confirmed', None
        except AssertionError as exc:
            status, mismatch = 'refuted', str(exc)
        reports.append({'cutoff': cutoff.isoformat(), 'status': status, 'mismatch': mismatch})
    return {'status': 'confirmed' if reports and all(r['status']=='confirmed' for r in reports) else 'refuted',
            'cutoffs': reports, 'scope': 'black-box prefix invariance of returned stages; hidden I/O not isolated'}


def label_available(row, *, evaluation_at):
    """Interval end alone is not availability; every dependency must have arrived."""
    def stamp(v):
        t = pd.Timestamp(v)
        if pd.isna(t) or t.tz is None: raise ValueError('availability timestamps require timezone')
        return t
    try:
        now = stamp(evaluation_at)
        end = stamp(row['interval_end_at'])
        produced = stamp(row['computed_at'])
        declared = stamp(row['available_at'])
        deps = [stamp(d) for d in row['dependency_available_at']]
        if not deps or produced < max(end, *deps) or declared < produced:
            return False
        return max(end, declared, produced, *deps) <= now
    except (KeyError, ValueError, TypeError):
        return False
