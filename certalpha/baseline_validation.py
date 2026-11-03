"""Frozen research screening. A shortlist never implies independent acceptance."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from .evaluation_protocol import content_hash
from .factor_verdict import benjamini_hochberg
from .statistical_validation import InferencePolicy, block_mean_ci, hac_mean


def aligned_rank_ic(scores, labels, signal_dates):
    """Restore missing dates after the IC routine drops untestable cross sections."""
    from .prescreen import daily_rank_ic
    return daily_rank_ic(scores, labels).reindex(pd.DatetimeIndex(signal_dates))


def code_inventory(repo: Path) -> dict:
    """Pin the whole local implementation, not a hand-picked dependency subset."""
    paths = list((repo / 'certalpha').rglob('*.py'))
    paths += list((repo / 'scripts').rglob('*.py'))
    paths += list((repo / 'profiles/pku_certalpha').glob('*.json'))
    paths += [repo / 'docs/evidence/corporate_action_rounding_v1/policy_registry.json',
              repo / 'requirements.txt', repo / 'pyproject.toml']
    files = {p.relative_to(repo).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(set(paths)) if p.is_file()}
    return {'files': files, 'sha256': content_hash(files)}


def screening_policy() -> dict:
    return {
        'schema': 'certalpha.baseline-screening-policy/v1',
        'inference': asdict(InferencePolicy()),
        'ic_test': 'direction-fixed, two-sided HAC p; BH over entire frozen roster',
        'ic_q_max_exclusive': .05,
        'minimum_signed_ic_exclusive': 0.,
        'minimum_net_compound_exclusive': 0.,
        'minimum_bootstrap_mean_lower_exclusive': 0.,
        'minimum_dsr_probability_inclusive': .95,
        'maximum_pbo_inclusive': .2,
        'maximum_reality_check_p_exclusive': .05,
        'shortlist_is_acceptance': False,
        'formal_acceptance_requires': ['independent evidence', 'reconciled complete journals',
                                       'reviewed acceptance decision'],
    }


def adjudicate(candidate_ids, records, *, policy=None) -> dict:
    """Screen all candidates conservatively; preserve untestable hypotheses.

    p=1 for an untestable entry preserves the family size but is an audit
    convention, not an estimated p-value. Such a family cannot receive a pass.
    Selection diagnostics are reported by the caller and gated separately.
    """
    rules = policy or screening_policy()
    if rules != screening_policy():
        raise ValueError('unsupported screening policy')
    ids = list(candidate_ids)
    if not ids or len(set(ids)) != len(ids) or set(ids) != set(records):
        raise ValueError('complete frozen candidate roster required')
    inference = InferencePolicy(**rules['inference'])
    stats, pvalues, untestable = {}, {}, []
    for ident in ids:
        rec = records[ident]
        stat = hac_mean(rec.get('ic_series', []), direction=rec.get('direction'), policy=inference)
        stats[ident] = stat
        if 'p_one_sided' in stat and rec.get('status') == 'computed':
            p = float(stat['p_one_sided'])
            pvalues[ident] = min(1., 2. * min(p, 1. - p))
        else:
            untestable.append(ident)
            pvalues[ident] = 1.
    qvalues = benjamini_hochberg(pvalues)
    results = {}
    for ident in ids:
        rec, stat = records[ident], stats[ident]
        missing, failed = [], []
        if untestable:
            missing.append('family contains untestable candidates')
        if rec.get('status') != 'computed':
            missing.append(rec.get('failure_reason') or 'candidate did not compute')
        net = np.asarray(rec.get('net_returns', []), dtype=float)
        ci = block_mean_ci(net, inference)
        compound = float(np.prod(1 + net) - 1) if len(net) and np.isfinite(net).all() else None
        if rec.get('journal_complete') is not True:
            missing.append('complete reconciled journal missing')
        if 'mean' not in stat:
            missing.append('HAC statistic unavailable')
        elif stat['mean'] <= 0 or qvalues[ident] >= .05:
            failed.append('signed IC / two-sided BH-FDR criterion not met')
        if ci.get('status') != 'computed':
            missing.append(ci.get('reason', 'bootstrap unavailable'))
        elif ci['ci_lower'] <= 0 or compound is None or compound <= 0:
            failed.append('net compound / bootstrap criterion not met')
        # Data failure takes precedence over a numeric rejection: do not call an
        # unevaluable formula ineffective, even if another partial metric is low.
        state = 'insufficient' if missing else ('failed' if failed else 'screen_pass')
        results[ident] = {'status': state, 'missing': missing, 'failed': failed,
                          'ic_hac': stat, 'two_sided_p': pvalues[ident], 'bh_q': qvalues[ident],
                          'net_compound': compound, 'net_mean_bootstrap': ci,
                          'formal_acceptance': False}
    return {'policy': rules, 'family_size': len(ids), 'untestable': untestable,
            'p_one_for_untestable_is_conservative_placeholder': True,
            'candidates': results, 'accepted_factor_ids': [],
            'claim_boundary': 'Statistical screening is conditional on this frozen dataset and protocol.'}


def paired_ledger_delta(baseline, augmented, *, policy=None) -> dict:
    """Calculate a paired net daily utility difference after accounting checks."""
    from .trade_journal import validate_journal
    for journal in (baseline, augmented):
        if journal.get('complete') is not True:
            raise ValueError('incomplete journal cannot support paired delta')
    if baseline['dates'] != augmented['dates'] or baseline['initial_date'] != augmented['initial_date']:
        raise ValueError('paired journal calendar mismatch')
    if baseline['initial_cash_cents'] != augmented['initial_cash_cents']:
        raise ValueError('paired journal capital mismatch')
    # Factor scores are the only allowed change in the execution identity.
    bi = {k: v for k, v in baseline['identity'].items() if k != 'factor_hash'}
    ai = {k: v for k, v in augmented['identity'].items() if k != 'factor_hash'}
    if bi != ai:
        raise ValueError('paired journal execution identity mismatch')
    b, a = np.asarray(validate_journal(baseline)), np.asarray(validate_journal(augmented))
    if not len(b) or not np.isfinite(b).all() or not np.isfinite(a).all():
        raise ValueError('invalid paired daily returns')
    delta = a - b
    inference = policy or InferencePolicy()
    return {'status': 'computed', 'utility': 'mean daily simulated net portfolio return',
            'delta_u': float(delta.mean()), 'n_days': len(b),
            'block_bootstrap': block_mean_ci(delta, inference),
            'baseline_compound': float(np.prod(1+b)-1),
            'augmented_compound': float(np.prod(1+a)-1),
            'baseline_journal_sha256': baseline['sha256'],
            'augmented_journal_sha256': augmented['sha256'],
            'formal_delta_u': None,
            'claim_boundary': 'Development diagnostic; baseline admission and independent evidence are separate gates.'}
