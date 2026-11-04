"""Bounded development comparison. No selection reward from frozen forward data."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
import re
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from .daily_sim_campaign import scores, save_new, sha
from .evaluation_protocol import content_hash
from .factor_postprocess import replay_postprocessed_factor
from .preprocessing import PreprocessingConfig
from .multifactor_portfolio import CombinationProtocol, combine_walk_forward
from .multifactor_runner import code_inventory
from .portfolio_execution import safe_portfolio_execution
from .strict_execution_inputs import compare_execution_journals
from .trade_journal import validate_journal
from .prescreen import daily_rank_ic


def experiment_code_inventory():
    root = Path(__file__).resolve().parent.parent
    return {**code_inventory(), **{name: sha(root/name) for name in (
        'scripts/run_factor_quality_experiment.py', 'scripts/prepare_factor_quality_development.py')}}


def diagnostics(signal, labels, industry, market_value, member):
    """Outcome validity is used here only, never to construct a trading score."""
    ic = daily_rank_ic(signal, labels, min_stocks=20).dropna()
    size = np.log(market_value.where(market_value > 0))
    size_corr = signal.corrwith(size, axis=1).dropna()
    within, industry_exposure = [], []
    for day, row in signal.iterrows():
        z = (row-row.mean())/row.std(ddof=0) if row.std(ddof=0) > 1e-12 else row*np.nan
        groups = industry.loc[day]
        means = z.groupby(groups).mean().dropna()
        if len(means):
            industry_exposure.append(float(np.sqrt(np.mean(means**2))))
        vals = []
        for group in groups.dropna().unique():
            valid = groups.eq(group) & row.notna() & labels.loc[day].notna()
            if valid.sum() >= 3:
                a, b = row[valid], labels.loc[day, valid]
                if a.nunique() > 1 and b.nunique() > 1:
                    vals.append((float(a.rank().corr(b.rank())), int(valid.sum())))
        if vals:
            within.append(float(np.average([v for v, n in vals], weights=[n for v, n in vals])))
    return {'rank_ic': float(ic.mean()) if len(ic) else None,
            'icir_unannualized': float(ic.mean()/ic.std(ddof=1)) if len(ic)>1 and ic.std(ddof=1)>1e-12 else None,
            'valid_ic_days': len(ic), 'within_industry_rank_ic': float(np.mean(within)) if within else None,
            'within_industry_ic_days': len(within),
            'mean_abs_log_float_mv_correlation': float(size_corr.abs().mean()) if len(size_corr) else None,
            'mean_industry_standardized_mean_rms': float(np.mean(industry_exposure)) if industry_exposure else None,
            'feature_coverage': float(signal.notna().sum().sum()/max(1, member.sum().sum())),
            'industry_exposure_definition': 'equal weight across observed industry means per session; diagnostic, not portfolio exposure'}


def run_experiment(manifest_path, output):
    """Every case is budgeted before data values are opened. Failures stay recorded."""
    out = Path(output); out.mkdir(parents=True, exist_ok=False)
    try:
        return _run(manifest_path, out)
    except Exception as exc:
        save_new(out/'error.json', {'status': 'FAILED', 'reason': str(exc), 'formal_delta_u': None})
        raise


def _run(manifest_path, out):
    from . import dual_track, trial_ledger
    path = Path(manifest_path).resolve()
    m = json.loads(path.read_text(encoding='utf8'))
    required = {'schema', 'scope', 'inputs', 'factors', 'preprocessing', 'start', 'end', 'horizon',
                'combination_start', 'combination_factors', 'combination_preprocessing', 'combination', 'combination_cases',
                'execution', 'stress_scenarios', 'baseline', 'hyp_id', 'hyp_registry'}
    if set(m) != required or m['schema'] != 'certalpha.factor-quality-experiment/v1':
        raise ValueError('invalid experiment manifest')
    if m['scope'].get('type') != 'development_only' or not m['scope'].get('prior_exposure'):
        raise ValueError('explicit development exposure scope required')
    if set(m['inputs']) != {'panel', 'execution_panel', 'actions', 'registry'}:
        raise ValueError('invalid source roster')
    paths = {k: (path.parent/v).resolve() for k, v in m['inputs'].items()}
    hashes = {k: sha(v) for k, v in paths.items()}
    configs = {k: PreprocessingConfig(**v).validate() for k, v in m['preprocessing'].items()}
    safe_name = lambda v: isinstance(v, str) and re.fullmatch(r'[A-Za-z0-9_-]+', v) is not None
    if not configs or any(not safe_name(k) for k in configs):
        raise ValueError('invalid preprocessing roster')
    factor_ids = [f['id'] for f in m['factors']]
    if not factor_ids or len(set(factor_ids)) != len(factor_ids) or any(not safe_name(k) for k in factor_ids):
        raise ValueError('invalid factor roster')
    if not m['stress_scenarios'] or any(not safe_name(k) for k in [*m['stress_scenarios'], *m['combination_cases']]):
        raise ValueError('invalid scenario roster')
    if any(set(v)-{'orthogonalization', 'weighting'} for v in m['combination_cases'].values()):
        raise ValueError('combination comparisons may change only transform/weighting, not sample or gates')
    if set(m['combination_factors'])-set(factor_ids) or m['combination_preprocessing'] not in configs:
        raise ValueError('unknown combination inputs')
    case_ids = [f['id']+'__'+k for f in m['factors'] for k in configs] + ['combo__'+k for k in m['combination_cases']]
    if len(set(case_ids)) != len(case_ids) or m['baseline'] not in case_ids:
        raise ValueError('invalid comparison/baseline identity')
    if m['horizon'] != m['combination']['horizon'] or m['horizon'] != 5:
        raise ValueError('v1 requires common 5-session label')
    code = experiment_code_inventory()
    frozen = save_new(out/'registration.json', {'manifest': m, 'input_sha256': hashes, 'manifest_sha256': sha(path),
        'code_sha256': code, 'registered_at_utc': datetime.now(timezone.utc).isoformat(),
        'attempt_budget': len(case_ids), 'execution_budget': len(case_ids)*len(m['stress_scenarios']),
        'candidate_roster': case_ids, 'formal_delta_u': None, 'source_vintages_verified': False})
    registry = str((path.parent/m['hyp_registry']).resolve())
    # Hypothesis must exist with an adequate predeclared budget. No reset on rerun.
    attempts = {}
    for case in case_ids:
        run_id = 'quality_'+content_hash([frozen['sha256'], case])[:24]
        receipt = dual_track.consume_exploration_trial(m['hyp_id'], run_id, registry_path=registry)
        tid = trial_ledger.increment(label=case, event_type='factor_quality_comparison', trial_kind='exploration',
            family_id=m['hyp_id'], ast_hash=content_hash([case, m]), protocol_hash=frozen['sha256'])
        attempts[case] = {'run_id': run_id, 'trial_id': tid, 'budget_receipt': receipt}
    save_new(out/'attempts.json', attempts)
    panel = pd.read_parquet(paths['panel'])
    execution = pd.read_parquet(paths['execution_panel']).loc[m['start']:m['end']]
    dates = execution.index
    evaluation_dates = dates[dates >= pd.Timestamp(m['combination_start'])]
    if not len(dates) or not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError('invalid execution calendar')
    labels = (panel['close'].shift(-m['horizon'])/panel['open'].shift(-1)-1).replace([np.inf, -np.inf], np.nan)
    member = panel['universe_member'].eq(True)
    if not panel.index.intersection(dates).equals(dates) or not panel['close'].columns.equals(execution['close'].columns):
        raise ValueError('feature/execution axes mismatch')
    actions_doc = json.loads(paths['actions'].read_text(encoding='utf8'))
    actions = actions_doc['rows'] if isinstance(actions_doc, dict) else actions_doc
    signals, results = {}, {}
    for spec in m['factors']:
        family = {}; family_results = {}
        for mode, config in configs.items():
            case = spec['id']+'__'+mode
            print('preprocessing', case, flush=True)
            cfg = SimpleNamespace(preprocessing=asdict(config), winsorize=False, neutralize_amount=False, seed=42)
            final, diag, audit = replay_postprocessed_factor(lambda p: scores(p, spec), panel, cfg,
                probe_dates=[panel.index[len(panel)//2], panel.index[-30]])
            family_results[case] = {'config': config.snapshot(), 'preprocessing': diag, 'prefix_audit': audit,
                                    'status': 'COMPUTED' if audit['verdict']=='passed' else 'INSUFFICIENT_PREPROCESSING_EVIDENCE'}
            if audit['verdict']=='passed':
                family[case] = final
        # Same decision-time eligible universe across the preprocessing arms of
        # each formula. Label validity is deliberately absent from this mask.
        common = member.copy()
        for signal in family.values():
            common &= np.isfinite(signal)
        for case, signal in family.items():
            record = family_results[case]
            record['native_feature_coverage'] = float(signal.loc[dates].notna().sum().sum()/member.loc[dates].sum().sum())
            if len(family) != len(configs):
                record['status'] = 'INSUFFICIENT_PAIRED_PREPROCESSING'; continue
            signals[case] = signal.where(common)
            record['statistics'] = diagnostics(signals[case].loc[evaluation_dates], labels.loc[evaluation_dates], panel['industry'].loc[evaluation_dates],
                                               panel['float_mv'].loc[evaluation_dates], member.loc[evaluation_dates])
            record['comparison_scope'] = 'common decision-time valid subset; exclusions and coverage reported, not the full universe'
        results.update(family_results)
    save_new(out/'preprocessing_results.json', results)
    combination_inputs = {k: signals[k+'__'+m['combination_preprocessing']] for k in m['combination_factors']
                          if k+'__'+m['combination_preprocessing'] in signals}
    for name, choice in m['combination_cases'].items():
        case = 'combo__'+name
        print('combination', case, flush=True)
        try:
            if set(combination_inputs) != set(m['combination_factors']):
                raise ValueError('missing preprocessed factor inputs')
            active = member.copy()
            for signal in combination_inputs.values():
                active &= np.isfinite(signal)
            # Warm-up is a declared prefix, never a label-driven calendar filter.
            first = panel.index.get_loc(pd.Timestamp(m['start']))
            frames = {k: v.iloc[first:] for k, v in combination_inputs.items()}
            protocol = CombinationProtocol(**{**m['combination'], **choice})
            signal, report = combine_walk_forward(frames, labels.iloc[first:], active.iloc[first:],
                start=m['combination_start'], protocol=protocol, directions={k: 1 for k in frames})
            signals[case] = signal
            results[case] = {'status': 'COMPUTED', 'research': report}
        except Exception as exc:
            results[case] = {'status': 'INSUFFICIENT_COMBINATION_EVIDENCE', 'reason': str(exc)}
    save_new(out/'signal_results.json', results)
    # All ledger comparisons, including single-factor arms, use the same fixed
    # start as the walk-forward combination. No filling earlier model scores.
    trade_dates = dates[dates >= pd.Timestamp(m['combination_start'])]
    trading_panel = execution.loc[trade_dates]
    history = execution.loc[execution.index < trade_dates[0]]
    journals = {}; comparisons = []
    for case in case_ids:
        if case not in signals:
            continue
        case_dir = out/case; case_dir.mkdir()
        signal = signals[case].reindex(trade_dates)
        signal.to_parquet(case_dir/'scores.parquet')
        for stress, assumptions in m['stress_scenarios'].items():
            print('execution', case, stress, flush=True)
            result = safe_portfolio_execution(signal, trading_panel, history_panel=history, corporate_actions=actions,
                protocol_registry_path=str(paths['registry']), daily_stress=assumptions, **m['execution'])
            row = {'case': case, 'stress': stress, 'status': result['status'], 'summary': result['summary'],
                   'cost_source': 'unknown', 'formal_delta_u': None}
            if result['status'] == 'COMPUTED':
                journal = result['trade_journal']; validate_journal(journal)
                save_new(case_dir/(stress+'_journal.json'), {'journal': journal})
                journals[case, stress] = journal
                row['cost_source'] = 'simulated_fill_ledger'
                row['journal_sha256'] = journal['sha256']
            else:
                row['reason'] = result.get('reason')
            comparisons.append(row)
            save_new(case_dir/(stress+'_result.json'), row)
    for row in comparisons:
        pair = (row['case'], row['stress']); base = (m['baseline'], row['stress'])
        if pair in journals and base in journals:
            row['paired_development_increment'] = compare_execution_journals(journals[pair], journals[base])
    if hashes != {k: sha(v) for k, v in paths.items()} or code != experiment_code_inventory() or sha(path) != frozen['manifest_sha256']:
        raise ValueError('experiment inputs/code changed during execution')
    return save_new(out/'comparison.json', {'schema': m['schema'], 'scope': m['scope'], 'registration_sha256': frozen['sha256'],
        'signal_results': results, 'executions': comparisons, 'formal_delta_u': None,
        'forward_status': 'NOT_REGISTERED', 'forward_blockers': ['no_new_candidate_confirmation',
            'source_arrival_receipts_not_available_for_historical_replay', 'full_pipeline_confirmation_not_performed'],
        'claim_boundary': 'Development comparisons only. Costs are simulated fills; no observed auction or real-account replication claim.'})
