"""Filter factor lookbacks before a new prospective history-window registration."""
from copy import deepcopy
from .d2_input_assembly import history_requirement
from .evaluation_protocol import content_hash


def select_factors(manifest, window=90):
    if type(window) is not int or window < 21:
        raise ValueError('window must cover at least 21 execution observations')
    previous=manifest.get('history_window_selection',{})
    selected = []; skipped = deepcopy(previous.get('skipped',[])); requirements = dict(previous.get('requirements',{}))
    for feature in manifest['features']:
        try:
            need = history_requirement({'features': [feature]}, buffer_sessions=0, strict=True)['formula_sessions']
        except (ValueError, SyntaxError) as exc:
            skipped.append(dict(id=feature['feature_id'], reason='UNKNOWN_WINDOW', detail=str(exc)))
            continue
        requirements[feature['feature_id']] = need
        if need > window:
            skipped.append(dict(id=feature['feature_id'], reason='WINDOW_EXCEEDS_LIMIT',
                                required_sessions=need, available_sessions=window))
        else:
            selected.append(deepcopy(feature))
    if not selected:
        raise ValueError('no factors fit the declared history window')
    result = deepcopy(manifest)
    result['features'] = selected
    result['public_count'] = sum(bool(f.get('library')) for f in selected)
    result['mined_count'] = len(selected) - result['public_count']
    result['feature_contract']['feature_ids'] = [f['feature_id'] for f in selected]
    result['feature_contract']['mined_expressions'] = [f['expression'] for f in selected if not f.get('library')]
    result['feature_contract_sha256'] = content_hash(result['feature_contract'])
    result['history_window_selection'] = dict(window_sessions=window, original_factor_count=previous.get('original_factor_count',len(manifest['features'])),
        skipped=skipped, requirements=requirements, historical_backtest_fill=False,
        older_history='leave_missing', selection_basis='formula requirements only; no return-based selection')
    result['status'] = 'PROSPECTIVE_HISTORY_WINDOW_SELECTED'
    return result
