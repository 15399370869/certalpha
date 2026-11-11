"""Predeclared order and execution ablations using the standard research runner."""
import copy
import json
from pathlib import Path

import numpy as np

from .multifactor_portfolio import CombinationError
from .multifactor_runner import _write, code_inventory, file_hash, run_manifest


def run_execution_family(family_path, output):
    path = Path(family_path).resolve()
    family_hash = file_hash(path)
    family = json.loads(path.read_text(encoding='utf8'))
    if set(family) != {'mode', 'cases'}:
        raise CombinationError('family', 'execution_v1 requires mode and cases')
    cases = family['cases']
    if not isinstance(cases, dict) or not {'baseline', 'constraints', 'costs'} <= cases.keys():
        raise CombinationError('family', 'baseline, constraints and costs cases required')
    orders = [name for name in cases if name.startswith('order_')]
    if not orders or any(not name.replace('_', '').isalnum() for name in cases):
        raise CombinationError('family', 'safe case names and at least one order case required')
    if set(cases) - {'baseline', 'constraints', 'costs'} - set(orders):
        raise CombinationError('family', 'unknown execution family case')
    paths = {name:(path.parent / value).resolve() for name,value in cases.items()}
    hashes = {name:file_hash(source) for name,source in paths.items()}
    configs = {name:json.loads(source.read_text(encoding='utf8')) for name,source in paths.items()}
    base = configs['baseline']
    seen_orders = {tuple(base["factor_ids"])}
    input_hashes = {}
    registries = set()
    for name, config in configs.items():
        source = paths[name]
        input_hashes[name] = {key:file_hash((source.parent / value).resolve())
                              for key,value in config['inputs'].items()}
        registries.add(str((source.parent / config['hyp_registry']).resolve()))
        expected_mode = name if name in {'constraints', 'costs'} else 'baseline'
        if config['risk'].get('execution_mode', 'baseline') != expected_mode:
            raise CombinationError('family', 'unexpected execution mode', case=name)
        if name in orders:
            if (len(config['factor_ids']) != len(set(config['factor_ids']))
                    or set(config['factor_ids']) != set(base['factor_ids'])
                    or config['factor_ids'] == base['factor_ids']):
                raise CombinationError('family', 'order case requires a distinct permutation', case=name)
            priority = tuple(config['factor_ids'])
            if priority in seen_orders:
                raise CombinationError('family', 'duplicate factor order', case=name)
            seen_orders.add(priority)
        elif config['factor_ids'] != base['factor_ids']:
            raise CombinationError('family', 'execution case changed factor priority', case=name)
        normalized = copy.deepcopy(config)
        reference = copy.deepcopy(base)
        for item in (normalized, reference):
            item['risk'].pop('execution_mode', None)
            item.pop('inputs')
            item.pop('hyp_registry')
            item['factor_ids'] = sorted(item['factor_ids'])
        if normalized != reference:
            raise CombinationError('family', 'case changed frozen experiment settings', case=name)
    if len(registries) != 1 or any(v != input_hashes['baseline'] for v in input_hashes.values()):
        raise CombinationError('family', 'cases require identical input bytes and hypothesis registry')
    code = code_inventory()
    _write(Path(output)/'family_registration.json', {
        'family':family, 'family_sha256':family_hash, 'manifests_sha256':hashes,
        'inputs_sha256':input_hashes, 'code_sha256':code, 'certified':False})

    def verify_frozen():
        if file_hash(path) != family_hash or code_inventory() != code:
            raise CombinationError('integrity', 'family or code changed during replay')
        for name, source in paths.items():
            current = {key:file_hash((source.parent / value).resolve())
                       for key,value in configs[name]['inputs'].items()}
            if file_hash(source) != hashes[name] or current != input_hashes[name]:
                raise CombinationError('integrity', 'family inputs changed', case=name)

    results, failures = {}, {}
    for name, source in paths.items():
        verify_frozen()
        try:
            results[name] = run_manifest(source, Path(output)/name)
        except Exception as exc:
            failures[name] = {'type':type(exc).__name__, 'reason':str(exc),
                              'details':getattr(exc, 'details', {})}
        verify_frozen()
    metrics = {}
    for name, result in results.items():
        execution = result['execution']
        deviations = [row['target_actual_l1_including_cash'] for row in result['monitor']['days']
                      if row['target_actual_l1_including_cash'] is not None]
        metrics[name] = {
            'net_return':execution['summary']['net_return'],
            'max_drawdown':execution['portfolio']['net']['max_drawdown'],
            'turnover':execution['summary']['turnover'],
            'rank_ic':result['research']['evaluation']['rank_ic'],
            'mean_target_actual_l1':float(np.mean(deviations)) if deviations else None,
            'risk_breach_days':result['monitor']['breach_days']}
    comparisons = {}
    for name, reference in [('constraints','baseline'), ('costs','constraints')]+[(k,'baseline') for k in orders]:
        if name in metrics and reference in metrics:
            comparisons[name] = {'reference':reference, 'delta':{
                key:metrics[name][key]-metrics[reference][key] for key in metrics[name]
                if metrics[name][key] is not None and metrics[reference][key] is not None}}
    order_details = {}
    order_targets = {}
    if 'baseline' in results:
        base_refits = {row['date']:row for row in results['baseline']['research']['refits']}
        for name in orders:
            if name not in results:
                continue
            rows = results[name]['research']['refits']
            if [row['date'] for row in rows] != list(base_refits):
                raise CombinationError('family', 'order refit dates differ', case=name)
            differences = []
            for row in rows:
                reference = base_refits[row['date']]['effective_original_loadings']
                current = row['effective_original_loadings']
                differences.append({'date':row['date'], 'original_loading_l1':sum(
                    abs(current[key]-reference[key]) for key in reference)})
            base_decisions = results['baseline']['execution']['allocation']['decisions']
            decisions = results[name]['execution']['allocation']['decisions']
            if [r['date'] for r in decisions] != [r['date'] for r in base_decisions]:
                raise CombinationError('family', 'order allocation dates differ', case=name)
            weights = []
            for current, reference in zip(decisions, base_decisions):
                codes = set(current['weights']) | set(reference['weights'])
                weights.append({'date':current['date'], 'target_weight_l1':sum(
                    abs(current['weights'].get(code,0)-reference['weights'].get(code,0))
                    for code in codes)})
            order_details[name] = differences
            order_targets[name] = weights
    complete_orders = all(name in metrics for name in ['baseline']+orders)
    dispersion = None
    if complete_orders:
        dispersion = {key:float(np.var([metrics[name][key] for name in ['baseline']+orders]))
                      for key in ('net_return','turnover','rank_ic')}
    report = {'status':'FAILED' if failures else 'COMPUTED', 'certified':False,
              'readiness':{'passed':False, 'reasons':['isolated_confirmation_not_run']
                           +(['case_failures'] if failures else [])},
              'metrics':metrics, 'comparisons':comparisons, 'failures':failures,
              'order_original_loading_differences':order_details,
              'order_target_weight_differences':order_targets, 'order_dispersion':dispersion, 'order_dispersion_complete':complete_orders,
              'case_failure_rate':len(failures)/len(cases)}
    _write(Path(output)/'family_result.json',report)
    return report
