"""Development-only V2 experiment; never overwrites V1 or registers forward access."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tsfresh_stability_search import (
    _fit_preprocessor, _transform_with_parameters, _build_inner_splits,
    _panel_values, _freeze_ridge,
)
from run_tsfresh_abcd_pilot import sha256_file, write_json, top_relevant
from certalpha.tsfresh_formula_dsl import compile_feature_registry, evaluate_formula
from certalpha.tsfresh_stability_search import StabilityObjectiveGASearch, StabilityRewardEvaluator
from certalpha.tsfresh_stability_reward_v2 import (
    VERSION, RewardWeightsV2, ProvenanceFold, StabilityRewardEvaluatorV2,
    missing_provenance, digest, daily_abs_rank_similarity,
)
from certalpha.tsfresh_stability_search import StabilitySearchError
from certalpha.tsfresh_formula_dsl import TSFreshFormulaError

DEFAULT_PROTOCOL = ROOT/'profiles/pku_certalpha/tsfresh_stability_search_v2.json'


def load_protocol(path):
    p = json.loads(Path(path).read_text(encoding='utf-8'))
    if p.get('schema') != 'certalpha.tsfresh-stability-search/v2' or p.get('reward_version') != VERSION:
        raise ValueError('explicit V2 protocol and reward version required')
    if p.get('status') != 'REGISTERED_BEFORE_TRAINING_SEARCH':
        raise ValueError('unregistered V2 protocol')
    RewardWeightsV2.from_config(p['reward']['weights'])
    if p['prospective_forward']['status'] != 'NOT_REGISTERED_WITH_THIS_EXPERIMENT':
        raise ValueError('this experiment cannot register or consume forward rights')
    if p['redundancy']['selected_policy'] != 'prior_seed_context_then_greedy_rerank':
        raise ValueError('unsupported selected reference policy')
    baseline_ids = [r['id'] for r in p['redundancy']['baselines']]
    if not baseline_ids or len(set(baseline_ids)) != len(baseline_ids):
        raise ValueError('nonempty unique baseline definitions required')
    if any(r['kind'] not in ('momentum', 'reversal', 'volatility') or
           not isinstance(r['window'], int) or isinstance(r['window'], bool) or r['window'] < 2
           for r in p['redundancy']['baselines']):
        raise ValueError('unsupported baseline definition')
    return p


def baseline_outputs(close, samples, definitions):
    columns = {}
    for spec in definitions:
        w = spec['window']
        if spec['kind'] == 'volatility':
            frame = close.pct_change(fill_method=None).rolling(w, min_periods=w).std(ddof=1)
        else:
            frame = close.div(close.shift(w)).sub(1.)
            if spec['kind'] == 'reversal': frame = -frame
        columns['baseline::'+spec['id']] = _panel_values(frame, samples)
    return pd.DataFrame(columns, index=samples.index)


def run(out: Path, protocol_path: Path) -> int:
    protocol_path, out = Path(protocol_path).resolve(), Path(out)
    protocol = load_protocol(protocol_path)
    out.mkdir(parents=True, exist_ok=False)
    inputs = protocol['development_inputs']
    paths = {k: ROOT/inputs[k] for k in ('feature_matrix','sample_map','feature_registry','label_source')}
    library_root = ROOT/protocol['redundancy']['accepted_library_root']
    # Freeze the catalogue and the full declared reference list before reading
    # any training scores. Never silently add newly accepted factors mid-search.
    paths['accepted_index'] = library_root/'index.json'
    cards = sorted((library_root/'cards').glob('*.json'))
    if [p.stem for p in cards] != sorted(protocol['redundancy']['accepted_factor_ids']):
        raise ValueError('accepted-library catalogue changed; register a new reference list')
    for card_path in cards:
        card = json.loads(card_path.read_text(encoding='utf-8'))
        fid = card_path.stem
        start, end = card['date_range']
        if start < inputs['date_range'][0] or end > inputs['date_range'][1]:
            raise ValueError('accepted output extends beyond development window; a train-only export is required')
        paths['card::'+fid] = card_path
        output_path = (library_root/card['daily_output_relpath']).resolve()
        if not output_path.is_relative_to(library_root.resolve()):
            raise ValueError('accepted output path escapes library')
        paths['output::'+fid] = output_path
    forbidden = set(inputs['prior_outer_result_files_forbidden'])
    if any(p.name in forbidden for p in paths.values()):
        raise ValueError('forbidden outer result in input list')
    source_names = ['scripts/run_tsfresh_stability_search_v2.py','scripts/run_tsfresh_stability_search.py',
                    'scripts/run_tsfresh_abcd_pilot.py','certalpha/tsfresh_stability_reward_v2.py',
                    'certalpha/tsfresh_stability_search.py','certalpha/tsfresh_formula_dsl.py',
                    'certalpha/accepted_factor_library.py','certalpha/evaluation_protocol.py']
    prereg = {'schema':'certalpha.tsfresh-reward-experiment/v2', 'at':datetime.now(timezone.utc).isoformat(),
              'protocol':protocol, 'protocol_sha256':sha256_file(protocol_path),
              'effective_weights':asdict(RewardWeightsV2.from_config(protocol['reward']['weights'])),
              'inputs':{k:{'path':str(p),'sha256':sha256_file(p)} for k,p in paths.items()},
              'code':{p:sha256_file(ROOT/p) for p in source_names},
              'outer_or_forward_read':False, 'written_before_training_load':True}
    write_json(out/'00_preregistration_snapshot.json',prereg)
    (out/'00_preregistration_snapshot.json').chmod(0o444)
    print('V2 registered; loading declared development inputs',flush=True)
    features, samples = pd.read_parquet(paths['feature_matrix']), pd.read_parquet(paths['sample_map'])
    registry = compile_feature_registry(json.loads(paths['feature_registry'].read_text(encoding='utf-8')))
    close = pd.read_parquet(paths['label_source'])
    if not features.index.equals(samples.index) or features.index.has_duplicates:
        raise ValueError('invalid sample alignment')
    if features.shape != (inputs['expected_sample_count'], inputs['expected_feature_count']):
        raise ValueError('development matrix shape changed')
    observed = [str(pd.Timestamp(samples['asof'].min()).date()), str(pd.Timestamp(samples['asof'].max()).date())]
    if observed != inputs['date_range'] or samples['asof'].nunique() != inputs['expected_asof_date_count']:
        raise ValueError('development date boundary changed')
    horizon = int(protocol['label']['horizon_trading_sessions'])
    target_panel = close.shift(-horizon).div(close).sub(1.)
    target = _panel_values(target_panel, samples)
    # Restrict label exits as well as signal dates to the declared development data.
    calendar = pd.DatetimeIndex(close.index)
    exits = calendar.get_indexer(pd.DatetimeIndex(samples['asof'])) + horizon
    valid = target.notna() & (exits < len(calendar))
    valid &= np.array([i < len(calendar) and calendar[i] <= pd.Timestamp(inputs['date_range'][1]) for i in exits])
    n = samples.loc[valid,'asof'].value_counts()
    dates = pd.DatetimeIndex(n[n >= protocol['label']['minimum_stocks_per_date']].index).sort_values()
    valid &= samples['asof'].isin(dates)
    features, samples, target = features.loc[valid], samples.loc[valid], target.loc[valid]
    refs = baseline_outputs(close, samples, protocol['redundancy']['baselines'])
    if cards:
        from certalpha.accepted_factor_library import AcceptedFactorLibrary
        library = AcceptedFactorLibrary(library_root)
        for card_path in cards:
            card = library.get_card(card_path.stem,verify=True)
            # Imported outputs must explicitly bind the same source sample panel,
            # securities and preprocessing role; unknown provenance is not zero redundancy.
            scope = card['acceptance_evidence'].get('tsfresh_reference_scope',{})
            if scope != {'label_source_sha256':prereg['inputs']['label_source']['sha256'],
                         'sample_map_sha256':prereg['inputs']['sample_map']['sha256'],
                         'role':'development_reference'}:
                raise ValueError('accepted factor lacks compatible development-reference provenance')
            refs['accepted::'+card_path.stem] = _panel_values(library.load_output(card_path.stem),samples)
    refs.to_parquet(out/'development_reference_outputs.parquet')
    folds, manifests, stable = [], [], None
    for split in _build_inner_splits(dates, calendar, horizon):
        tid = samples.index[samples['asof'].isin(split['train_dates'])]
        vid = samples.index[samples['asof'].isin(split['validation_dates'])]
        _, params = _fit_preprocessor(features.loc[tid], min_finite_share=protocol['preprocessing']['min_finite_share'])
        x = _transform_with_parameters(features.loc[vid],params)
        missing, filled = missing_provenance(features.loc[vid],x)
        stable = set(x.columns) if stable is None else stable & set(x.columns)
        fd = out/split['fold_id']; fd.mkdir()
        for name,frame in [('parameters',params),('raw_missing_mask',missing),('imputed_mask',filled),
                           ('validation_features',x),('references',refs.loc[vid])]:
            frame.to_parquet(fd/(name+'.parquet'))
        folds.append(ProvenanceFold(split['fold_id'],x,target.loc[vid],samples.loc[vid,'asof'],
                     tuple(str(d.date()) for d in split['purged_dates']),missing,filled,refs.loc[vid]))
        manifests.append({'fold_id':split['fold_id'],'train_dates':[str(d.date()) for d in split['train_dates']],
                          'validation_dates':[str(d.date()) for d in split['validation_dates']],
                          'purged_dates':[str(d.date()) for d in split['purged_dates']],
                          'raw_missing_share':float(missing.to_numpy().mean()),
                          'filled_cell_share':float(filled.to_numpy().mean()),
                          'preprocessing_parameter_sha256':sha256_file(fd/'parameters.parquet')})
    write_json(out/'inner_fold_manifest.json',manifests)
    leaves = [registry.name_aliases[c] for c in sorted(stable) if c in registry.name_aliases]
    cfg = protocol['ga']; red = protocol['redundancy']; dsl=protocol['dsl']
    evaluator = StabilityRewardEvaluatorV2(folds,registry,
        weights=RewardWeightsV2.from_config(protocol['reward']['weights']), development_window=tuple(observed),
        min_reference_day_share=red['min_valid_day_share'],min_reference_stocks=red['min_stocks'],
        max_depth=dsl['max_depth'],max_leaves=dsl['max_leaves'])
    # Diagnose the highest raw-missing leaves by a preregistered, label-free
    # rule. These observations are retained but never seed selection.
    sparse_rates = pd.concat([f.raw_missing_mask[sorted(stable)] for f in folds]).mean()
    probe_names = sorted(stable,key=lambda c:(-sparse_rates[c],c))[:protocol['diagnostics']['sparse_leaf_count']]
    legacy = StabilityRewardEvaluator(folds,registry,max_depth=dsl['max_depth'],max_leaves=dsl['max_leaves'])
    probes=[]
    for name in probe_names:
        expression=registry.name_aliases[name]
        try:
            probes.append({'feature':name,'expression':expression,'status':'EVALUATED',
                           'v1':legacy.evaluate(expression).to_dict(),'v2':evaluator.evaluate(expression).to_dict()})
        except (StabilitySearchError,TSFreshFormulaError) as e:
            probes.append({'feature':name,'expression':expression,'status':'REJECTED_ENGINEERING','reason':str(e)})
    write_json(out/'sparse_leaf_diagnostics.json',probes)
    seed_runs, proposals, context = [], {}, []
    for seed in cfg['seeds']:
        evaluator.set_selected(context)
        search = StabilityObjectiveGASearch(evaluator,leaf_aliases=leaves,population=cfg['population'],
                  generations=cfg['generations'],seed=seed,max_output=cfg['per_seed_selected'],tournament=cfg['tournament'])
        result=search.run()
        result['schema']='certalpha.tsfresh-stability-ga/v2'
        result['reward_version']=VERSION
        for row in result['selected']: proposals[row['ast_hash']]=row
        seed_runs.append({'seed':seed,'result':result,'attempts':search.attempts})
        write_json(out/f'seed_{seed}_audit.json',seed_runs[-1])
        context=list(dict.fromkeys(context+[r['expression'] for r in result['selected']]))
        print(f"seed={seed} attempts={len(search.attempts)} references={len(evaluator.references[0].columns)}",flush=True)
    selected, rounds = [], []
    while proposals and len(selected)<cfg['final_formula_limit']:
        evaluator.set_selected([r['expression'] for r in selected])
        scored=[]; rejected=[]
        for key,row in proposals.items():
            try: scored.append(evaluator.evaluate(row['expression']).to_dict())
            except (StabilitySearchError,TSFreshFormulaError) as e:
                rejected.append({'ast_hash':key,'expression':row['expression'],'status':'REJECTED_ENGINEERING','reason':str(e)})
        rounds.append({'reference_pool_id':evaluator.reference_pool_id,'scores':scored,'rejected':rejected})
        if not scored: break
        winner=max(scored,key=lambda r:(r['reward'],r['ast_hash']))
        selected.append(winner); proposals.pop(winner['ast_hash'])
        for r in rejected: proposals.pop(r['ast_hash'],None)
    if not selected: raise ValueError('no evaluable V2 candidate')
    write_json(out/'selection_rounds.json',rounds)
    write_json(out/'candidate_shortlist.json',{'schema':'certalpha.tsfresh-stability-shortlist/v2',
               'model_version':protocol['model_version'],'formulas':selected,'independent_acceptance':False})
    # Paired method diagnostics on identical candidates/data, never a claim of OOS improvement.
    evaluator.set_selected([])
    paired=[{'expression':r['expression'],'v1':legacy.evaluate(r['expression']).to_dict(),
             'v2':evaluator.evaluate(r['expression']).to_dict()} for r in selected]
    write_json(out/'paired_reward_diagnostics.json',paired)
    full,params=_fit_preprocessor(features,min_finite_share=protocol['preprocessing']['min_finite_share'])
    direct=top_relevant(full,target,limit=protocol['frozen_models']['direct_features'])
    raw=pd.DataFrame({f"dsl::{r['ast_hash'][:16]}":evaluate_formula(r['expression'],full,samples['asof'],registry,
          max_depth=dsl['max_depth'],max_leaves=dsl['max_leaves'])*r['direction'] for r in selected},index=full.index)
    formula, fparams=_fit_preprocessor(raw)
    params.to_parquet(out/'raw_preprocessing.parquet'); fparams.to_parquet(out/'formula_preprocessing.parquet')
    raw.to_parquet(out/'selected_development_outputs.parquet')
    alpha=protocol['frozen_models']['ridge_alpha']
    write_json(out/'frozen_model_bundle.json',{'schema':'certalpha.tsfresh-stability-frozen-models/v2',
       'model_version':protocol['model_version'],'baseline':_freeze_ridge('T_DIRECT_V2',full[direct],target,alpha),
       'candidate':_freeze_ridge('T_STABLE_V2',pd.concat([full[direct],formula],axis=1),target,alpha),
       'selected_formulas':selected,'forward_status':'NOT_REGISTERED_WITH_THIS_EXPERIMENT'})
    final_inputs={k:sha256_file(p) for k,p in paths.items()}
    no_drift=(all(final_inputs[k]==prereg['inputs'][k]['sha256'] for k in paths)
              and all(sha256_file(ROOT/p)==v for p,v in prereg['code'].items())
              and sha256_file(protocol_path)==prereg['protocol_sha256'])
    write_json(out/'integrity_check.json',{'no_drift':no_drift,'inputs_after':final_inputs})
    if not no_drift: raise RuntimeError('source/input drift: experiment cannot be accepted')
    report={'schema':'certalpha.tsfresh-stability-training-report/v2','status':'DEVELOPMENT_EXPERIMENT_COMPLETE',
            'reward_version':VERSION,'sample_count':len(features),'asof_count':samples['asof'].nunique(),
            'stable_leaves':len(leaves),'baseline_reference_count':len(refs.columns),
            'accepted_factor_count':len(cards),'selected_count':len(selected),
            'effective_weights':asdict(evaluator.weights),'no_drift':no_drift,
            'evaluated_attempts':sum(r['result']['evaluated_attempt_count'] for r in seed_runs),
            'engineering_rejections':sum(r['result']['engineering_rejection_count'] for r in seed_runs),
            'outer_or_forward_read':False,'independent_effectiveness_claim':False,
            'claim_boundary':'This is a versioned development engineering comparison, not independent confirmation or evidence of profitability.'}
    write_json(out/'training_report.json',report)
    write_json(out/'artifact_hashes.json',{str(p.relative_to(out)):sha256_file(p) for p in sorted(out.rglob('*')) if p.is_file()})
    print(json.dumps(report,ensure_ascii=False),flush=True)
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True)
    parser.add_argument('--protocol',default=str(DEFAULT_PROTOCOL));args=parser.parse_args()
    raise SystemExit(run(Path(args.out),Path(args.protocol)))
