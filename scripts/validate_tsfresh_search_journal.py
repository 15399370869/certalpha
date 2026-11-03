"""Small real-development integration check; never promotes its candidates."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import pandas as pd
from run_tsfresh_stability_search import _fit_preprocessor,_transform_with_parameters,_build_inner_splits,_panel_values
from certalpha.tsfresh_formula_dsl import compile_feature_registry
from certalpha.tsfresh_stability_search import InnerFold,StabilityRewardEvaluator,StabilityObjectiveGASearch
from certalpha.search_evidence_journal import SearchEvidenceJournal,inspect_journal


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=False)
    protocol_path=ROOT/'profiles/pku_certalpha/tsfresh_stability_search_v1.json'
    protocol=json.loads(protocol_path.read_text(encoding='utf-8')); cfg=protocol['development_inputs']
    paths={k:ROOT/cfg[k] for k in ('feature_matrix','sample_map','label_source','feature_registry')}
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    sources=[Path(__file__), ROOT/'scripts/run_tsfresh_stability_search.py',
        ROOT/'certalpha/tsfresh_stability_search.py',ROOT/'certalpha/tsfresh_formula_dsl.py',
        ROOT/'certalpha/search_evidence_journal.py']
    binding={'scope':'development journal integration test only; not a new efficacy experiment',
        'input_sha256':{str(p):sha(p) for p in paths.values()},
        'code_sha256':{str(p):sha(p) for p in sources},'protocol_sha256':sha(protocol_path),
        'population':4,'generations':1,'seed':20261026,'max_output':2,
        'independent_evaluation':False,'promote_candidates':False}
    journal=SearchEvidenceJournal(args.out/'search_evidence.jsonl',binding=binding)
    features=pd.read_parquet(paths['feature_matrix']); samples=pd.read_parquet(paths['sample_map'])
    close=pd.read_parquet(paths['label_source']); samples['asof']=pd.to_datetime(samples['asof'])
    target=_panel_values(close.shift(-5).div(close).sub(1.),samples)
    valid=target.notna(); counts=samples.loc[valid,'asof'].value_counts()
    dates=pd.DatetimeIndex(counts[counts>=20].index).sort_values()
    valid &= samples['asof'].isin(dates)
    features,samples,target=features.loc[valid],samples.loc[valid],target.loc[valid]
    registry=compile_feature_registry(json.loads(paths['feature_registry'].read_text(encoding='utf-8')))
    folds=[]; stable=set(features.columns)
    for split in _build_inner_splits(dates,pd.DatetimeIndex(close.index),5):
        train=samples.index[samples['asof'].isin(split['train_dates'])]
        val=samples.index[samples['asof'].isin(split['validation_dates'])]
        _,parameters=_fit_preprocessor(features.loc[train])
        x=_transform_with_parameters(features.loc[val],parameters)
        stable &= set(x.columns)
        folds.append(InnerFold(split['fold_id'],x,target.loc[val],samples.loc[val,'asof']))
    leaves=[registry.name_aliases[n] for n in sorted(stable)]
    search=StabilityObjectiveGASearch(StabilityRewardEvaluator(folds,registry),leaf_aliases=leaves,
        population=4,generations=1,seed=20261026,max_output=2,journal=journal)
    search.run(); journal.close()
    report=inspect_journal(journal.path)
    report['binding']=binding
    report['bindings_unchanged']=all(sha(Path(p))==s for p,s in
        {**binding['input_sha256'],**binding['code_sha256'],str(protocol_path):binding['protocol_sha256']}.items())
    (args.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('binding','claim_boundary')},ensure_ascii=False))
    return 0 if report['bindings_unchanged'] and not report['pending_count'] and report['aligned_daily_ic_grid'] else 2


if __name__=='__main__': raise SystemExit(main())
