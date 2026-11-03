"""Audit and extend an existing frozen development campaign without new alpha search."""
from pathlib import Path
import argparse,hashlib,json,sys,platform
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import pandas as pd
from certalpha.multifactor_explanation import explain_fold
from certalpha.trade_journal import validate_journal

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj):
    with p.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def verify(source,manifest):
    for rel,digest in manifest.items():
        path=(source/rel).resolve()
        if not path.is_relative_to(source.resolve()) or sha(path)!=digest:
            raise ValueError('Source artifact mismatch: '+rel)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args(); source=args.source.resolve();out=args.out.resolve()
    manifest=json.loads((source/'verification.json').read_text(encoding='utf-8'))['artifact_sha256']
    verify(source,manifest)
    out.mkdir(parents=True,exist_ok=False)
    codefiles=[Path(__file__),ROOT/'certalpha/multifactor_explanation.py']
    plan={'schema':'certalpha.multifactor-explanation/v1','created_at':datetime.now(timezone.utc).isoformat(),
        'environment':{'python':platform.python_version(),'pandas':pd.__version__},
        'source_directory':str(source),'source_verification_sha256':sha(source/'verification.json'),
        'source_artifacts':manifest,'code_sha256':{str(p):sha(p) for p in codefiles},
        'fixed_parameters':{'max_depth':3,'min_samples_leaf':100,'random_state':29},
        'targets':'Frozen Ridge scores, never realized return labels',
        'status':'EXPLORATORY_DEVELOPMENT','allow_model_release':False,
        'claim_boundary':'Known development history; no independent evaluation. No new portfolio simulation or parameter search.'}
    write(out/'00_plan.json',plan)
    features={n:pd.read_parquet(source/f'feature_{n}.parquet') for n in ('repair','divergence')}
    teacher=pd.read_parquet(source/'signals/D_ridge.parquet')
    folds=json.loads((source/'fold_manifest.json').read_text(encoding='utf-8'))
    explanations=[]
    for fold in folds:
        result,pred=explain_fold(features,teacher,fold,**{k:plan['fixed_parameters'][k] for k in ('max_depth','min_samples_leaf')})
        result['teacher_version']=sha(source/'fold_manifest.json')+':fold'+str(fold['fold'])
        write(out/f'fold_{fold["fold"]}_explanation.json',result)
        pred.to_parquet(out/f'fold_{fold["fold"]}_proxy_scores.parquet')
        explanations.append({k:v for k,v in result.items() if k not in ('tree','rules')})
    checked=[];net_returns={}
    for path in sorted((source/'executions').glob('*.json')):
        doc=json.loads(path.read_text(encoding='utf-8')); journal=doc['trade_journal']; validate_journal(journal);checked.append(path.name)
        net_returns[path.stem]=journal['daily'][-1]['equity_cents']/journal['initial_cash_cents']-1
    comparison=pd.read_csv(source/'comparison.csv');base=comparison[comparison.scenario=='base'].set_index('method')
    for _,row in comparison.iterrows():
        if abs(net_returns[row['method']+'__'+row['scenario']]-row['net_return'])>1e-12:
            raise ValueError('Recorded net return differs from reconstructed journal equity')
    deltas={name:float(net_returns[name+'__base']-net_returns['B_equal__base']) for name in base.index}
    verify(source,manifest)
    if any(sha(Path(p))!=d for p,d in plan['code_sha256'].items()):raise ValueError('Code drift')
    report={'status':'COMPLETED','source_artifacts_verified':len(manifest),'journals_validated':len(checked),
        'frozen_plan_sha256':sha(out/'00_plan.json'),'fold_explanations':explanations,
        'exploratory_cumulative_net_return_difference_vs_equal':deltas,
        'net_returns_reconstructed_from_journals':net_returns,
        'economic_status':'NO_PROFITABLE_METHOD_IN_SOURCE_DEVELOPMENT_WINDOW',
        'model_release_allowed':False,'independent_evaluation':False,'prior_source_unchanged':True,
        'next_gate':'Candidate redesign/new frozen campaign and complete data/execution acceptance; no production promotion.'}
    write(out/'report.json',report)
    write(out/'manifest.json',{p.name:sha(p) for p in out.iterdir() if p.is_file()})
    print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':main()
