"""Export new analytics from saved journals; never rewrite source snapshots."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from certalpha.portfolio_evaluation import evaluate_snapshot


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--benchmark-json',type=Path)
    parser.add_argument('--in-sample-snapshot',type=Path)
    parser.add_argument('--parameter-cases-json',type=Path)
    parser.add_argument('--walk-forward-json',type=Path)
    args=parser.parse_args()
    def read(p): return json.loads(p.read_text(encoding='utf-8'))
    def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
    sources=[p.resolve() for p in (args.snapshot,args.benchmark_json,args.in_sample_snapshot,
        args.parameter_cases_json,args.walk_forward_json) if p]
    args.out.mkdir(parents=True,exist_ok=False)
    bindings={str(p):sha(p) for p in sources}
    plan={'registered_at_utc':datetime.now(timezone.utc).isoformat(),'input_sha256':bindings,
        'code_sha256':{str(p):sha(p) for p in [Path(__file__),ROOT/'certalpha/portfolio_evaluation.py',
            ROOT/'certalpha/statistical_validation.py',ROOT/'certalpha/trade_journal.py']},
        'independent_evaluation':False,'purpose':'read-only analytics derivation, not new validation'}
    (args.out/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    snapshot=read(args.snapshot)
    if 'portfolio_execution' not in snapshot and 'execution' in snapshot:
        snapshot={'portfolio_execution':snapshot['execution']}
    inputs=snapshot.setdefault('evaluation_inputs',{})
    for key,path in [('benchmark',args.benchmark_json),('parameter_cases',args.parameter_cases_json),
                     ('walk_forward_folds',args.walk_forward_json)]:
        if path: inputs[key]=read(path)
    if args.in_sample_snapshot:
        doc=read(args.in_sample_snapshot)
        inputs['in_sample_portfolio']=doc.get('portfolio_execution',doc.get('execution'))
    result=evaluate_snapshot(snapshot)
    for p,digest in {**bindings,**plan['code_sha256']}.items():
        if sha(Path(p))!=digest: raise ValueError('运行中输入或代码变化: '+p)
    (args.out/'evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'status':result['status'],'output':str(args.out),'source_snapshots_unchanged':True}))
    return 0 if result['status']=='computed' else 2


if __name__=='__main__': raise SystemExit(main())
