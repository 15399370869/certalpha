"""Register/execute/recover a development pair on an existing central ledger."""
import argparse
import json
from certalpha.portfolio_pair_worker import register_pair, execute_pair


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['register','execute','recover'])
    p.add_argument('--directory',required=True)
    p.add_argument('--ledger')
    for name in ('candidate','baseline','panel','actions','registry','execution-json'):
        p.add_argument('--'+name)
    args=p.parse_args()
    if args.action=='register':
        names=('candidate','baseline','panel','actions','registry')
        if not args.ledger or not args.execution_json or any(not getattr(args,k) for k in names):
            p.error('register requires ledger, all five input files, and execution-json')
        from pathlib import Path
        r=register_pair(args.directory,input_paths={k:getattr(args,k) for k in names},
            execution=json.loads(Path(args.execution_json).read_text(encoding='utf8')),ledger_path=args.ledger)
        print(json.dumps({'status':'REGISTERED_DEVELOPMENT_PAIR','sha256':r['sha256']}))
    else:
        r=execute_pair(args.directory,recover=args.action=='recover')
        print(json.dumps({'status':'SEALED_DEVELOPMENT_PAIR','sha256':r['sha256'],
            'comparison':r['result']['comparison'],'formal_evaluation_authorized':False},indent=2))


if __name__=='__main__':main()
