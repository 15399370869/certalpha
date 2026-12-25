"""Run: python -m scripts.run_multifactor_portfolio --manifest FILE --output NEW_DIR."""
import argparse
import json
import logging
from certalpha.multifactor_runner import run_manifest, run_family


def main():
    parser=argparse.ArgumentParser(description='Frozen multi-factor development experiment')
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--manifest')
    group.add_argument('--family',help='Frozen baseline/candidate/ablation/neighbor manifest roster')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    try:
        result=(run_family(args.family,args.output) if args.family else run_manifest(args.manifest,args.output))
    except Exception as exc:
        print(json.dumps({'status':'FAILED','reason':str(exc)},ensure_ascii=False))
        return 3
    print(json.dumps({'status':result['status'],'output':args.output,'certified':False,
                      'readiness':result.get('readiness',result.get('veto_reasons'))},ensure_ascii=False))
    return 3 if result['status']=='FAILED' else 0


if __name__=='__main__':
    raise SystemExit(main())
