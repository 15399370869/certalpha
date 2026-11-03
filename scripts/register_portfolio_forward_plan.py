"""Register net-return rules separately; never execute an evaluation."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from certalpha.portfolio_forward_plan import register_plan,verify_plan
from certalpha.evaluation_protocol import default_protocol_ref
from certalpha.tsfresh_execution_guard import CENTRAL_LEDGER,RUN


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--first-signal-date',required=True)
    args=parser.parse_args()
    register_plan(args.out,root=ROOT,first_signal_date=args.first_signal_date,
        model_dir=RUN,protocol_ref=default_protocol_ref('portfolio'),ledger_path=CENTRAL_LEDGER)
    print(json.dumps(verify_plan(args.out),ensure_ascii=False,indent=2))
