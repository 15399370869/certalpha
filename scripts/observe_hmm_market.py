"""Produce a separate HMM observation artifact from explicit market/calendar CSVs."""
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from certalpha.hmm_market_observer import report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('market','calendar','market-id','start','end','out'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--train-window',type=int,default=252)
    p.add_argument('--refit-every',type=int,default=20)
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--filter-method',choices=('exact','pf'),default='exact')
    args=p.parse_args(); out=Path(args.out)
    try:
        result=report(args.market,args.calendar,args.start,args.end,market_id=args.market_id,
                      train_window=args.train_window,refit_every=args.refit_every,seed=args.seed,
                      filter_method=args.filter_method)
    except (ValueError,OSError) as exc:
        print(json.dumps({'status':'BLOCKED','reason':str(exc)},ensure_ascii=False),file=sys.stderr)
        return 1
    with out.open('x',encoding='utf-8') as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
    return 0
if __name__=='__main__': raise SystemExit(main())
