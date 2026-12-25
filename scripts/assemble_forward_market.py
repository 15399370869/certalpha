"""Build a source-bound forward input; no signals, fills, or backdated evidence."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from certalpha.forward_market_inputs import assemble

def main():
    p=argparse.ArgumentParser()
    for name in ['report','roster','csmar','out']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--warmup-sessions',type=int,default=270)
    a=p.parse_args();result=assemble(a.report,a.roster,a.csmar,a.out,warmup=a.warmup_sessions)
    print(json.dumps({k:v for k,v in result.items() if k!='provenance'},ensure_ascii=False))
    return 0 if result['status']=='INPUT_ASSEMBLED' else 2

if __name__=='__main__':raise SystemExit(main())
