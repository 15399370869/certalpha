"""Register the versioned CSMAR worker or capture today's frozen signals."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from certalpha.forward_worker import register_worker, run_daily, evaluate_mature_window

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['register','daily','evaluate'])
    p.add_argument('--directory',required=True)
    args=p.parse_args()
    result={'register':register_worker,'daily':run_daily,'evaluate':evaluate_mature_window}[args.action](args.directory)
    print(json.dumps({k:v for k,v in result.items() if k!='code_inventory'},ensure_ascii=False,indent=2))
