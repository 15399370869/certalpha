"""JSON CLI for D2 shadow service. No scheduled task or network implicit actions."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from certalpha.online_shadow import ShadowService,fit_stock

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',required=True,type=Path)
    p.add_argument('--action',required=True,choices=['freeze','fit-stock','daily','propose','outcome','train-candidate','score','batch','compare','release','status','backup'])
    p.add_argument('--input',type=Path)
    a=p.parse_args();s=ShadowService(a.db);s.verify()
    v=json.loads(a.input.read_text(encoding='utf-8')) if a.input else {}
    if a.action=='freeze':result=s.freeze(v['id'],v['config'])
    elif a.action=='fit-stock':
        model=fit_stock(pd.read_parquet(v['close_parquet']),v['cutoff'])
        result={'model_id':v['model_id'],'sha256':s.register_model(v['model_id'],model),'model':model}
    elif a.action=='daily':result=s.daily(v['contract_id'],v['model_id'],pd.read_parquet(v['close_parquet']),available_at=v['available_at'])
    elif a.action=='propose':result=s.propose(v['contract_id'],v['candidate'])
    elif a.action=='outcome':result=s.outcome(v['contract_id'],v['candidate_id'],v['record'])
    elif a.action=='train-candidate':result=s.train_candidate(v['contract_id'],v['model_id'])
    elif a.action=='score':result=s.score(v['contract_id'],v['candidate_id'],v['model_id'])
    elif a.action=='batch':result=s.freeze_batch(v['contract_id'],v['batch_id'],v['model_id'],v['candidate_ids'],v['budget'])
    elif a.action=='compare':result=s.evaluate_batches(v['contract_id'],v['model_id'])
    elif a.action=='release':result=s.release(v['contract_id'],v['model_id'],action=v['release_action'],reviewer=v['reviewer'])
    elif a.action=='backup':result=s.backup(v['destination'])
    else:result=s.status()
    print(json.dumps(result,ensure_ascii=True,indent=2))

if __name__=='__main__':main()
