"""Real development-data smoke and test logs, never prospective performance."""
import argparse,json,hashlib,sys,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from certalpha.online_shadow import ShadowService,fit_stock,now,digest
from certalpha.factor_search.candidate import similarity_cluster_for

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    root=Path(__file__).resolve().parents[1];out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    source=root/'data/pku_csmar_after_close_dev_v6/panel_train/close.parquet'
    panel=pd.read_parquet(source).iloc[:180,:30]
    panel.to_parquet(out/'development_close.parquet')
    s=ShadowService(out/'shadow.sqlite3')
    config={'scope':'SHADOW_ONLY','daily_market_assumption':'AKSHARE_DAILY_AVAILABLE','outcome_horizon_sessions':20,
            'calendar_status':'DEMO_UNVERIFIED',
            'minimum_training_candidates':100,'outcome_thresholds':{'rankic_min':.01,'worst_block_ic_min':0.,'turnover_max':1.},
            'comparison_rule':'exactly 20 disjoint evaluation batches; equal budgets; lower 95% bootstrap bound >0 versus both random and complexity',
            'assumption_boundary':'Daily prices assumed obtainable; tradability and corporate actions not assumed certified'}
    contract=s.freeze('d2_shadow_v1',config)
    model=fit_stock(panel,str(panel.index[159].date()));s.register_model('ridge_shadow_v1',model)
    s.release('d2_shadow_v1','ridge_shadow_v1',action='SHADOW_START',reviewer='engineering smoke')
    for n in range(161,181):s.daily('d2_shadow_v1','ridge_shadow_v1',panel.iloc[:n],available_at=now(),source='CSMAR_DEVELOPMENT_REPLAY')
    # Proposal is registered now for an explicitly provisional future calendar.
    expr='rank(ts_delta(close,5))'
    sessions=list(pd.bdate_range(pd.Timestamp.now().normalize()+pd.Timedelta(days=4),periods=20).strftime('%Y-%m-%d'))
    proposal={'candidate_id':'example_momentum','expression':expr,'similarity_cluster':similarity_cluster_for(expr),
              'parent_candidates':[],'generation_method':'MANUAL','economic_hypothesis_id':'UNVERIFIED_EXAMPLE', 'evaluation_sessions':sessions}
    s.propose('d2_shadow_v1',proposal)
    pending=s.train_candidate('d2_shadow_v1','candidate_pending_v1')
    restore=s.backup(out/'restored_backup.sqlite3')
    tests=subprocess.run([sys.executable,'-m','pytest','tests/online_shadow/test_online_shadow.py','-q','--tb=short'],cwd=root,capture_output=True,text=True,timeout=180)
    (out/'tests.log').write_text(tests.stdout+'\n'+tests.stderr,encoding='utf-8')
    report={'status':s.status(),'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'sample_rule':'first 180 dates and first 30 stored securities, no performance-based selection',
            'train_last_day':model['training_cutoff'],'prediction_days':20,'training_rows':model['training_rows'],
            'candidate_training':pending,'backup_restore':restore,'test_returncode':tests.returncode,
            'independent_evaluation':False,'profitability_evaluated':False,'daily_akshare_connectivity_tested':False,
            'known_limits':['example candidate uses provisional weekdays, not verified exchange calendar; do not mature its label until a new verified-calendar contract is registered',
                            'candidate features are syntax-only baseline; hypothesis entailment and economic validation remain external gates',
                            'stock inference not yet wired into web UI or portfolio execution; no trading orders emitted'],
            'files':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir() if f.is_file()}}
    for name,value in [('report.json',report),('model.json',model),('contract.json',contract),('propose_example.json',{'contract_id':'d2_shadow_v1','candidate':proposal})]:
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))
    if tests.returncode:raise SystemExit(tests.returncode)

if __name__=='__main__':main()
