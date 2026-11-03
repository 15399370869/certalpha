"""Prepare and run a fixed development matrix; preserve every method, seed and pool."""
from __future__ import annotations
import argparse,json,sys,time,hashlib
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from certalpha.public_factor_catalog import file_sha,json_sha
from certalpha.public_factor_dataset import PublicFactorDataset
from certalpha import d2_factor_learning as learn

def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def stamp():return datetime.now(timezone.utc).isoformat()

def prepare(args):
    from certalpha import pku_data as data
    from certalpha.orchestrator import compile_expression
    from certalpha.pku_factor_runtime import FactorSpec
    from certalpha.public_factor_catalog import canonical_expression
    ds=PublicFactorDataset(args.inputs);out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    eligible=ds._read(ds.manifest['eligibility']);dates=eligible.loc[args.start:].index[:args.sessions+5]
    if len(dates)!=args.sessions+5:raise ValueError('not enough authorized development dates')
    # Freeze the base roster using FIRST decision-day membership only, not survival.
    roster=sorted(eligible.columns[eligible.loc[dates[0]].eq(True)])
    chosen=np.random.default_rng(4101).choice(roster,size=min(args.stocks,len(roster)),replace=False).tolist();chosen.sort()
    reports=[];mined=[];seen=set()
    for p in sorted((ROOT/'certalpha_runs/workspace').glob('*/report_snapshot.json')):
        d=json.loads(p.read_text(encoding='utf-8'));f=d.get('factor') or {}
        expression=f.get('expression');src=f.get('data_source')
        reports.append({'path':str(p),'sha256':file_sha(p),'run_id':d.get('runId'),'expression':expression,
            'research_verdict':d.get('research_verdict'),'execution_state':d.get('execution_state'),
            'data_context':d.get('data'),'protocol_hash':d.get('protocol_hash'),
            'training_label_eligible':False,'reason':'historical outcomes are not folded training labels'})
        if src!='csmar' or not expression:continue
        key=canonical_expression(expression)
        if key in seen:continue
        seen.add(key);mined.append({'feature_id':'mined_'+hashlib.sha256(key.encode()).hexdigest()[:16],
            'expression':expression,'source_report':str(p),'sha256':file_sha(p),'prior_verdict':d.get('research_verdict')})
    plan={'created_at':stamp(),'scope':'EXPLORATORY_DEVELOPMENT','independent_evaluation':False,
        'source_manifest_sha256':ds.manifest['manifest_sha256'],'date_range':[str(dates[0].date()),str(dates[-1].date())],
        'sample_sessions':args.sessions,'stocks':chosen,'roster_rule':'seed 4101 sample of first-day members; daily eligibility retained',
        'public_feature_count':len(ds.entries),'mined_candidates':mined,'code_sha256':learn.model_digest(),
        'label':'rank(close(t+5)/close(t)-1) in each registered random subpool',
        'portfolio_proxy':'signal t close; idealized next-open to following-open, daily Top20; 20 bps per traded notional; no execution admission',
        'historical_selection_exposure':'all mined formulas already viewed development data; chronological diagnostics are NOT independent OOS'}
    write(out/'00_input_plan.json',plan);write(out/'historical_failure_sources.json',reports)
    em=eligible.loc[dates,chosen].to_numpy(bool)
    # Raw prepared data are verified through the registered CSMAR adapter.
    raw={k:data.load_panel('train',k).loc[:dates[-1],chosen] for k in ('open','high','low','close','volume','amount')}
    close=raw['close'].loc[dates];opening=raw['open'].loc[dates]
    y=close.shift(-5)/close-1;returns=opening.shift(-2)/opening.shift(-1)-1
    features=[];entries=[];exclusions=[];t=time.monotonic()
    for i,(name,e) in enumerate(ds.entries.items()):
        path=(ds.root/e['path']).resolve()
        if not path.is_relative_to(ds.root) or file_sha(path)!=e['sha256']:raise ValueError('factor hash/path changed: '+name)
        frame=pd.read_parquet(path,columns=chosen)
        if not frame.index.equals(eligible.index):raise ValueError('feature dates mismatch')
        values=frame.loc[dates].to_numpy(np.float32);features.append(values);entries.append(e)
        if i%40==0:print(f'[load] {i+1}/{len(ds.entries)} {time.monotonic()-t:.1f}s',flush=True)
    panel=pd.concat(raw,axis=1);panel.columns.names=['field','code']
    for e in mined:
        try:
            fn=compile_expression(FactorSpec(e['expression']),panel);v=fn(panel)
            if not isinstance(v,pd.DataFrame) or not v.index.equals(panel.index) or not v.columns.equals(close.columns):raise ValueError('mined axes mismatch')
            # Prefix probe on the full formula, including nested cross-sectional transforms.
            cut=panel.index[len(panel)//2];short=panel.loc[:cut];probe=compile_expression(FactorSpec(e['expression']),short)(short)
            pd.testing.assert_frame_equal(v.loc[:cut],probe,check_exact=False,atol=1e-7,rtol=1e-6)
            features.append(v.loc[dates].to_numpy(np.float32));entries.append(e)
        except Exception as exc:exclusions.append({**e,'status':'ENGINEERING_REJECTED','reason':str(exc),'reward_update':False})
    cube=np.stack(features,axis=-1)[:args.sessions];cube[~em[:args.sessions]]=np.nan
    # States depend only on data through signal close. No future realized return.
    mr=close.pct_change(fill_method=None).where(eligible.loc[dates,chosen]).mean(axis=1)
    states=np.stack([mr.rolling(20,min_periods=5).mean()*100,mr.rolling(20,min_periods=5).std()*100,
                     (close.pct_change(20,fill_method=None)>0).where(eligible.loc[dates,chosen]).mean(axis=1),
                     em.mean(axis=1)],axis=1)
    states=np.nan_to_num(states).astype(np.float32)
    np.savez_compressed(out/'panels.npz',x=cube,y=y.to_numpy(np.float32)[:args.sessions],returns=returns.to_numpy(np.float32)[:args.sessions],
        eligible=em[:args.sessions],states=states[:args.sessions],dates=dates[:args.sessions].strftime('%Y-%m-%d').to_numpy(dtype='U10'),stocks=np.array(chosen,dtype='U16'))
    feature_contract={'feature_ids':[e['feature_id'] for e in entries],'public_manifest':ds.manifest['manifest_sha256'],
        'mined_expressions':[e.get('expression') for e in entries[len(ds.entries):]],'transform':'per-pool daily rank*2-1; zero fill then train-only scaling'}
    manifest={'schema':'d2-factor-learning-inputs/v1','status':'READY_DEVELOPMENT','scope':'EXPLORATORY_DEVELOPMENT',
        'feature_contract':feature_contract,'feature_contract_sha256':json_sha(feature_contract),'features':entries,
        'public_count':len(ds.entries),'mined_count':len(entries)-len(ds.entries),'exclusions':exclusions,
        'panel_sha256':file_sha(out/'panels.npz'),'plan_sha256':file_sha(out/'00_input_plan.json'),
        'source_manifest':str(ds.root/'feature_manifest.json'),'source_manifest_file_sha256':file_sha(ds.root/'feature_manifest.json'),
        'raw_data_manifest_sha256':data.batch_data_manifest_hash(),'historical_reports_sha256':file_sha(out/'historical_failure_sources.json')}
    write(out/'manifest.json',manifest);print(json.dumps({'ready':str(out),'features':len(entries),'mined_rejected':len(exclusions)}),flush=True)

def load_pack(path):
    m=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    if m['status']!='READY_DEVELOPMENT' or file_sha(path/'panels.npz')!=m['panel_sha256'] or file_sha(path/'00_input_plan.json')!=m['plan_sha256']:raise ValueError('input package changed')
    if json_sha(m['feature_contract'])!=m['feature_contract_sha256']:raise ValueError('feature contract changed')
    return m,np.load(path/'panels.npz',allow_pickle=False)

def run(args):
    manifest,pack=load_pack(args.inputs);out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    config=json.loads(args.protocol.read_text(encoding='utf-8'))
    n=len(pack['dates']);initial=config['initial_train_sessions'];gap=config['horizon']+config['embargo'];test_len=config['outer_sessions']
    if initial+config['folds']*test_len>n:raise ValueError('insufficient experiment sessions')
    binding={'created_at':stamp(),'config':config,'input_manifest_sha256':file_sha(args.inputs/'manifest.json'),
        'code_sha256':learn.model_digest(),'runner_sha256':file_sha(Path(__file__)),'methods':list(learn.METHODS),'independent_evaluation':False,
        'scope':'EXPLORATORY_DEVELOPMENT','no_outer_winner_promotion':True,'label_maturity_gap':gap,'planned_fits':len(config['seeds'])*len(config['pool_seeds'])*config['folds']}
    write(out/'00_registered_run.json',binding)
    summaries=[];errors=[];failure_records=[];fold_records=[]
    for pool_seed in config['pool_seeds']:
        columns=np.sort(np.random.default_rng(pool_seed).choice(len(pack['stocks']),size=min(config['pool_size'],len(pack['stocks'])),replace=False))
        x=pack['x'][:,columns].copy();eligible=pack['eligible'][:,columns];y=learn.rank_panel(pack['y'][:,columns]);returns=pack['returns'][:,columns]
        for j in range(x.shape[-1]):x[:,:,j]=learn.rank_panel(x[:,:,j])
        for seed in config['seeds']:
            for fold in range(config['folds']):
                start=initial+fold*test_len;end=start+test_len;stop=start-gap
                ident=f'p{pool_seed}_s{seed}_f{fold}';folder=out/ident;folder.mkdir()
                record={'id':ident,'pool_seed':pool_seed,'seed':seed,'fold':fold,'train_end':str(pack['dates'][stop-1]),
                        'max_train_label_date':str(pack['dates'][stop-1+config['horizon']]),'outer_start':str(pack['dates'][start]),'outer_end':str(pack['dates'][end-1]),
                        'stocks':pack['stocks'][columns].tolist(),'feature_contract_sha256':manifest['feature_contract_sha256']}
                write(folder/'fold_contract.json',record)
                try:
                    bundle=learn.fit_fold(x,y,returns,eligible,pack['states'],stop,manifest['public_count'],seed,config)
                    bundle.update(record,feature_ids=manifest['feature_contract']['feature_ids'],code_sha256=learn.model_digest(),created_at=stamp(),scope='DEVELOPMENT_SHADOW_ONLY',production_use_allowed=False)
                    write(folder/'model.json',bundle)
                    predictions,decisions=learn.predict_fold(bundle,x[start:end],eligible[start:end],pack['states'][start:end])
                    write(folder/'decisions.json',decisions)
                    for name,scores in predictions.items():
                        m,ic,p=learn.metrics(scores,y[start:end],returns[start:end],top_k=config['top_k'],cost_bps=config['cost_bps'])
                        summaries.append({**{k:record[k] for k in ('id','pool_seed','seed','fold')},'method':name,**m})
                        pd.DataFrame(scores,index=pack['dates'][start:end],columns=pack['stocks'][columns]).to_parquet(folder/(name+'_predictions.parquet'))
                        pd.DataFrame({'date':pack['dates'][start:end],'rankic':ic,'diagnostic_gross':p['gross'],'diagnostic_net':p['net'],'two_way_turnover':p['turnover']}).to_csv(folder/(name+'_daily.csv'),index=False)
                        np.save(folder/(name+'_target_weights.npy'),p['weights'],allow_pickle=False)
                    for item in bundle['experts']['failure_memory']:failure_records.append({**record,**item,'feature_id':manifest['feature_contract']['feature_ids'][item['feature_index']]})
                    fold_records.append(record);print('[completed] '+ident,flush=True)
                except Exception as exc:
                    errors.append({**record,'error':str(exc),'status':'ENGINEERING_REJECTED','reward_update':False});write(folder/'failure.json',errors[-1]);print('[failed] '+ident+' '+str(exc),flush=True)
                pd.DataFrame(summaries).to_csv(out/'comparison.csv',index=False)
    if not summaries:raise ValueError('all training jobs failed; see failure receipts')
    table=pd.DataFrame(summaries);agg=[]
    for name,g in table.groupby('method'):
        agg.append({'method':name,'completed_cells':len(g),'mean_rankic':float(g.rankic.mean()),'worst_rankic':float(g.rankic.min()),
                    'nonpositive_rankic_fraction':float((g.rankic<=0).mean()),'mean_icir':float(g.icir.mean()),
                    'mean_diagnostic_net_sharpe':None if g.diagnostic_net_sharpe.isna().all() else float(g.diagnostic_net_sharpe.mean()),
                    'missing_sharpe_cells':int(g.diagnostic_net_sharpe.isna().sum())})
    write(out/'failure_memory.json',failure_records);write(out/'errors.json',errors)
    report={'status':'COMPLETED_DEVELOPMENT_MATRIX' if not errors else 'COMPLETED_WITH_FAILURES','created_at':stamp(),
        'public_features':manifest['public_count'],'mined_features':manifest['mined_count'],'summary':agg,'failed_jobs':len(errors),
        'independent_evaluation':False,'production_use_allowed':False,'tradable_sharpe_proven':False,
        'boundaries':['Historical formula selection has seen development data','Random subsets are stress tests, not unseen-asset certification',
                      'Sharpe uses idealized daily baskets and frozen friction; not execution ledger','RL is contextual expert selection, not live trading control',
                      'Previous prescreen verdicts were not imported as time-safe labels','No automatic winner selection or online promotion'],
        'artifacts':{str(p.relative_to(out)):file_sha(p) for p in out.rglob('*') if p.is_file()}}
    write(out/'report.json',report);print(json.dumps({'status':report['status'],'out':str(out),'failed_jobs':len(errors)}),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','run']);ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--protocol',type=Path,default=ROOT/'profiles/pku_certalpha/d2_factor_learning_v1.json');ap.add_argument('--start',default='2019-01-02');ap.add_argument('--sessions',type=int,default=441);ap.add_argument('--stocks',type=int,default=240)
    args=ap.parse_args();prepare(args) if args.action=='prepare' else run(args)
if __name__=='__main__':main()
