"""Fixed-budget local A-D experiment and traceable Miner training-data export."""
from __future__ import annotations
import argparse,json,sys,time,ast,hashlib
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from certalpha import pku_data as data
from certalpha.orchestrator import compile_expression
from certalpha.pku_factor_runtime import FactorSpec
from certalpha.factor_search import search_control as sc,dsl
from certalpha.public_factor_catalog import file_sha

def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding='utf-8')
def jsonl(path,rows):
    with path.open('x',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False,default=str)+'\n')

class Evaluator:
    def __init__(self,panel,member,windows):self.panel=panel;self.member=member;self.windows=windows;self.cache={};self.calls=0;self.hits=0
    def values(self,expr,stage):
        key=(expr,stage)
        if key in self.cache:self.hits+=1;return self.cache[key]
        start,end=self.windows[stage]
        view=self.panel.loc[:end];v=compile_expression(FactorSpec(expr),view)(view)
        if not isinstance(v,pd.DataFrame) or not v.index.equals(view.index) or not v.columns.equals(self.member.columns):raise ValueError('invalid formula output axes')
        v=sc.rank_scores(v.where(self.member.loc[v.index]).loc[start:end]);self.cache[key]=v;self.calls+=1
        return v
    def label(self,stage):
        start,end=self.windows[stage];c=self.panel['close'];return (c.shift(-5)/c-1).loc[start:end]
    def evaluate(self,expr,stage,reference):
        value=self.values(expr,stage);metrics,ic=sc.predictive_metrics(value,self.label(stage))
        refs=[self.values(e,stage) for e in reference];base=sum(refs)/len(refs)
        bm,_=sc.predictive_metrics(base,self.label(stage));enhanced=(base*len(refs)+value)/(len(refs)+1)
        em,_=sc.predictive_metrics(enhanced,self.label(stage));similar=[sc.behavior_similarity(value,r) for r in refs]
        novelty=None if any(v is None for v in similar) else 1-max(similar)
        delta=em['quality']-bm['quality'] if em.get('quality') is not None and bm.get('quality') is not None else None
        rw=sc.reward_authority(metrics,novelty=novelty,delta_quality=delta,complexity=sum(isinstance(n,ast.Call) for n in ast.walk(ast.parse(expr))))
        return {'metrics':metrics,'reward_components':rw.get('components',{}),'reward':rw['reward'],'eligible_for_update':rw['eligible_for_update'],
            'reference_pool_hash':sc.digest(reference),'reference_expressions':reference,'novelty':novelty,'delta_quality':delta,
            'daily_ic':{str(k.date()):float(v) for k,v in ic.items()},'evaluation_stage':stage,'financial_return_claim_allowed':False}

def source_seeds():
    p=ROOT/'external_factor_registry/search_seed_catalog.json';seeds=json.loads(p.read_text(encoding='utf-8'))['seeds']
    seeds=[{**r,'source_file':str(p),'source_file_sha256':file_sha(p)} for r in seeds]
    for i,a in enumerate(dsl.ARMS):
        params={k:list(v)[0] for k,v in a['space'].items()}
        seeds.append({'candidate_id':'local_'+a['name'],'expression':dsl.build(a['name'],params),'family':a['name'],
                      'source_status':'LOCAL_TEMPLATE_HYPOTHESIS','source_file':'certalpha/factor_search/dsl.py','source_file_sha256':file_sha(ROOT/'certalpha/factor_search/dsl.py')})
    for p in sorted((ROOT/'certalpha_runs/workspace').glob('*/report_snapshot.json')):
        d=json.loads(p.read_text(encoding='utf-8'));f=d.get('factor') or {}
        if f.get('data_source')=='csmar' and f.get('expression'):
            seeds.append({'candidate_id':d['runId'],'expression':f['expression'],'family':f.get('family','mined'),
                          'source_status':'MINED_UNCONFIRMED','source_file':str(p),'source_file_sha256':file_sha(p)})
    return seeds

def select_templates(catalog,n=8):
    candidates=[t for t in catalog['templates'] if t['space']];selected=[];calls=set()
    # No performance inputs: cover operator combinations, then fixed ID tie-break.
    while candidates and len(selected)<n:
        def ops(t):return {node.func.id for node in ast.walk(ast.parse(t['template'])) if isinstance(node,ast.Call)}
        t=max(candidates,key=lambda x:(len(ops(x)-calls),-len(x['space']),x['structure_id']))
        selected.append(t);calls|=ops(t);candidates.remove(t)
    return selected

def run_arm(panel,member,windows,templates,config,arm,seed,out):
    out.mkdir();e=Evaluator(panel,member,windows);ctl=sc.Controller(templates,seed,arm,config['proposal_budget'],config['batch_size'],config['lineage_cap'])
    ledger=[];seen=set();pool=list(config['reference_expressions']);full_count=0;started=time.monotonic();behavior=[]
    for batch in range(config['proposal_budget']//config['batch_size']):
        frozen=list(pool);batch_rows=[]
        for offset in range(config['batch_size']):
            step=batch*config['batch_size']+offset;row=ctl.propose(step);row['candidate_id']=f'{seed}:'+row['candidate_id'];row['parent_candidates']=[f'{seed}:'+p for p in row['parent_candidates']]
            row.update(seed=seed,arm=arm,batch=batch,attempt=step,recorded_at=datetime.now(timezone.utc).isoformat(),
                       status='PROPOSED',eligible_for_update=False,reward=None,reference_pool_hash=sc.digest(frozen))
            tic=time.monotonic();identity=row['semantic_identity']['rank_semantic_hash']
            if identity in seen:row['status']='EXACT_OR_ORDER_DUPLICATE'
            else:
                seen.add(identity)
                try:
                    values=e.values(row['expression'],'cheap')
                    duplicate=None
                    if arm in ('C','D'):
                        for cid,other in behavior:
                            sim=sc.behavior_similarity(values,other)
                            if sim is not None and sim>=config['behavior_threshold']:duplicate={'candidate_id':cid,'abs_rank_correlation':sim};break
                    if duplicate:row.update(status='BEHAVIOR_DUPLICATE',behavior_duplicate=duplicate)
                    else:
                        row.update(e.evaluate(row['expression'],'cheap',frozen));row['status']='CHEAP_EVALUATED'
                        behavior.append((row['candidate_id'],values));batch_rows.append(row)
                except Exception as exc:row.update(status='ENGINEERING_REJECTED',error=str(exc),eligible_for_update=False,reward=None)
            row['cheap_seconds']=time.monotonic()-tic;ledger.append(row)
        ranked=sorted([r for r in batch_rows if r['eligible_for_update']],key=lambda r:(-r['reward'],r['candidate_id']))[:config['full_per_batch']]
        for row in ranked:
            tic=time.monotonic();full_count+=1
            try:
                result=e.evaluate(row['expression'],'full',frozen);row['full']=result
                row['status']='FULL_EVALUATED' if result['eligible_for_update'] else 'FULL_INSUFFICIENT'
                # Only held-out-within-development evaluations update local policy.
                update={**row,**result};ctl.observe(update)
            except Exception as exc:row.update(status='FULL_ENGINEERING_REJECTED',full_error=str(exc))
            row['full_seconds']=time.monotonic()-tic
        ctl.end_batch(batch)
        # Reference snapshot changes only between batches, never within one comparison.
        additions=[r for r in ranked if r.get('full',{}).get('eligible_for_update') and r['full']['delta_quality']>0 and r['full']['metrics']['rankic']>0]
        for row in sorted(additions,key=lambda r:-r['full']['reward']):
            if row['expression'] not in pool and len(pool)<config['maximum_reference_pool']:pool.append(row['expression'])
        write(out/'progress.json',{'batch':batch,'attempts':len(ledger),'full_evaluations':full_count})
    observed=[r for r in ledger if r.get('full',{}).get('eligible_for_update')]
    selected=sorted(observed,key=lambda r:(-r['full']['reward'],r['candidate_id']))[:config['final_candidates']]
    jsonl(out/'candidate_ledger.jsonl',ledger);write(out/'policy.json',ctl.snapshot());write(out/'selected.json',selected)
    counts=np.array(list(ctl.counts.values()),float);shares=counts/counts.sum()
    report={'arm':arm,'seed':seed,'attempts':len(ledger),'full_budget_cap':config['full_per_batch']*(config['proposal_budget']//config['batch_size']),
        'full_evaluations':full_count,'status_counts':dict(__import__('collections').Counter(r['status'] for r in ledger)),
        'max_lineage_share':float(shares.max()),'effective_lineages':float(np.exp(-np.sum(shares*np.log(shares)))),
        'expression_evaluations':e.calls,'cache_hits':e.hits,'seconds':time.monotonic()-started,'policy_updates':len(ctl.updates),
        'llm_calls':0,'llm_tokens':0,'llm_cost_claim':'not measured against an API-based baseline',
        'selected_count':len(selected),'independent_evaluation':False,'prediction_only_reward':True}
    write(out/'report.json',report);return report,selected,ledger

def export_training(out,all_rows,templates,binding):
    root_to_template={t['structure_id']:t for t in templates};trajectories=[];sft=[];pairs=[]
    # Split all descendants of a structure together; cannot leak window variants.
    for r in all_rows:
        split='validation' if int(r['structure_id'].split('_')[1],16)%5==0 else 'train'
        t=root_to_template[r['structure_id']]
        task={'instruction':'Generate a legal factor DSL variant within the registered template and parameter space. Do not claim economic validity.',
              'structure_id':r['structure_id'],'template':t['template'],'parameter_space':t['space'],'source_status':[s.get('source_status') for s in t['source_records']],
              'protocol_sha256':binding,'reference_pool_hash':r['reference_pool_hash']}
        record={'split':split,'task':task,'candidate_id':r['candidate_id'],'response':r['expression'],'parameters':r['parameters'],
                'parent_candidates':r['parent_candidates'],'root_seed_ids':r['root_seed_ids'],'status':r['status'],'full':r.get('full'),
                'quality_scope':'adaptive inner development only','generation_method':'local_parameter_search_not_LLM','llm_reflection':None}
        trajectories.append(record)
        f=r.get('full',{})
        if f.get('eligible_for_update') and f['delta_quality']>0 and f['metrics']['rankic']>.01:
            sft.append({'split':split,'messages':[{'role':'user','content':json.dumps(task,ensure_ascii=False)},{'role':'assistant','content':r['expression']}],
                        'candidate_id':r['candidate_id'],'scope':'development-qualified executable target; no reasoning trace'})
    groups={}
    for r in trajectories:
        if r.get('full',{} ) and r['full'].get('eligible_for_update'):
            key=(r['split'],r['task']['structure_id'],r['task']['reference_pool_hash']);groups.setdefault(key,[]).append(r)
    for group in groups.values():
        group=sorted(group,key=lambda r:r['full']['reward']);lo,hi=group[0],group[-1]
        if hi['full']['reward']-lo['full']['reward']>.005:
            pairs.append({'split':hi['split'],'prompt':hi['task'],'chosen':hi['response'],'rejected':lo['response'],'chosen_id':hi['candidate_id'],'rejected_id':lo['candidate_id'],
                          'reward_margin':hi['full']['reward']-lo['full']['reward'],'scope':'development preference only'})
    dest=out/'training_export';dest.mkdir();jsonl(dest/'trajectories.jsonl',trajectories);jsonl(dest/'sft.jsonl',sft);jsonl(dest/'preferences.jsonl',pairs)
    write(dest/'manifest.json',{'trajectories':len(trajectories),'sft_rows':len(sft),'preference_pairs':len(pairs),
        'split_unit':'structure_id and all descendants','miner_llm_trained':False,'independent_test_set_created':False,
        'external_test_required':'unseen structures plus later unexposed market periods',
        'files':{p.name:file_sha(p) for p in dest.glob('*.jsonl')}})

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--protocol',type=Path,default=ROOT/'profiles/pku_certalpha/search_control_local_v1.json');a=p.parse_args()
    config=json.loads(a.protocol.read_text(encoding='utf-8'));out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    catalog=sc.make_catalog(source_seeds());templates=select_templates(catalog,config['structures']);write(out/'seed_gene_catalog.json',catalog);write(out/'selected_templates.json',templates)
    # Registered CSMAR development data only; source heldout start is never reached.
    existing=ROOT/'certalpha_runs/d2_factor_learning_20261030/inputs_v1/00_input_plan.json';stocks=json.loads(existing.read_text(encoding='utf-8'))['stocks'][:config['stocks']]
    raw={k:data.load_panel('train',k).loc[:'2021-03-31',stocks] for k in ('open','high','low','close','volume','amount')}
    member=data.load_panel('train','universe_member').reindex(index=raw['close'].index,columns=stocks).eq(True)&raw['close'].gt(0)
    panel=pd.concat(raw,axis=1);panel.columns.names=['field','code'];calendar=raw['close'].loc['2019-01-02':].index
    windows={name:(str(calendar[bounds[0]].date()),str(calendar[bounds[1]].date())) for name,bounds in config['windows'].items()}
    if not (pd.Timestamp(windows['cheap'][1])<pd.Timestamp(windows['full'][0])<pd.Timestamp(windows['audit'][0])):raise ValueError('invalid chronology')
    sources=['certalpha/factor_search/search_control.py','scripts/run_search_control.py','certalpha/factor_search/tpe.py','certalpha/factor_search/static_checks.py','certalpha/factor_search/canonicalize.py','certalpha/orchestrator.py']
    binding={'registered_at':datetime.now(timezone.utc).isoformat(),'scope':'EXPLORATORY_DEVELOPMENT','config':config,'windows':windows,
        'stocks':stocks,'data_manifest_sha256':data.batch_data_manifest_hash(),'source_seed_snapshot_sha256':file_sha(out/'seed_gene_catalog.json'),
        'code':{r:file_sha(ROOT/r) for r in sources},'no_live_llm_calls':True,'full_evaluation_budget_is_cap':True,
        'prior_exposure':'all periods are development data; audit is not an independent holdout','net_return_reward_enabled':False}
    write(out/'00_registered_run.json',binding);protocol_hash=sc.digest(binding)
    panel.to_parquet(out/'input_panel.parquet');member.to_parquet(out/'eligibility.parquet')
    summaries=[];results=[];all_rows=[]
    for seed in config['seeds']:
        # Rotate arm order by seed to reduce systematic timing bias.
        order=list('ABCD');shift=config['seeds'].index(seed)%4;order=order[shift:]+order[:shift]
        for arm in order:
            report,selected,rows=run_arm(panel,member,windows,templates,config,arm,seed,out/f'{arm}_seed{seed}')
            summaries.append(report);results.append((arm,seed,selected));all_rows.extend(rows)
            print(json.dumps({'arm':arm,'seed':seed,'attempts':report['attempts'],'full':report['full_evaluations'],'seconds':report['seconds']}),flush=True)
    # Controllers are finished before any audit data are evaluated.
    audit=Evaluator(panel,member,windows);audit_rows=[]
    for arm,seed,selected in results:
        for r in selected:
            result=audit.evaluate(r['expression'],'audit',config['reference_expressions'])
            audit_rows.append({'arm':arm,'seed':seed,'candidate_id':r['candidate_id'],'expression':r['expression'],**result})
    jsonl(out/'audit_results.jsonl',audit_rows);export_training(out,all_rows,templates,protocol_hash)
    pd.DataFrame(summaries).to_csv(out/'comparison.csv',index=False)
    aggregate=[]
    for arm in 'ABCD':
        runs=[r for r in summaries if r['arm']==arm];audit_group=[r for r in audit_rows if r['arm']==arm and r['eligible_for_update']]
        aggregate.append({'arm':arm,'runs':len(runs),'attempts':sum(r['attempts'] for r in runs),'full_evaluations':sum(r['full_evaluations'] for r in runs),
            'mean_seconds':float(np.mean([r['seconds'] for r in runs])),'mean_max_lineage_share':float(np.mean([r['max_lineage_share'] for r in runs])),
            'mean_effective_lineages':float(np.mean([r['effective_lineages'] for r in runs])),
            'mean_audit_rankic':float(np.mean([r['metrics']['rankic'] for r in audit_group])) if audit_group else None,
            'audit_candidates':len(audit_group),'audit_positive_increment':sum(r['delta_quality']>0 for r in audit_group)})
    unchanged=all(file_sha(ROOT/r)==sha for r,sha in binding['code'].items())
    report={'status':'COMPLETED' if unchanged else 'CODE_CHANGED','summary':aggregate,'input_bindings':{'panel_sha256':file_sha(out/'input_panel.parquet'),'eligibility_sha256':file_sha(out/'eligibility.parquet')},
        'independent_evaluation':False,'miner_llm_trained':False,'gflownet_implemented':False,'financial_return_claim_allowed':False,
        'fairness':'equal proposal budgets and equal maximum full-evaluation slots; actual full counts reported, not forced equal after rejections',
        'cost_boundary':'CPU wall time measured; no inference-cost saving claim without live LLM comparison',
        'artifacts':{str(f.relative_to(out)):file_sha(f) for f in out.rglob('*') if f.is_file()}}
    write(out/'report.json',report);print(json.dumps({'status':report['status'],'out':str(out),'summary':aggregate}),flush=True)
if __name__=='__main__':main()
