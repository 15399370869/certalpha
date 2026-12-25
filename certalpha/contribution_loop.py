"""Exploration-only paired execution and auditable next-proposal feedback."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from .evaluation_protocol import content_hash
from .research_feedback import ResearchFeedback
from .incremental_value import _block_bootstrap_ci
from .trade_journal import validate_journal

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
 with Path(path).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False,default=str)
def allowed(scope):
 from .kb_indexer import _feedback_eligible
 keys=('data_source','data_start','data_end','metric_start','metric_end','universe','protocol_name','protocol_version','protocol_hash','code_version','data_version','phase','holdout_touched','feedback_allowed','exploration_cutoff')
 if not _feedback_eligible(scope,[k for k in keys if k not in scope]) or not(scope['data_start']<=scope['metric_start']<=scope['metric_end']<=scope['data_end']):raise ValueError('Exploration scope not authorized')
def paired_journal_delta(base,aug,expected_dates,block=5,seed=20261103):
 for j in (base,aug):
  validate_journal(j)
  if j.get('complete') is not True or j['dates']!=expected_dates or len(set(j['dates']))!=len(expected_dates):raise ValueError('Incomplete or misaligned journal')
 if not expected_dates:raise ValueError('Empty evaluation')
 required={'protocol_hash','effective_policy','rebalance_days','data_hash','cost_hash','universe_hash','execution_inputs_hash'}
 if any(not required <= set(j['identity']) for j in (base,aug)):raise ValueError('Journal comparison identity incomplete')
 if base['initial_date'] != aug['initial_date']:raise ValueError('Initial valuation date mismatch')
 if base['initial_cash_cents']!=aug['initial_cash_cents']:raise ValueError('Capital mismatch')
 bi={k:v for k,v in base['identity'].items() if k!='factor_hash'};ai={k:v for k,v in aug['identity'].items() if k!='factor_hash'}
 if bi!=ai:raise ValueError('Execution identity mismatch')
 b,a=pd.DataFrame(base['daily']),pd.DataFrame(aug['daily'])
 delta=a.net_return.to_numpy(float)-b.net_return.to_numpy(float)
 if not np.isfinite(delta).all():raise ValueError('Nonfinite net returns')
 ci=_block_bootstrap_ci(pd.Series(delta),block=block,seed=seed)
 capital=base['initial_cash_cents']
 cost=lambda d:float((d.commission_cents+d.stamp_tax_cents).sum()/capital)
 turnover=lambda d:float((d.buy_notional_cents+d.sell_notional_cents).sum()/capital)
 return {'delta_net_utility':float(delta.mean()),'delta_explicit_fee':cost(a)-cost(b),'delta_executed_turnover':turnover(a)-turnover(b),'n_days':len(delta),'ci95':ci,'status':'insufficient' if ci is None else 'computed','verdict':'insufficient_sample' if ci is None else 'positive_exploration_increment' if ci[0]>0 else 'no_confirmed_increment','utility':'mean paired daily net return','cost_scope':'explicit commission+stamp tax; spread/slippage embedded in fills, not reported as total fee','baseline_journal_hash':base['sha256'],'augmented_journal_hash':aug['sha256'],'independent_evidence':False}

def run_loop(directory,*,panel,baseline_scores,candidate_scores,pool,candidate,scope,actions,registry_path,execution,agent=None):
 """One frozen pair and one bounded next proposal; never promote or update pool."""
 allowed(scope)
 if any(not all(k in f for k in ('factor_id','expression','params','weight','version')) for f in pool):raise ValueError('Explicit pool formula/params/weight/version required')
 if not pool or candidate['factor_id'] in {f['factor_id'] for f in pool}:raise ValueError('Invalid pool/candidate identity')
 for f in [*pool,candidate]:
  if not f.get('expression') or f.get('direction') not in (-1,1):raise ValueError('Missing formula/direction')
 for s in (baseline_scores,candidate_scores):
  if not s.index.equals(panel.index) or not s.columns.equals(panel['close'].columns) or s.index.has_duplicates or s.columns.has_duplicates:raise ValueError('Score axes mismatch')
 if not panel.index.is_monotonic_increasing:raise ValueError('Nonmonotonic dates')
 dates=[str(x.date()) for x in panel.index[1:]]
 if dates[0]!=scope['metric_start'] or dates[-1]!=scope['metric_end']:raise ValueError('Metric scope mismatch')
 d=Path(directory);d.mkdir(parents=True,exist_ok=False)
 pool_state={'factors':pool,'status':'exploration_baseline','pool_hash':content_hash(pool),'automatic_acceptance':False}
 write(d/'pool.json',pool_state);write(d/'candidate.json',candidate);write(d/'scope.json',scope)
 panel.to_parquet(d/'panel.parquet');baseline_scores.to_parquet(d/'baseline_scores.parquet');candidate_scores.to_parquet(d/'candidate_scores.parquet')
 write(d/'actions.json',actions);write(d/'registry.json',json.loads(Path(registry_path).read_text(encoding='utf8')))
 # Freeze before any outcome: equal allocation to incumbent aggregate and candidate.
 augmented=(baseline_scores+candidate_scores)/2
 augmented.to_parquet(d/'augmented_scores.parquet')
 code_root=Path(__file__).parent
 code_hashes={str(p.relative_to(code_root)):sha(p) for p in code_root.rglob('*.py')}
 frozen={p.name:sha(p) for p in d.iterdir() if p.is_file()}
 contract={'schema':'contribution-loop/v1','files':frozen,'code_files':code_hashes,'pool_hash':pool_state['pool_hash'],'scope':scope,'execution':execution,'combination':'0.5 incumbent aggregate + 0.5 candidate; no optimization','utility':'mean paired daily net return','bootstrap':{'block':max(5,execution['rebalance_days']),'seed':20261103,'draws':2000},'risk_metric':'max_drawdown','generation_budget':1,'formal_promotion':False}
 contract['sha256']=content_hash(contract);write(d/'contract.json',contract)
 def verify():
  if any(sha(d/n)!=h for n,h in frozen.items()) or any(sha(code_root/n)!=h for n,h in code_hashes.items()):raise ValueError('Frozen inputs/code drift')
  actual=json.loads((d/'contract.json').read_text(encoding='utf8'));assert actual==contract
 from .portfolio_execution import run_portfolio_execution
 try:
  verify();results=[]
  for name,scores in [('baseline',baseline_scores),('augmented',augmented)]:
   result=run_portfolio_execution(scores,panel,corporate_actions=actions,protocol_registry_path=str(d/'registry.json'),**execution)
   write(d/(name+'_execution.json'),result);results.append(result)
  verify()
  value=paired_journal_delta(results[0]['trade_journal'],results[1]['trade_journal'],dates,block=contract['bootstrap']['block'])
  write(d/'increment.json',value)
  from .research_campaign import paired_navigation, cost_sensitivity
  guidance=paired_navigation(baseline_scores.iloc[:-1],candidate_scores.iloc[:-1],value,pool_state['pool_hash'],scope)
  guidance.update(cost_sensitivity(*(r['trade_journal'] for r in results)))
  if guidance.get("weakest_fee_stress",0)<0:
   guidance["action"]="优先核查最弱分段的成本和换手，保留原组合"
  write(d/'paired_navigation.json',guidance)
  from .decision_feedback import paired_feedback
  fb=paired_feedback(candidate['factor_id'],expression=candidate['expression'],baseline=results[0]['trade_journal'],augmented=results[1]['trade_journal'],scope=scope,pool=pool,block=contract['bootstrap']['block'],seed=contract['bootstrap']['seed'],risk_metric=contract['risk_metric'])
  fb.evidence_ids[0]=contract['sha256']
  payload=fb.prompt_record();write(d/'feedback.json',payload)
  status={'evaluation':value['status'],'generation':'not_requested','candidate_accepted':False}
  if agent is not None:
   agent.research_feedback=[fb];agent.pool_context=pool_state
   from .generation_guard import bind_snapshot, verify_contract, check_candidate
   agent.generation_contract=bind_snapshot(panel, 'csmar')
   # v1 loop still owns a one-call budget; revisions need a separate activity.
   agent.generation_max_revisions=0
   write(d/'generation_contract.json',agent.generation_contract)
   from .pool_state_card import build_pool_state, snapshot_capabilities
   from .research_navigation import NavigationSession
   asof=scope['data_end']
   budgets={k:dict(limit=v,used=0,reserved=0,evidence_id=contract['sha256']) for k,v in [('calls',1),('candidates',1),('evaluations',0)]}
   observation=dict(fb.prompt_record(),kind='paired_increment',pool_hash=pool_state['pool_hash'],
       label_available=scope["label_available"],paired_navigation=guidance,n_days=value['n_days'],cost_policy=execution)
   card=build_pool_state(pool_state,scope=scope,asof=asof,
       capabilities=snapshot_capabilities(agent.generation_contract,asof),budget=budgets,observations=[observation],candidates=[candidate])
   write(d/'navigation_card.json',card)
   def navigation_event(event):
    import os
    with (d/'navigation_events.jsonl').open('a',encoding='utf8') as stream:
     stream.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
   agent.navigation=NavigationSession(card,event_sink=navigation_event)
   write(d/'navigation_plans.json',agent.navigation.plans)
   agent.generation_event_sink=lambda event,index,payload:write(d/f'generation_{index}_{event}.json',payload)
   verify_contract(agent.generation_contract,panel)
   try:
    from .llm_adapter import HypothesisAgent
    if not isinstance(agent,HypothesisAgent):
     # Opaque adapters get one invocation reservation; they must not hide retries.
     agent.navigation.begin_candidate('custom_proposal_adapter')
     agent.navigation.reserve('calls','custom_proposal_adapter_invocation')
    proposal=agent.propose([],seq=1,query='根据当前因子池与条件性净增量反馈提出下一个A股探索候选；不足样本不能视为已确认增量',prior_candidates=[candidate],data_source='csmar')
    verify_contract(agent.generation_contract,panel)
    report=check_candidate(proposal,agent.generation_contract)
    write(d/'next_candidate_guard.json',report)
    if report['status']!='GENERATION_CHECK_PASSED':raise ValueError('Candidate must pass the bound field/direction guard')
    proposal.params['navigation_binding']=agent.navigation.validate_proposal(proposal.expression,proposal.params)
    from dataclasses import asdict
    from .paper_trading import signal
    output=signal(panel,[{'expression':proposal.expression,'weight':1}])
    if not np.isfinite(output.to_numpy(dtype=float)).any():raise ValueError('Candidate has no finite output')
    write(d/'next_candidate.json',{'parent_candidate_id':candidate['factor_id'],'feedback_evidence':contract['sha256'],'pool_hash':pool_state['pool_hash'],'navigation_card_hash':card['card_hash'],'spec':asdict(proposal),'status':'EXPLORATORY_UNEVALUATED'})
    status['generation']='generated_and_formula_checked'
   except Exception as e:
    status.update(generation='failed',error_type=type(e).__name__)
    write(d/'generation_failure.json',{'error_type':type(e).__name__,'message':'See local sanitized provider diagnostics; no template substituted'})
   write(d/'navigation_budget_final.json',agent.navigation.budget)
  verify();write(d/'status.json',status);return status
 except Exception as e:
  write(d/'failure.json',{'stage':'execution_or_comparison','error_type':type(e).__name__,'reason':str(e)[:500]});raise
