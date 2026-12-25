"""Inventory metadata, then freeze a hypothesis-first prospective research batch."""
import argparse
from datetime import datetime,timedelta,timezone
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from certalpha.evaluation_protocol import content_hash,get_protocol
from certalpha.knowledge_model import expression_node_inventory
from certalpha.forward_campaign import freeze,_write_new,status
from certalpha.research_intake import validate_roster
OUT=ROOT/'certalpha_runs/prospective_research_20261023'

def now(): return datetime.now(timezone.utc).isoformat()
def save(name,body):
    obj={**body,'sha256':content_hash(body)}
    _write_new(OUT/name,obj,readonly=True)
    return obj

def inventory():
    OUT.mkdir(exist_ok=False)
    entries=[]
    for p in sorted((ROOT/'data').glob('*/provenance.json')):
        raw=p.read_bytes(); doc=json.loads(raw.decode('utf-8-sig'))
        entries.append(dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(raw).hexdigest(),
            date_range=doc.get('date_range'),data_source=doc.get('source_provider'),
            eligibility='NOT_PROVEN_UNEXPOSED',reason='metadata inventory is not a complete access audit'))
    save('exposure_inventory.json',dict(registered_at_utc=now(),entries=entries,
        independently_eligible_historical_intervals=[],
        data_values_read=False,physical_data_access_isolation=False,
        historical_rule='existing datasets remain development or exposure-unknown; never relabel as fresh holdout'))
    start=datetime.now(timezone(timedelta(hours=8))).date()+timedelta(days=1)
    while start.weekday()>4: start+=timedelta(days=1)
    save('forward_plan.json',dict(registered_at_utc=now(),start_date=str(start),
        end_date=str(start+timedelta(days=365)),candidate_budget=3,
        status='FROZEN_PLAN_PENDING_CANDIDATE_ADMISSION',calendar='actual exchange sessions required; weekdays are not calendar certification',
        historical_independent_evaluation_allowed=False))

def batch():
    plan=json.loads((OUT/'forward_plan.json').read_text())
    specs=[
        ('reversal5','Short-term liquidity pressure may reverse after temporary order imbalance.',
         'Lower past five-session returns predict higher next-five-session returns.',
         'close/delay(close,5)-1',-1,['Persistent fundamental repricing','Costs consume reversal returns']),
        ('momentum20','Gradual information incorporation may produce medium-horizon continuation.',
         'Higher past twenty-session returns predict higher next-five-session returns.',
         'close/delay(close,20)-1',1,['Abrupt regime reversal','Crowded trend unwinding']),
        ('lowvol20','Lottery preference or constrained demand may overprice volatile securities.',
         'Lower twenty-session return volatility predicts higher next-five-session returns.',
         'ts_std(close/delay(close,1)-1,20)',-1,['Industry exposure explains the spread','High-volatility risk-on regimes'])]
    candidates=[]
    for ident,mechanism,prediction,expression,direction,failures in specs:
        hypothesis=save(f'hypotheses/{ident}.json',dict(registered_at_utc=now(),mechanism=mechanism,
            prediction=prediction,observables=['CSMAR adjusted close'],failure_conditions=failures,
            scope='A-share daily PIT universe; five-session prospective evaluation',
            claim_type='AI_HYPOTHESIS',paper_support='NOT_VERIFIED',human_review_status='PENDING'))
        claim=dict(claim_id=ident,claim_text=mechanism+' '+prediction,claim_type='AI_HYPOTHESIS',
            claim_role='ECONOMIC_MECHANISM',paper_id='',pdf_sha256='',page_number=None,section='',
            quote='',quote_offsets=[],retrieval_score=0.0,entailment_label='NOT_APPLICABLE',human_review_status='PENDING')
        attributions=[dict(node_key=n['node_key'],node_text=n['node_text'],claim_type='AI_HYPOTHESIS',
            claim_ids=[ident],rationale='This field/operator/window is a proposed implementation choice, not a verified paper statement.',
            requires_revalidation=True) for n in expression_node_inventory(expression)]
        candidates.append(dict(candidate_id=ident,expression=expression,direction=direction,
            hypothesis_path=str(OUT/f'hypotheses/{ident}.json'),hypothesis_sha256=hypothesis['sha256'],
            compiled_at_utc=now(),implementation_type='AI 自主假设',evidence_level='E1',
            knowledge_model=dict(schema='certalpha-knowledge-provenance-v1',claims=[claim],expression_attributions=attributions)))
    proto=get_protocol('portfolio_execution@6.0.0')
    roster=dict(campaign_id='hypothesis_first_20261023',research_intake_version=1,
        candidate_ids=[c['candidate_id'] for c in candidates],candidates=candidates,universe='all',
        protocol_ref='portfolio_execution@6.0.0',protocol_hash=content_hash(proto),
        cost_hash=content_hash(proto['cost_model']),label=proto['label'],
        acceptance=dict(minimum_signal_sessions=120,candidate_count=3,
            primary='mean daily rank IC with frozen direction',secondary='executed net strategy return',
            family_error_rate=0.05,multiplicity='Holm adjustment across all three candidates',
            uncertainty='moving-block bootstrap, block length 10 sessions, 10000 replicates, seed 20261023',
            pass_rule='adjusted primary p < 0.05 and signed mean IC > 0 and net return > 0; all execution and PIT evidence must be complete',
            missing_or_failed='retain in roster; insufficient observations or failed execution cannot pass',
            early_stopping=False,final_evaluation='after end date and last label maturity; no significance-based repeated testing',
            independent_audit_required=True,power_analysis_status='NOT_ESTABLISHED'))
    validate_roster(roster)
    save('roster.json',roster)
    _write_new(OUT/'portfolio_protocol_snapshot.json',proto,readonly=True)
    contract=freeze(OUT/'forward',OUT/'roster.json',start_date=plan['start_date'],end_date=plan['end_date'])
    _write_new(OUT/'registration_result.json',dict(contract_sha256=contract['sha256'],status=status(OUT/'forward'),
        admission='EXPLORATORY_PROSPECTIVE_ONLY',paper_verified_candidates=0,formal_confirmation_eligible=False))
    print(json.dumps(dict(start=plan['start_date'],end=plan['end_date'],candidates=len(candidates),contract_sha256=contract['sha256'])))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('action',choices=['inventory','batch']); a=ap.parse_args()
    {'inventory':inventory,'batch':batch}[a.action]()
