"""Aggregate bounded evidence; re-reading a report is not rerunning its audit."""
from pathlib import Path
import hashlib,json,csv
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'certalpha_runs/index_scope_acceptance_20261103_v3'
def load(rel):return json.loads((ROOT/rel).read_text(encoding='utf8'))
def bound(rel):
 p=ROOT/rel
 return {'path':rel,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
def main():
 entries=[]
 def add(key,status,scope,checks,limits,paths,mode='existing_evidence_readback'):
  entries.append({'evidence_id':key,'status':status,'accepted_scope':scope,'actual_checks':checks,'outside_acceptance':limits,'validation_mode':mode,'sources':[bound(p) for p in paths]})
 state='certalpha_runs/state_rights_finance_closure_20261103_v1/'
 hist='certalpha_runs/historical_source_adjudication_20261103_v1/'
 full='certalpha_runs/full_data_certification_20261103_v1/'
 denominator=load(state+'historical_denominator.json')
 add('history_shsz_2015_20260911','PASS_SCOPED',{'markets':'Shanghai/Shenzhen A; Beijing excluded','start':'2015-01-01','end':'2026-09-11','expected_stock_days':denominator['reviewed_expected_stock_days'],'calendar_sessions':denominator['calendar_sessions']},
  {'unexplained_missing':denominator['reviewed_unexplained_missing_days'],'observed_outside_intervals':denominator['observed_shsz_rows_outside_master_intervals'],'resset_subset_codes':334,'resset_subset_unexplained':denominator['resset_unexplained_after_event_review']},
  ['complex relisting intervals','independently certified exchange calendars','Beijing historical denominator','post 2026-09-11 all-market history'],[state+'historical_denominator.json',state+'finance_denominator_source_manifest.json'])
 st=load(full+'st_certification.json');closed=load(state+'state_verification.json')
 add('st_registered_conflicts','PASS_SCOPED',{'observed_rows':st['observed_market_rows'],'codes':st['observed_codes'],'trdsta_conflict_cases':451,'name_suspension_conflict_cases':22},
  {'trdsta_unresolved':st['unresolved_trdsta_conflicts'],'later_22_case_result':closed['status']},
  ['all historical stock-day ST coverage','unknown ST subtype during delisting period'],[full+'st_certification.json',state+'state_verification.json'])
 finance=load(state+'financial_production_verification.json')
 add('financial_alias_dates','PASS_SCOPED',{'table':'FS_Combas original reports only','metadata_rows':35,'aliases':['001872/000022','001914/000043']},
  {'actual_loader_completed':finance['full_loader_completed'],'modified_values_rejected':finance['modified_value_rejected'],'not_before_code_activation':finance['availability_not_before_code_activation']},
  ['all balance-sheet versions','income/cashflow alias-date extrapolation','300646 unresolved identity records; prelisting records excluded by user scope'],[state+'financial_production_verification.json',state+'financial_date_closure.json'])
 adjudication=load(hist+'adjudication_summary.json')
 add('financial_2012_2016_source_review','PARTIAL',{'reviewed_rows':4,'nonzero_fields':33,'cases':['000554/2012','000898/2013']},adjudication['financial'],
  ['76 remaining suspect metadata rows','whole-row production release','full original/revised history'],[hist+'adjudication_summary.json',hist+'reviewed_financial_field_rules.json'])
 add('limits_2012_2014','PARTIAL',{'security_days':369,'years':[2012,2013,2014]},adjudication['limits'],
  ['305 remaining limit/reference-price conflicts; matching OHLC does not certify limit prices'],[hist+'limit_adjudication.json',hist+'production_status_smoke.json'])
 add('adjustment_scoped_exceptions','PARTIAL',{'002076':'2024-06-21 Adjprcwd user accepted 1.61*6.7202','002884':'2020 rights event bridge'},
  {'single_point':'USER_ACCEPTED_EXCEPTION','rights_bridge':'recorded event-level reconciliation'},
  ['all Adjprcnd modes','all corporate-action adjustment chains','unbridged price-ratio comparison across rights issue'],[full+'manual_acceptance.json',state+'002884_rights_replay.json'])
 rights='certalpha_runs/p02_unified_settlement_20261103/'
 delivery=load(rights+'delivery.json')
 add('rights_production_settlement','PASS_SCOPED',{'event':'002884-2020-rights','execution_days':delivery['days'],'account':'1000 original shares, full 300-share subscription, historical scenario'},
  {'production_integrated':delivery['production_rights_executor_integrated'],'result':delivery['status']},
  ['all-market event completeness','actual broker settlement receipts','all fractional-share/account scenarios'],[rights+'delivery.json',rights+'002884_production_ledger.json'])
 add('special_action_roles','PARTIAL',{'registered_events':8,'passed_role_scenarios':7,'issuer_total_reconciliations':3},adjudication['special_actions'],
  ['600817 conflicting record date','actual investor allocations','unreviewed fractional shares'],[hist+'special_event_replay.json',hist+'special_event_rules.json'])
 add('industry_and_versions','NOT_EVALUATED_THIS_RUN',{'fields':['industry historical availability','all financial revision versions']},
  {'this_run_checks':[]},['no new certification from index membership work'],['docs/historical_pit_hardening_20261103.md'])
 report_rel='certalpha_runs/index_scope_acceptance_20261103_v3/replay_final/production_replay.json'
 report=load(report_rel)
 for case in report['cases']:
  for scope in case['checked_subranges']:
   add('index_'+case['index_code']+'_'+scope['start'], 'PASS_SCOPED' if scope['status']=='PASS' else 'BLOCKED',
    {'index_code':case['index_code'],'fields':['constituent_membership'],'start':scope['start'],'end':scope['end'],'trading_days':scope['trading_days']},
    {'cardinality_target':case['expected_members'],'event_integrity_errors':case['event_integrity_errors'] if scope['status']!='PASS' else [],'source_policy_hash':report['policy_sha256'],'production_code_hashes':report['code_hashes'],'independent_2014_end_check':report['independent_endpoint_check'] if case['index_code']=='000300' else None},
    ['other fields','unexamined dates','independent publication timestamps','model training/selection pipeline'],[report_rel],mode='executed_this_run')
 # Audit old recorded bindings separately from new result status. Code evolution
 # does not erase the old result, but it cannot be claimed as a current rerun.
 manifests=[state+'delivery_manifest.json',rights+'delivery.json']
 audits=[]
 for rel in manifests:
  obj=load(rel);files=obj.get('files',{});checks=[]
  if isinstance(files,dict):
   for path,expected in files.items():
    if not isinstance(expected,str) or len(expected)!=64:continue
    fp=Path(path)
    if not fp.is_absolute():fp=ROOT/fp
    if not fp.resolve().is_relative_to(ROOT.resolve()):continue
    actual=hashlib.sha256(fp.read_bytes()).hexdigest() if fp.is_file() else None
    checks.append({'path':str(fp.relative_to(ROOT)),'matches':actual==expected,'expected':expected,'actual':actual})
  audits.append({'manifest':bound(rel),'checked':len(checks),'changed_or_missing':[c for c in checks if not c['matches']]})
 out={'schema':'scoped-data-acceptance/v3','date':'2026-11-03','rule':'A pass applies only to the exact fields, interval, universe, versions and checks listed. Existing evidence readback is not a fresh full rerun.','original_notice_required_for_index_snapshot':False,'entries':entries,'prior_binding_readback':audits,'all_fields_all_market_pit_pass':False}
 (OUT/'scoped_data_acceptance.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 with (OUT/'scoped_data_acceptance.csv').open('w',encoding='utf-8-sig',newline='') as fp:
  w=csv.writer(fp);w.writerow(['evidence_id','status','scope','actual_checks','outside_acceptance','validation_mode'])
  for e in entries:w.writerow([e['evidence_id'],e['status'],json.dumps(e['accepted_scope'],ensure_ascii=False),json.dumps(e['actual_checks'],ensure_ascii=False),'; '.join(e['outside_acceptance']),e['validation_mode']])
 print(json.dumps({'entries':len(entries),'source_bindings':[{'checked':a['checked'],'drift':len(a['changed_or_missing'])} for a in audits]},ensure_ascii=False))
if __name__=='__main__':main()
