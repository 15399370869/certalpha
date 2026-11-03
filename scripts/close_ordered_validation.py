"""Read ordered diagnostics and record final-holdout admission without opening it."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'certalpha_runs/ordered_validation'

def load(rel):
    p=ROOT/rel
    return json.loads(p.read_text(encoding='utf-8')), {'path':rel,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}

def main():
    refs={}
    candidate,refs['candidate']=load('certalpha_runs/ordered_validation/candidate_v1/result.json')
    portfolio,refs['portfolio']=load('certalpha_runs/ordered_validation/portfolio_v2/result.json')
    pit,refs['pit']=load('certalpha_runs/ordered_validation/pit_v2/result.json')
    checks,refs['prefix_checks']=load('certalpha_runs/ordered_validation/pit_v2/pit_prefix_checks.json')
    registry,refs['consumption_registry']=load('.holdout_seals/holdout_consumption_registry.json')
    local,refs['local_access_log']=load('certalpha_runs/dual_isolation/holdout_access_log.json')
    finalizer=ROOT/'scripts/finalize_dual_isolation_evidence.py'
    text=finalizer.read_text(encoding='utf-8')
    exposure_finding='pd.read_parquet(DEFAULT_CALENDAR_PANEL)' in text
    refs['finalizer']={'path':str(finalizer.relative_to(ROOT)), 'sha256':hashlib.sha256(finalizer.read_bytes()).hexdigest()}
    blockers=[]
    c=candidate['result']; p=pit['result']
    if not c.get('diagnostic_pass'): blockers.append('candidate diagnostic did not beat both frozen baselines')
    if not c.get('independent_efficacy_claim'): blockers.append('fresh independent candidate evaluation is absent')
    if portfolio.get('status')=='BLOCKED': blockers.append('Ridge portfolio execution blocked: '+portfolio['error'])
    if not p.get('complete_pit_claim'): blockers.append('scope-wide PIT certification is incomplete')
    if exposure_finding: blockers.append('calendar finalizer reads whole legacy panel; cross-chain exposure audit unresolved')
    blockers.append('final model, shortlist, cost and execution contract not frozen for one-shot confirmation')
    result={
        'schema':'certalpha.ordered-validation-closeout/v1',
        'sequence':['candidate','portfolio','pit','sealed_holdout_admission'],
        'artifacts':refs,
        'candidate':c,
        'portfolio':portfolio,
        'pit':{'checks':len(checks),'common_cell_mismatches':sum(x['mismatched_cells'] for x in checks),
               'column_set_failures':sum(not x['same_columns'] for x in checks),
               'date_failures':sum(not x['same_dates'] for x in checks),
               'interpretation':'common historical values match in these probes; differing column sets need membership and availability interpretation, not automatic proof of value leakage'},
        'holdout':{'status':'BLOCKED_BEFORE_OPEN','admitted':False,'values_read_in_this_closeout':False,
                   'blockers':blockers,'local_access_log':local,'global_consumption_entries':len(registry),
                   'exposure_status':'UNRESOLVED_NOT_PROVEN_CONTAMINATED'},
        'strong_claims_authorized':[],
    }
    with (RUN/'closeout_v1.json').open('x',encoding='utf-8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({'holdout_admitted':False,'blockers':blockers},ensure_ascii=False))

if __name__=='__main__': main()
