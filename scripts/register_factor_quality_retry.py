"""Register a same-roster engineering retry before computing any new ledgers."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from certalpha import dual_track, trial_ledger
from certalpha.daily_sim_campaign import save_new, sha, verified
from certalpha.evaluation_protocol import content_hash
from certalpha.factor_quality_experiment import experiment_code_inventory


def main(previous, manifest, output):
    prior = verified(Path(previous)/'registration.json')
    mpath = Path(manifest).resolve()
    m = json.loads(mpath.read_text(encoding='utf8'))
    old = prior['manifest']
    if {k:v for k,v in m.items() if k not in {'scope','hyp_id','hyp_registry'}} != {
            k:v for k,v in old.items() if k not in {'scope','hyp_id','hyp_registry'}}:
        raise ValueError('retry changed a registered factor, gate, cost or input')
    if m['scope']['retry_of_registration_sha256'] != prior['sha256']:
        raise ValueError('retry lacks previous registration binding')
    if m['scope']['type'] != 'development_only' or not m['scope'].get('prior_exposure'):
        raise ValueError('development exposure must remain explicit')
    paths = {k:Path(v) for k,v in m['inputs'].items()}
    hashes = {k:sha(v) for k,v in paths.items()}
    if hashes != prior['input_sha256']:
        raise ValueError('input bytes changed; this is not an engine-only retry')
    code = experiment_code_inventory()
    execution_key = next((key for key in code if key.replace('\\','/') == 'certalpha/portfolio_execution.py'),None)
    if execution_key is None or code == prior['code_sha256'] or code[execution_key] == prior['code_sha256'][execution_key]:
        raise ValueError('expected execution-engine repair missing')
    for key in code:
        if key != execution_key and code[key] != prior['code_sha256'][key]:
            raise ValueError('unexpected engine change: '+key)
    roster = prior['candidate_roster']
    expected = [f['id']+'__'+k for f in m['factors'] for k in m['preprocessing']]
    expected += ['combo__'+k for k in m['combination_cases']]
    if expected != roster:
        raise ValueError('candidate roster changed')
    out = Path(output).resolve()
    out.mkdir(parents=True,exist_ok=False)
    receipt = dual_track.register_hypothesis({
        'title':'Factor quality engineering retry: identified suspension in liquidity warmup',
        'hypothesis': 'Same registered comparisons; source-identified suspended observations remain missing in liquidity warmup.',
        'exploration_budget':{'max_trials':len(roster)},
        'viewed_windows':['2021-11-01/2023-08-31 development history; prior attempts and execution failures viewed'],
    },track='exploratory',registry_path=m['hyp_registry'],hyp_id=m['hyp_id'])
    frozen=save_new(out/'registration.json',{'manifest':m,'input_sha256':hashes,'manifest_sha256':sha(mpath),
        'code_sha256':code,'registered_at_utc':datetime.now(timezone.utc).isoformat(),
        'attempt_budget':len(roster),'execution_budget':len(roster)*len(m['stress_scenarios']),
        'candidate_roster':roster,'formal_delta_u':None,'source_vintages_verified':False,
        'previous_registration_sha256':prior['sha256'],'hypothesis_registration_sha256':receipt['record_sha256']})
    attempts={}
    for case in roster:
        run_id='quality_'+content_hash([frozen['sha256'],case])[:24]
        budget=dual_track.consume_exploration_trial(m['hyp_id'],run_id,registry_path=m['hyp_registry'])
        tid=trial_ledger.increment(label=case,event_type='factor_quality_comparison',trial_kind='exploration',
            family_id=m['hyp_id'],ast_hash=content_hash([case,m]),protocol_hash=frozen['sha256'])
        attempts[case]={'run_id':run_id,'trial_id':tid,'budget_receipt':budget}
    save_new(out/'attempts.json',attempts)
    print(json.dumps({'registration_sha256':frozen['sha256'],'budgeted_cases':len(roster),'output':str(out)}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--previous',required=True)
    p.add_argument('--manifest',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    main(a.previous,a.manifest,a.output)
