"""Resume an already-budgeted factor-quality run without creating new trials."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from certalpha.daily_sim_campaign import scores, save_new, sha, verified
from certalpha.evaluation_protocol import content_hash
from certalpha.factor_quality_experiment import experiment_code_inventory
from certalpha.multifactor_portfolio import CombinationProtocol, combine_walk_forward
from certalpha.portfolio_execution import safe_portfolio_execution
from certalpha.preprocessing import apply_preprocessing
from certalpha.strict_execution_inputs import compare_execution_journals
from certalpha.trade_journal import validate_journal


def main(output, manifest_path, selected_cases=None, prepare_only=False):
    out, source = Path(output).resolve(), Path(manifest_path).resolve()
    reg, attempts = verified(out/'registration.json'), verified(out/'attempts.json')
    m = reg['manifest']
    if sha(source) != reg['manifest_sha256'] or json.loads(source.read_text(encoding='utf8')) != m:
        raise ValueError('frozen manifest changed')
    paths = {k: Path(v) for k, v in m['inputs'].items()}
    if {k: sha(v) for k, v in paths.items()} != reg['input_sha256']:
        raise ValueError('registered data changed')
    if experiment_code_inventory() != reg['code_sha256']:
        raise ValueError('registered engine code changed')
    roster = [f['id']+'__'+k for f in m['factors'] for k in m['preprocessing']]
    roster += ['combo__'+k for k in m['combination_cases']]
    if roster != reg['candidate_roster'] or set(roster) != set(attempts)-{'sha256'}:
        raise ValueError('attempt roster mismatch')
    if selected_cases is not None and (not selected_cases or set(selected_cases)-set(roster)):
        raise ValueError('unknown or empty execution shard')
    receipt_file = out/('resume_receipt_'+sha(__file__)[:12]+'.json')
    contract = {'schema':'certalpha.factor-quality-resume/v1', 'registration_sha256':reg['sha256'],
                'attempts_sha256':attempts['sha256'], 'runner_sha256':sha(__file__),
                'engine_code_sha256':content_hash(reg['code_sha256']), 'no_new_trial':True}
    if receipt_file.exists():
        if verified(receipt_file) != {**contract,'sha256':content_hash(contract)}:
            raise ValueError('resume implementation changed')
    else:
        save_new(receipt_file, contract)
    panel = pd.read_parquet(paths['panel'])
    execution = pd.read_parquet(paths['execution_panel']).loc[m['start']:m['end']]
    labels = (panel['close'].shift(-m['horizon'])/panel['open'].shift(-1)-1).replace([np.inf,-np.inf],np.nan)
    member = panel['universe_member'].eq(True)
    v2 = out.parent/'run_v2'
    prior = verified(v2/'registration.json')
    if prior['input_sha256'] != reg['input_sha256']:
        raise ValueError('prior signals were computed with different inputs')
    for name in ('certalpha/preprocessing.py', 'certalpha/factor_postprocess.py',
                 'certalpha/daily_sim_campaign.py'):
        key = str(Path(name))
        if prior['code_sha256'][key] != reg['code_sha256'][key]:
            raise ValueError('prior signal implementation differs')
    old_results = verified(v2/'signal_results.json')
    signal_results = {}; signals = {}
    for spec in m['factors']:
        family = {}
        for mode, config in m['preprocessing'].items():
            case = spec['id']+'__'+mode
            record = old_results[case]
            if record['status'] != 'COMPUTED' or record['prefix_audit']['verdict'] != 'passed':
                raise ValueError('unverified prior factor: '+case)
            family[case] = apply_preprocessing(scores(panel,spec), panel, config)[0]
            signal_results[case] = {**record,'reused_prefix_receipt':sha(v2/'signal_results.json')}
        common = member.copy()
        for value in family.values(): common &= np.isfinite(value)
        for case, value in family.items():
            signal = value.where(common)
            prior_score = v2/case/'scores.parquet'
            if prior_score.exists():
                pd.testing.assert_frame_equal(signal.loc[m['combination_start']:m['end']],pd.read_parquet(prior_score),check_exact=True)
            signals[case] = signal
    first = panel.index.get_loc(pd.Timestamp(m['start']))
    for name, choice in m['combination_cases'].items():
        case = 'combo__'+name
        if (out/case/'signal_result.json').exists():
            row = verified(out/case/'signal_result.json')
            if row['status']=='COMPUTED':signals[case]=pd.read_parquet(out/case/'scores.parquet')
            signal_results[case]=row
            continue
        print('combination',case,flush=True)
        try:
            frames={k:signals[k+'__'+m['combination_preprocessing']].iloc[first:] for k in m['combination_factors']}
            active=member.iloc[first:].copy()
            for frame in frames.values():active &= np.isfinite(frame)
            protocol=CombinationProtocol(**{**m['combination'],**choice})
            signal,report=combine_walk_forward(frames,labels.iloc[first:],active,
                start=m['combination_start'],protocol=protocol,directions={k:1 for k in frames})
            (out/case).mkdir(exist_ok=True)
            signal.to_parquet(out/case/'scores.parquet')
            signals[case]=signal
            row={'status':'COMPUTED','research':report}
        except Exception as exc:
            row={'status':'INSUFFICIENT_COMBINATION_EVIDENCE','reason':str(exc)}
        (out/case).mkdir(exist_ok=True)
        signal_results[case]=save_new(out/case/'signal_result.json',row)
    if prepare_only:
        return {'prepared_cases':len(signals),'registered_cases':len(roster)}
    trade_dates = execution.index[execution.index >= m['combination_start']]
    trading_panel = execution.loc[trade_dates]
    history = execution.loc[execution.index < trade_dates[0]]
    actions = verified(paths['actions'])['rows']
    rows=[]; journals={}
    for case in roster:
        if selected_cases is not None and case not in selected_cases:
            continue
        if case not in signals:continue
        case_dir=out/case;case_dir.mkdir(exist_ok=True)
        signal=signals[case].reindex(trade_dates)
        score_file=case_dir/'scores.parquet'
        if score_file.exists():
            pd.testing.assert_frame_equal(signal,pd.read_parquet(score_file),check_exact=True)
        else:signal.to_parquet(score_file)
        for stress, assumption in m['stress_scenarios'].items():
            result_file=case_dir/(stress+'_result.json')
            if result_file.exists():
                row=verified(result_file)
                if row['status']=='COMPUTED':
                    journal=verified(case_dir/(stress+'_journal.json'))['journal']
                    validate_journal(journal)
                    if journal['sha256']!=row['journal_sha256']:raise ValueError('journal/result mismatch')
                    journals[case,stress]=journal
            else:
                print('execution',case,stress,flush=True)
                result=safe_portfolio_execution(signal,trading_panel,history_panel=history,
                    corporate_actions=actions,protocol_registry_path=str(paths['registry']),
                    daily_stress=assumption,**m['execution'])
                row={'case':case,'stress':stress,'status':result['status'],'summary':result['summary'],
                     'cost_source':'unknown','formal_delta_u':None}
                if result['status']=='COMPUTED':
                    journal=result['trade_journal'];validate_journal(journal)
                    save_new(case_dir/(stress+'_journal.json'),{'journal':journal})
                    journals[case,stress]=journal
                    row.update(cost_source='simulated_fill_ledger',journal_sha256=journal['sha256'])
                else:row['reason']=result.get('reason')
                save_new(result_file,row)
            rows.append(row)
    if selected_cases is not None:
        return {'completed_shard':sorted(selected_cases),'execution_results':len(rows)}
    for row in rows:
        pair=(row['case'],row['stress']);base=(m['baseline'],row['stress'])
        if pair in journals and base in journals:
            row['paired_development_increment']=compare_execution_journals(journals[pair],journals[base])
    if {k:sha(v) for k,v in paths.items()}!=reg['input_sha256'] or experiment_code_inventory()!=reg['code_sha256']:
        raise ValueError('inputs/engine changed during continuation')
    report={'schema':'certalpha.factor-quality-resume-result/v1','registration_sha256':reg['sha256'],
            'signal_results':signal_results,'executions':rows,'formal_delta_u':None,
            'scope':'development_only','forward_status':'NOT_REGISTERED',
            'complete_attempt_roster':len(signal_results)==len(roster) and len(rows)==len(signals)*len(m['stress_scenarios'])}
    final=out/'comparison.json'
    if final.exists():
        if verified(final)!={**report,'sha256':content_hash(report)}:raise ValueError('published result changed')
        return report
    return save_new(final,report)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--manifest',required=True)
    p.add_argument('--cases',help='Comma-separated registered case IDs for an independent execution shard')
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args();main(a.output,a.manifest,
        selected_cases=a.cases.split(',') if a.cases else None,prepare_only=a.prepare_only)
