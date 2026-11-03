"""Freeze once, then replay a bounded CSMAR development candidate population."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from certalpha.baseline_validation import code_inventory, screening_policy, adjudicate, paired_ledger_delta, aligned_rank_ic
from certalpha.accepted_factor_library import daily_standardize
from certalpha.evaluation_protocol import content_hash
from certalpha.frozen_campaign import DEFAULT_CANDIDATES, _load_inputs, _write_new
from certalpha.orchestrator import compile_expression
from certalpha.portfolio_execution import execution_campaign_identity, run_portfolio_execution
from certalpha.prescreen import daily_rank_ic
from certalpha.spec import FactorSpec
from certalpha.statistical_validation import InferencePolicy, evaluate_campaign
from certalpha.trade_journal import validate_journal, export_csv


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, body):
    result = {**body, 'sha256': content_hash(body)}
    _write_new(Path(p), result, readonly=True)
    return result


def candidates():
    catalog = read(ROOT / 'external_factor_registry/search_seed_catalog.json')
    if catalog['catalog_sha256'] != content_hash({k:v for k,v in catalog.items() if k!='catalog_sha256'}):
        raise ValueError('external catalog hash mismatch')
    # Fixed representatives, chosen for different operator structures, never for
    # a return in this run. Original upstream direction is preserved.
    selected = {'github_qlib_alpha158_' + x for x in
                ('high0', 'low0', 'roc20', 'rsqr20', 'std20', 'imax20')}
    rows = [dict(x) for x in DEFAULT_CANDIDATES]
    for seed in catalog['seeds']:
        if seed['candidate_id'] not in selected:
            continue
        rows.append({**seed, 'hypothesis': 'Unverified external technical feature; test a fixed positive ranking direction.',
                     'economic_rationale': 'Source formula is a search seed, not evidence of an economic mechanism.'})
    if len(rows) != 12:
        raise ValueError('fixed seed population incomplete')
    return rows, catalog['catalog_sha256']


def freeze(out):
    out.mkdir(parents=True, exist_ok=False)
    rows, catalog_hash = candidates()
    pit, actions = _load_inputs('2023-09-01', '2025-12-31')
    panel = pit.data.loc['2024-01-01':]
    identity = execution_campaign_identity(panel)
    for item in rows:
        compile_expression(FactorSpec(item['candidate_id'],item['hypothesis'],item['economic_rationale'],item['expression']), pit.data)
    body = {
        'schema': 'certalpha.baseline-discovery/v1',
        'campaign_id': 'csmar-baseline-development-20261025',
        'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
        'candidate_ids': [r['candidate_id'] for r in rows], 'candidates': rows,
        'warmup_start': '2023-09-01', 'start': '2024-01-01', 'end':'2025-12-31',
        'dates': identity['dates'], **identity['identity'],
        'panel_query': pit.metadata, 'corporate_actions_sha256': content_hash(actions),
        'source_catalog_sha256': catalog_hash, 'code_inventory': code_inventory(ROOT),
        'screening_policy': screening_policy(),
        'reference_baseline': {'factor_ids': [r['candidate_id'] for r in DEFAULT_CANDIDATES],
            'combination': 'equal mean daily rank-z scores with complete six-factor coverage',
            'accepted': False, 'status': 'predeclared engineering reference'},
        'incremental_comparison': {'candidate_ids': [r['candidate_id'] for r in rows[6:]],
            'combination': 'equal mean of the six baseline standardized factors and one external standardized candidate',
            'utility': 'mean daily net portfolio return', 'formal_delta_requires_accepted_baseline': True},
        'inference_policy': screening_policy()['inference'],
        'historical_independent': False, 'reason': 'Existing data-use audit establishes no unused historical interval.',
        'report_rule': 'development, independent historical, and prospective evidence reported separately',
    }
    return write(out / 'contract.json', body)


def serial_series(series):
    return [float(x) if pd.notna(x) and np.isfinite(x) else None for x in series]


def save_journal(out, journal):
    out.mkdir(parents=True, exist_ok=True)
    write(out/'journal.json', {k:v for k,v in journal.items() if k!='sha256'})
    for table in ('daily','trades','orders','positions','actions'):
        (out/f'{table}.csv').write_bytes(export_csv(journal, table))


def execute(out):
    contract = read(out/'contract.json')
    if contract['sha256'] != content_hash({k:v for k,v in contract.items() if k!='sha256'}):
        raise ValueError('contract modified')
    start_inventory = code_inventory(ROOT)
    if start_inventory != contract['code_inventory']:
        raise ValueError('code changed since freeze')
    _write_new(out/'execution_started.json', {'at':datetime.now(timezone.utc).isoformat(), 'contract':contract['sha256']})
    pit, actions = _load_inputs(contract['warmup_start'],contract['end'])
    panel = pit.data.loc[contract['start']:contract['end']]
    identity = execution_campaign_identity(panel,protocol_ref=contract['protocol_ref'])
    for key,value in identity['identity'].items():
        if value != contract[key]: raise ValueError('input identity changed: '+key)
    if content_hash(actions) != contract['corporate_actions_sha256']:
        raise ValueError('corporate actions changed')
    ix = pd.DatetimeIndex(contract['dates'])
    labels = panel['close'].shift(-5)/panel['open'].shift(-1)-1
    records, outputs, diagnostics = {}, {}, {}
    for item in contract['candidates']:
        ident=item['candidate_id']
        print('candidate',ident,flush=True)
        record={'candidate_id':ident,'direction':1,'source_direction':item['direction'],
                'dates':contract['dates'],'roster_sha256':contract['sha256'],
                'status':'failed','failure_reason':None,'ic_series':[], 'net_returns':[],
                'journal_complete':False,'journal':None}
        try:
            spec=FactorSpec(ident,item['hypothesis'],item['economic_rationale'],item['expression'])
            raw=compile_expression(spec,pit.data)(pit.data)*item['direction']
            raw=raw.reindex(panel.index).where(panel['universe_member'].fillna(False).astype(bool))
            outputs[ident]=daily_standardize(raw)
            (out/'factor_outputs').mkdir(exist_ok=True)
            outputs[ident].to_parquet(out/'factor_outputs'/f'{ident}.parquet')
            ic=aligned_rank_ic(raw,labels,panel.index[:-1]); ic.index=ix
            record['ic_series']=serial_series(ic)
            replay=run_portfolio_execution(raw,panel,corporate_actions=actions['rows'],protocol_ref=contract['protocol_ref'])
            journal=replay['trade_journal']
            net=validate_journal(journal)
            if journal['dates'] != contract['dates']: raise ValueError('ledger dates differ')
            record.update(status='computed',net_returns=net,journal=journal,
                          journal_complete=journal.get('complete') is True,
                          execution_evidence=replay['execution_evidence'],summary=replay['summary'])
            save_journal(out/'ledgers'/ident,journal)
        except Exception as exc:
            record['failure_reason']=f'{type(exc).__name__}: {exc}'
            partial=getattr(exc,'partial_journal',None)
            if partial:
                save_journal(out/'partial_ledgers'/ident,partial)
        _write_new(out/'records'/f'{ident}.json',record)
        records[ident]=record
    (out/'matrices').mkdir()
    for name,key in [('raw_ic','ic_series'),('net_strategy_daily_returns','net_returns'),('config_returns','net_returns')]:
        pd.DataFrame({i: r[key] if len(r[key])==len(ix) else [np.nan]*len(ix)
                      for i,r in records.items()},index=ix).to_csv(out/'matrices'/f'{name}.csv',encoding='utf-8-sig')
    screen=adjudicate(contract['candidate_ids'],records,policy=contract['screening_policy'])
    for ident in contract['candidate_ids']:
        diagnostics[ident]=evaluate_campaign(contract,records,target=ident,policy=InferencePolicy())
        gates=diagnostics[ident]; result=screen['candidates'][ident]
        for kind,field,test in [('dsr','probability',lambda x:x>=.95),('pbo','pbo',lambda x:x<=.2),
                                ('reality_check','p_value',lambda x:x<.05)]:
            row=gates[kind]
            if row.get('status')!='computed' or field not in row:
                result['missing'].append(kind+' unavailable')
            elif not test(row[field]): result['failed'].append(kind+' criterion not met')
        result['status']='insufficient' if result['missing'] else ('failed' if result['failed'] else 'screen_pass')
    comparisons={}
    base_ids=contract['reference_baseline']['factor_ids']
    if set(base_ids)<=set(outputs):
        base=sum(outputs[i] for i in base_ids)/len(base_ids)
        try:
            baseline=run_portfolio_execution(base,panel,corporate_actions=actions['rows'],protocol_ref=contract['protocol_ref'])['trade_journal']
            save_journal(out/'paired_ledgers'/'reference_baseline',baseline)
            for ident in contract['incremental_comparison']['candidate_ids']:
                try:
                    if ident not in outputs: raise ValueError('candidate output unavailable')
                    aug=(base*len(base_ids)+outputs[ident])/(len(base_ids)+1)
                    journal=run_portfolio_execution(aug,panel,corporate_actions=actions['rows'],protocol_ref=contract['protocol_ref'])['trade_journal']
                    save_journal(out/'paired_ledgers'/ident,journal)
                    comparisons[ident]=paired_ledger_delta(baseline,journal)
                except Exception as exc:
                    comparisons[ident]={'status':'insufficient','reason':f'{type(exc).__name__}: {exc}','formal_delta_u':None}
        except Exception as exc:
            comparisons={'status':'insufficient','reason':f'{type(exc).__name__}: {exc}','formal_delta_u':None}
    else: comparisons={'status':'insufficient','reason':'baseline output missing','formal_delta_u':None}
    end_inventory=code_inventory(ROOT)
    report={'schema':'certalpha.baseline-discovery-result/v1','contract_sha256':contract['sha256'],
        'computed':sum(r['status']=='computed' for r in records.values()),'candidate_count':len(records),
        'screening':screen,'selection_diagnostics':diagnostics,'paired_development_diagnostics':comparisons,
        'accepted_factors':[], 'formal_delta_u':None,
        'historical_development':{'status':'computed','independent':False,'start':contract['start'],'end':contract['end']},
        'independent_history':{'status':'insufficient','metrics':None,'reason':contract['reason']},
        'prospective':{'status':'waiting_for_future_data','metrics':None},'combined_metric':None,
        'code_at_start':start_inventory['sha256'],'code_at_end':end_inventory['sha256'],
        'no_code_drift':start_inventory==end_inventory,
        'claim_boundary':'Real CSMAR data and reconciled simulated ledgers; development screening cannot establish independent acceptance.'}
    if start_inventory!=end_inventory: report['status']='invalidated_by_source_drift'
    else: report['status']='development_evaluated'
    report=write(out/'report.json',report)
    files={p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file()}
    write(out/'manifest.json',{'files':files,'contract_sha256':contract['sha256']})
    return {k:report[k] for k in ('status','computed','candidate_count','accepted_factors','formal_delta_u','no_code_drift')}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['freeze','execute'])
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    result=(freeze if args.action=='freeze' else execute)(Path(args.output))
    print(json.dumps({k:v for k,v in result.items() if k not in ('code_inventory','panel_query','candidates','dates')},ensure_ascii=False,indent=2))
