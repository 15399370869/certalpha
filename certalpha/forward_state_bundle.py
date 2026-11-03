"""Bind verified states to a price/action bundle before frozen-account validation."""
import json
from pathlib import Path

import pandas as pd

from .forward_financial_snapshots import sha, save
from .forward_state_evidence import verified_states,consistent_price

STATE_FIELDS=('universe_member','is_listed','is_delisted','listing_date','is_suspended','is_st',
              'has_market_row','limit_status_known','is_one_price_limit_up','is_one_price_limit_down')


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def assemble_state_bundle(candidate_path, states_path, out):
    """Never invent prices, corporate events, or current-date evidence."""
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    states_path=Path(states_path).resolve();states=verified_states(states_path)
    # A producer's status string alone grants nothing: require complete rows,
    # exact day, source-byte binding and known flags, with frozen validation next.
    rows=states['rows'];codes=[r['code'] for r in rows]
    issues=[]
    if len(codes)!=len(set(codes)) or len(codes)!=states['requested']:raise ValueError('state scope duplicate/missing')
    if not states.get('sources_sha256'):raise ValueError('state evidence missing')
    for path,digest in states['sources_sha256'].items():
        if sha(path)!=digest:raise ValueError('state source changed')
    for row in rows:
        if row['day']!=states['day'] or row['problems'] or row['status']!='STATE_READY':
            issues.append(dict(code=row['code'],reason='UNRESOLVED_STATE',details=row['problems']))
        if any(row.get(k) is None for k in STATE_FIELDS):issues.append(dict(code=row['code'],reason='UNKNOWN_STATE_FIELD'))
    if candidate_path is None or not Path(candidate_path).is_file():
        issues.append(dict(reason='QUALIFIED_PRICE_HISTORY_AND_ACTION_BUNDLE_NOT_AVAILABLE'))
    if issues:
        result=dict(status='BLOCKED',state_ready=states['ready'],expected=states['requested'],issues=issues,
                    frozen_validation='NOT_RUN_NO_COMPLETE_INPUT')
        save(out/'admission.json',result);return result
    candidate_path=Path(candidate_path).resolve();bundle=read(candidate_path)
    if bundle.get('adjustment_basis')!='CSMAR_TOTAL_RETURN_EQUIVALENT':raise ValueError('wrong price adjustment basis')
    resolved={}
    for name in ('panel','roster','actions','action_coverage'):
        ref=bundle[name];path=(candidate_path.parent/ref['path']).resolve()
        if sha(path)!=ref['sha256']:raise ValueError('candidate bytes changed')
        resolved[name]=path
    for ref in bundle['source_files']:
        if sha(candidate_path.parent/ref['path'])!=ref['sha256']:raise ValueError('candidate source changed')
    roster=read(resolved['roster']);panel=pd.read_parquet(resolved['panel'])
    if {r['code'] for r in roster}!=set(codes) or set(panel['close'].columns)!=set(codes):raise ValueError('state/price universe mismatch')
    if str(panel.index[-1].date())!=states['day']:raise ValueError('state/price day mismatch')
    lookup={r['code']:r for r in roster}
    for row in rows:
        stock=lookup[row['code']]
        if any(stock.get(k)!=row[k] for k in ('exchange','name')) or stock.get('roster_asof')!=row['day']:
            raise ValueError('candidate roster identity/date mismatch')
        bar=row['dated_market_bar'];code=row['code']
        if bar is not None:
            scale=float(panel.at[panel.index[-1],('adjustment_factor',code)])
            if not 0<scale<float('inf'):raise ValueError('invalid candidate adjustment factor')
            for field in ('open','high','low','close','volume','amount'):
                value=float(panel.at[panel.index[-1],(field,code)])
                if field in ('open','high','low','close'):value/=scale
                if not consistent_price(value,bar[field],field):raise ValueError('candidate/current raw bar conflict: '+code+'/'+field)
        for field in STATE_FIELDS:panel.loc[panel.index[-1],(field,row['code'])]=row[field]
    panel.to_parquet(out/'panel.parquet')
    new={name:{'path':str(path),'sha256':sha(path)} for name,path in resolved.items()}
    new['panel']={'path':str((out/'panel.parquet').resolve()),'sha256':sha(out/'panel.parquet')}
    sources={str((candidate_path.parent/r['path']).resolve()):r['sha256'] for r in bundle['source_files']}
    sources.update(states['sources_sha256']);sources[str(states_path)]=sha(states_path)
    sources[str(candidate_path)]=sha(candidate_path)
    coverage=read(resolved['action_coverage'])
    coverage['source_files']=[dict(path=str((candidate_path.parent/r['path']).resolve()),sha256=r['sha256'])
                              for r in coverage['source_files']]
    save(out/'coverage.json',coverage)
    new['action_coverage']={'path':str((out/'coverage.json').resolve()),'sha256':sha(out/'coverage.json')}
    new.update(source_files=[dict(path=p,sha256=h) for p,h in sorted(sources.items())],
               adjustment_basis=bundle['adjustment_basis'],state_evidence={'path':str(states_path),'sha256':sha(states_path)})
    save(out/'bundle.json',new)
    result=dict(status='STATE_BOUND_BUNDLE_READY_FOR_FROZEN_VALIDATION',state_ready=len(rows),
                expected=len(rows),bundle=str((out/'bundle.json').resolve()),issues=[])
    save(out/'admission.json',result);return result
