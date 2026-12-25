"""Bind verified states to a price/action bundle before frozen-account validation."""
from datetime import date
import json
import math
from pathlib import Path

import pandas as pd

from .forward_financial_snapshots import sha, save
from .forward_state_evidence import verified_states,consistent_price,execution_source_qualified

STATE_FIELDS=('universe_member','is_listed','is_delisted','listing_date','is_suspended','is_st',
              'has_market_row','limit_status_known','is_one_price_limit_up','is_one_price_limit_down')


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def verified_action_coverage(bundle, directory, states):
    """Check settlement terms on assembly and on replay, including rehashed files."""
    codes={r['code'] for r in states['rows']}
    day=states['day']
    def bound(name):
        ref=bundle[name]
        path=Path(directory)/ref['path']
        if sha(path)!=ref['sha256']:
            raise ValueError('corporate-action file changed: '+name)
        return read(path)

    coverage=bound('action_coverage')
    actions=bound('actions')
    queried=coverage.get('queried_codes',[])
    if (coverage.get('through')!=day or len(queried)!=len(codes) or set(queried)!=codes
            or coverage.get('action_sha256')!=bundle['actions']['sha256']
            or not coverage.get('source_files') or not isinstance(actions,list)):
        raise ValueError('corporate-action coverage missing or inconsistent')
    sources={str((directory/r['path']).resolve()):r['sha256'] for r in bundle['source_files']}
    for ref in coverage['source_files']:
        path=(directory/ref['path']).resolve()
        if sources.get(str(path))!=ref['sha256'] or sha(path)!=ref['sha256']:
            raise ValueError('unbound corporate-action source')
    seen=set()
    for row in actions:
        try:
            code=row['instrument']
            ex=date.fromisoformat(row['ex_date'])
            record=date.fromisoformat(row['record_date'])
            cash=float(row['cash_dividend_per_share'])
            n,d=row['split_numerator'],row['split_denominator']
            if (code not in codes or (code,ex) in seen or not record<ex<=date.fromisoformat(day)
                    or not str(row.get('source_ref') or '').strip() or not math.isfinite(cash)
                    or cash<0 or isinstance(row['cash_dividend_per_share'],bool)
                    or type(n) is not int or type(d) is not int or min(n,d)<=0):
                raise ValueError('invalid or duplicate terms')
            if cash and date.fromisoformat(row['pay_date'])<ex:
                raise ValueError('payment before ex-date')
            if n!=d and date.fromisoformat(row['share_available_date'])<ex:
                raise ValueError('share availability before ex-date')
            seen.add((code,ex))
        except (TypeError,ValueError,KeyError,OverflowError) as exc:
            raise ValueError('corporate-action settlement incomplete or invalid') from exc
    return coverage


def _bind_panel(panel,roster,states,*,replay):
    """Check raw OHLC, volume, amount and identity before setting or confirming flags."""
    rows=states['rows']
    codes=[row['code'] for row in rows]
    if len(roster)!=len(codes) or panel.empty or panel.columns.has_duplicates:
        raise ValueError('state/price scope invalid')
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
        for field in STATE_FIELDS:
            if replay:
                value=panel.at[panel.index[-1],(field,code)]
                if field=='listing_date':value=pd.Timestamp(value).date().isoformat()
                if pd.isna(value) or value!=row[field]:
                    raise ValueError('state field conflict: '+code+'/'+field)
            else:
                panel.at[panel.index[-1],(field,code)]=row[field]


def verify_existing_panel(bundle,directory,states):
    """Re-hashing a changed panel or stripping sources must not bypass raw replay."""
    if bundle.get('adjustment_basis')!='CSMAR_TOTAL_RETURN_EQUIVALENT':
        raise ValueError('wrong price adjustment basis')
    def path(name):
        ref=bundle[name]
        target=(directory/ref['path']).resolve()
        if sha(target)!=ref['sha256']:raise ValueError('existing bytes changed: '+name)
        return target
    bound={str((directory/r['path']).resolve()):r['sha256'] for r in bundle['source_files']}
    required=dict(states['sources_sha256'])
    required[str((directory/bundle['state_evidence']['path']).resolve())]=bundle['state_evidence']['sha256']
    if any(bound.get(name)!=digest for name,digest in required.items()):
        raise ValueError('state source missing from existing bundle')
    _bind_panel(pd.read_parquet(path('panel')),read(path('roster')),states,replay=True)


def assemble_state_bundle(candidate_path, states_path, out):
    """Never invent prices, corporate events, or current-date evidence."""
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    states_path=Path(states_path).resolve();states=verified_states(states_path)
    # A producer's status string alone grants nothing: require complete rows,
    # exact day, source-byte binding and known flags, with frozen validation next.
    rows=states['rows'];codes=[r['code'] for r in rows]
    issues=[]
    if not execution_source_qualified(states):
        issues.append(dict(reason='SINGLE_SOURCE_NOT_EXECUTION_QUALIFIED'))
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
    coverage=verified_action_coverage(bundle,candidate_path.parent,states)
    roster=read(resolved['roster']);panel=pd.read_parquet(resolved['panel'])
    _bind_panel(panel,roster,states,replay=False)
    panel.to_parquet(out/'panel.parquet')
    new={name:{'path':str(path),'sha256':sha(path)} for name,path in resolved.items()}
    new['panel']={'path':str((out/'panel.parquet').resolve()),'sha256':sha(out/'panel.parquet')}
    sources={str((candidate_path.parent/r['path']).resolve()):r['sha256'] for r in bundle['source_files']}
    sources.update(states['sources_sha256']);sources[str(states_path)]=sha(states_path)
    sources[str(candidate_path)]=sha(candidate_path)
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
