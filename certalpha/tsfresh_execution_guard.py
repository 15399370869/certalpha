"""Complete execution identity, score-blind preflight and recoverable access."""
from __future__ import annotations
import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

from datetime import date, datetime, timezone, timedelta
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import uuid
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .baseline_validation import code_inventory
from .evaluation_access import EvaluationAccessLedger, EvaluationAccessError
from .evaluation_protocol import content_hash
from .tsfresh_forward_contract import FIRST_ALLOWED, REQUIRED_DATES, EXPECTED_METHOD_SHA256, verify_contract, validate_calendar

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'certalpha_runs/tsfresh_stability_search_20261023/v1'
CONTRAST=ROOT/'certalpha_runs/tsfresh_formula_contrast_20261023/v3'
BUNDLE=RUN/'execution_freeze_v2'
CENTRAL_LEDGER=Path(_ca_path('CERTALPHA_USER_ROOT', '/Documents/Codex/evaluation_access/ledger.sqlite3'))
FIELDS=('close','high','low','volume','amount')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path,body):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    obj={**body,'sha256':content_hash(body)}
    with path.open('x',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    return obj


def verified(path):
    obj=read(path)
    if obj.get('sha256')!=content_hash({k:v for k,v in obj.items() if k!='sha256'}):
        raise EvaluationAccessError('manifest hash mismatch: '+str(path))
    return obj


def write_checkpoint(path,body):
    """Publish a fully flushed result atomically and without replacing a result."""
    path=Path(path)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.pending')
    obj=write_new(temporary,body)
    if os.name=='nt':
        os.rename(temporary,path)  # Windows rename refuses an existing target.
    else:
        os.link(temporary,path)  # atomic exclusive destination on the same volume
        temporary.unlink()
    return obj


def environment_inventory():
    """Pin installed executable/source package bytes, not just version labels."""
    packages,files={},{}
    for dist in importlib.metadata.distributions():
        name=dist.metadata.get('Name')
        if not name or name.lower()=='certalpha': continue
        packages[name]=dist.version
        for item in dist.files or []:
            p=Path(dist.locate_file(item)).resolve()
            if p.suffix.lower() in ('.py','.pyd','.dll') or p.name in ('METADATA','RECORD'):
                if not p.is_file(): raise EvaluationAccessError(f'installed package file missing: {p}')
                files[str(p)]=sha(p)
    for p in (Path(sys.executable),Path(sys.base_prefix)/'python.exe',Path(sys.base_prefix)/'python312.dll'):
        if p.is_file(): files[str(p.resolve())]=sha(p)
    return {'python':sys.version,'executable':str(Path(sys.executable).resolve()),
            'platform':platform.platform(),'packages':packages,'files':files,'sha256':content_hash(files)}


def freeze_execution_bundle(config,*,bundle_dir=BUNDLE,ledger_path=CENTRAL_LEDGER):
    today=datetime.now(timezone.utc).astimezone(ZoneInfo('Asia/Shanghai')).date()
    if today>=FIRST_ALLOWED: raise EvaluationAccessError('execution bundle must be frozen before first forward date')
    if (RUN/'forward_one_shot').exists(): raise EvaluationAccessError('legacy access exists; cannot silently migrate')
    contract=verify_contract(RUN/'prospective_forward_contract.json',model_dir=RUN)
    from .tsfresh_abcd import DEFAULT_PROTOCOL, load_protocol
    from .csmar_loader import CSMAR_DIR
    load_protocol(DEFAULT_PROTOCOL)
    method=ROOT/'profiles/pku_certalpha/tsfresh_forward_method_addendum_v1.json'
    if sha(method)!=EXPECTED_METHOD_SHA256: raise EvaluationAccessError('statistical method drift')
    roles={'model':RUN/'frozen_model_bundle.json','raw_preprocessing':RUN/'raw_preprocessing.parquet',
           'formula_preprocessing':RUN/'formula_preprocessing.parquet',
           'feature_registry':CONTRAST/'feature_registry.json','extraction_protocol':DEFAULT_PROTOCOL,
           'universe':ROOT/config['data']['universe_source'],'method':method,
           'contract':RUN/'prospective_forward_contract.json','dependency_lock':ROOT/'requirements.lock',
           'development_preregistration':RUN/'00_preregistration_snapshot.json',
           'contrast_preregistration':CONTRAST/'00_preregistration_snapshot.json',
           'development_sample_map':CONTRAST/'sample_map.parquet',
           'artifact_hashes':RUN/'artifact_hashes.json'}
    root=Path(bundle_dir); root.mkdir(parents=True,exist_ok=False)
    assets={}
    for role,original in roles.items():
        target=root/'assets'/f'{role}{original.suffix}'; target.parent.mkdir(exist_ok=True)
        shutil.copyfile(original,target)
        assets[role]={'relative':target.relative_to(root).as_posix(),'sha256':sha(target),'original':str(original)}
    pool=read(root/assets['universe']['relative'])
    codes=[str(c).split('.')[0] for c in pool['stocks'][:config['data']['security_count']]]
    if len(set(codes))!=len(codes) or len(codes)!=config['data']['security_count']:
        raise EvaluationAccessError('invalid frozen stock order')
    observed_codes=set(pd.read_parquet(root/assets['development_sample_map']['relative'])['security_id'].astype(str))
    if set(codes)!=observed_codes:
        raise EvaluationAccessError('current universe differs from observed frozen development samples')
    body={'schema':'certalpha.tsfresh-execution-freeze/v2','registered_at_utc':datetime.now(timezone.utc).isoformat(),
        'contract_sha256':contract['contract_sha256'],'assets':assets,'config':config,'codes':codes,
        'normalization':'str(code).split(".")[0]; preserve first-30 order',
        'source_inventory':code_inventory(ROOT),'environment':environment_inventory(),
        'central_ledger_path':str(Path(ledger_path).resolve()),
        'csmar_directory':str(Path(CSMAR_DIR).resolve()),
        'pit_query':{'universe':'all','start':'2026-07-01','asof_rule':'after_close','adjustment':'csmar_total_return','availability_lag':0},
        'maturity':{'first_allowed':FIRST_ALLOWED.isoformat(),'signal_dates':REQUIRED_DATES,'label_horizon':5,'minimum_stocks':20},
        'minimum_free_bytes':4*1024**3,
        'recovery':'same immutable input snapshot, bundle and code only; log every access; never change model or acceptance rules',
        'legacy_failure_rule_amendment':'Preflight insufficiency/technical failure before claim does not consume evaluation. After input access, only exact-input technical recovery is permitted. Generated scores must be sealed without recomputation.',
        'statistics_changed':False,'economic_claim_changed':False}
    frozen=write_new(root/'manifest.json',body)
    ledger=EvaluationAccessLedger(ledger_path,create=True)
    ledger.register(contract['contract_sha256'],frozen['sha256'])
    return frozen


def verify_bundle(bundle_dir=BUNDLE):
    root=Path(bundle_dir); manifest=verified(root/'manifest.json')
    if date.fromisoformat(manifest['registered_at_utc'][:10])>=FIRST_ALLOWED:
        raise EvaluationAccessError('execution freeze too late')
    if manifest['source_inventory']!=code_inventory(ROOT): raise EvaluationAccessError('execution source/profile inventory drift')
    for role,entry in manifest['assets'].items():
        if sha(root/entry['relative'])!=entry['sha256']:
            raise EvaluationAccessError('frozen asset drift: '+role)
        if sha(entry['original'])!=entry['sha256']:
            raise EvaluationAccessError('live asset drift before access: '+role)
    if manifest['environment']!=environment_inventory(): raise EvaluationAccessError('Python/dependency package bytes drift')
    if 'csmar_directory' in manifest:
        from .csmar_loader import CSMAR_DIR
        if str(Path(CSMAR_DIR).resolve())!=manifest['csmar_directory']:
            raise EvaluationAccessError('CSMAR source directory drift')
    ledger=EvaluationAccessLedger(manifest['central_ledger_path'])
    state=ledger.state(manifest['contract_sha256'])
    if state['bundle']!=manifest['sha256']: raise EvaluationAccessError('central ledger execution identity mismatch')
    return manifest,ledger


def preflight_calendar(calendar,*,today,minimum=REQUIRED_DATES,horizon=5):
    ix=pd.DatetimeIndex(calendar)
    if ix.has_duplicates or not ix.is_monotonic_increasing: raise ValueError('invalid source calendar')
    post=ix[(ix.date>=FIRST_ALLOWED)&(ix.date<=today)]
    return {'ready':len(post)>=minimum+horizon,'available_sessions':len(post),'required_sessions':minimum+horizon}


def _verify_snapshot(root,manifest):
    snap=verified(root/'input_snapshot'/'manifest.json')
    if snap['bundle_sha256']!=manifest['sha256']: raise EvaluationAccessError('snapshot bundle mismatch')
    for name,digest in snap['files'].items():
        if sha(root/'input_snapshot'/name)!=digest: raise EvaluationAccessError('frozen evaluation input modified: '+name)
    return snap


def preflight(*,bundle_dir=BUNDLE,today=None):
    root=Path(bundle_dir); manifest,ledger=verify_bundle(root)
    contract=manifest['contract_sha256']
    clock=datetime.now(timezone.utc).astimezone(ZoneInfo('Asia/Shanghai'))
    today=today or clock.date()
    cutoff_day=today
    if today==clock.date() and (clock.hour,clock.minute)<(18,30):
        cutoff_day=today-timedelta(days=1)
    state=ledger.state(contract)
    if not state['snapshot'] and (root/'input_snapshot'/'manifest.json').exists():
        # Recover a crash after atomic input publication but before DB binding.
        snap=_verify_snapshot(root,manifest)
        ledger.bind_snapshot(contract,manifest['sha256'],snap['sha256'])
        state=ledger.state(contract)
    if state['snapshot']:
        snap=_verify_snapshot(root,manifest)
        if state['snapshot']!=snap['sha256']: raise EvaluationAccessError('central snapshot identity mismatch')
        return {'status':'READY_BOUND_SNAPSHOT','snapshot_sha256':snap['sha256'],'state':state['state'],'scoring_performed':False}
    if today<FIRST_ALLOWED:
        result={'status':'WAITING_FIRST_FORWARD_DATE','today':today.isoformat(),'scoring_performed':False,'claim_created':False}
        ledger.note(contract,'PREFLIGHT_WAITING',result); return result
    try:
        if shutil.disk_usage(root).free<manifest['minimum_free_bytes']:
            raise EvaluationAccessError('insufficient free disk for fixed evaluation')
        probe=root/f'.write_probe_{uuid.uuid4().hex}'
        with probe.open('x') as f: f.write('probe'); f.flush(); os.fsync(f.fileno())
        probe.unlink()
        # Column-pruned source scan establishes maturity without opening prices.
        from .csmar_loader import CSMAR_DIR
        raw_dates=[]
        for p in sorted((Path(CSMAR_DIR)/'TRD_Dalyr').glob('*.parquet')):
            if p.name[:4].isdigit() and int(p.name[:4])<FIRST_ALLOWED.year: continue
            frame=pd.read_parquet(p,columns=['Trddt'])
            raw_dates.extend(pd.to_datetime(frame['Trddt'],errors='raise').drop_duplicates().tolist())
        calendar=pd.DatetimeIndex(sorted(set(raw_dates)))
        readiness=preflight_calendar(calendar,today=cutoff_day)
        if not readiness['ready']:
            result={'status':'WAITING_MATURE_DATA',**readiness,'scoring_performed':False,'claim_created':False}
            ledger.note(contract,'PREFLIGHT_WAITING',result); return result
        ledger.note(contract,'PREFLIGHT_INPUT_COVERAGE_BEGIN',{'raw_values_read_for_coverage':True,'returns_or_scores_computed':False})
        from .pit_data import get_panel
        from .tsfresh_abcd import build_causal_windows
        cfg=manifest['config']['data']; codes=manifest['codes']
        pit=get_panel(FIELDS,end=cutoff_day.isoformat(),**manifest['pit_query'])
        if not pit.metadata.get('source_manifest_anchor'): raise EvaluationAccessError('CSMAR source version missing')
        panels={field:pit.field(field).loc[:,codes] for field in FIELDS}
        calendar=pd.DatetimeIndex(panels['close'].index)
        possible=calendar[calendar.date>=FIRST_ALLOWED][:-5]
        _,sample_map=build_causal_windows(panels,asof_dates=possible,lookback=int(cfg['window_sessions']),minimum_observations=int(cfg['minimum_observations']))
        # Availability flags only: no return ratios, predictions, IC or P&L.
        close=panels['close']; known=close.gt(0)&np.isfinite(close)&close.shift(-5).gt(0)&np.isfinite(close.shift(-5))
        rows=close.index.get_indexer(pd.DatetimeIndex(sample_map['asof']))
        cols=close.columns.get_indexer(sample_map['security_id'].astype(str))
        finite=known.to_numpy()[rows,cols]
        counts=sample_map.loc[finite,'asof'].value_counts()
        eligible=pd.DatetimeIndex(counts[counts>=20].index).sort_values()
        if len(eligible)<REQUIRED_DATES:
            result={'status':'WAITING_VALID_SAMPLE_COVERAGE','eligible_dates':len(eligible),'required_dates':REQUIRED_DATES,
                    'scoring_performed':False,'claim_created':False}
            ledger.note(contract,'PREFLIGHT_WAITING',result); return result
        selected=eligible[:REQUIRED_DATES]
        validate_calendar(selected,eligible,verified_trading_calendar=calendar,verified_eligible_dates=eligible,today=today)
        # Copy only the predeclared first window and its label tail. Additional
        # available prices can never enter a recovery calculation.
        cutoff=calendar[calendar.get_loc(selected[-1])+5]
        target=root/'input_staging'/uuid.uuid4().hex
        target.mkdir(parents=True,exist_ok=False)
        files={}
        for field,frame in panels.items():
            p=target/f'{field}.parquet'; frame.loc[:cutoff].to_parquet(p); files[p.name]=sha(p)
        snap=write_new(target/'manifest.json',{'bundle_sha256':manifest['sha256'],'files':files,
            'selected_dates':selected.strftime('%Y-%m-%d').tolist(),'eligible_dates':eligible[eligible<=selected[-1]].strftime('%Y-%m-%d').tolist(),
            'calendar':calendar[calendar<=cutoff].strftime('%Y-%m-%d').tolist(),
            'source_metadata':pit.metadata,'frozen_at_utc':datetime.now(timezone.utc).isoformat(),
            'selection_has_no_model_scores':True,'raw_prices_read_for_coverage':True})
        # The fixed snapshot path appears only after every file and its manifest
        # are durable. Failed staging directories remain as technical evidence.
        target.rename(root/'input_snapshot')
        ledger.bind_snapshot(contract,manifest['sha256'],snap['sha256'])
        return {'status':'READY_BOUND_SNAPSHOT','snapshot_sha256':snap['sha256'],'state':'READY','scoring_performed':False}
    except Exception as exc:
        ledger.note(contract,'PREFLIGHT_TECHNICAL_ERROR',{'type':type(exc).__name__,'reason':str(exc),'claim_created':False})
        return {'status':'PREFLIGHT_BLOCKED','reason':f'{type(exc).__name__}: {exc}','scoring_performed':False,'claim_created':False}


def execute(compute,*,recover=False,bundle_dir=BUNDLE):
    root=Path(bundle_dir); ready=preflight(bundle_dir=root)
    if ready['status']!='READY_BOUND_SNAPSHOT': return ready
    manifest,ledger=verify_bundle(root); contract=manifest['contract_sha256']; snap=_verify_snapshot(root,manifest)
    state=ledger.state(contract)
    result_path=root/'result_checkpoint.json'
    if state['state']=='SEALED':
        result=verified(result_path)
        if result['sha256']!=state['result']: raise EvaluationAccessError('sealed checkpoint mismatch')
        return {'status':'ALREADY_SEALED','result_sha256':result['sha256']}
    if result_path.exists():
        result=verified(result_path)
        if result.get('bundle_sha256')!=manifest['sha256'] or result.get('snapshot_sha256')!=snap['sha256']:
            raise EvaluationAccessError('checkpoint input identity mismatch')
        if state['state']!='RESULT_GENERATED':
            # Crash between durable checkpoint and ledger event: recover the
            # exact attempt, then publish the existing bytes without computation.
            ledger.claim(contract,manifest['sha256'],snap['sha256'],recover=True)
            ledger.transition(contract,'OPEN_INPUTS',details={'checkpoint_recovery_only':True})
            ledger.transition(contract,'RESULT_GENERATED',result_sha256=result['sha256'])
        ledger.transition(contract,'SEAL',result_sha256=result['sha256'])
        return {'status':'SEALED_CHECKPOINT_WITHOUT_RECOMPUTE','result_sha256':result['sha256']}
    attempt=ledger.claim(contract,manifest['sha256'],snap['sha256'],recover=recover)
    phase='CLAIMED'
    try:
        ledger.transition(contract,'OPEN_INPUTS',details={'attempt':attempt,'snapshot_sha256':snap['sha256']})
        phase='INPUTS_OPENED'
        result=compute(manifest,snap,root)
        phase='SCORES_COMPUTED'
        computed_hash=content_hash(result)
        prior_hash=ledger.computation_digest(contract)
        if prior_hash and prior_hash!=computed_hash:
            raise EvaluationAccessError('recovery result differs from the earlier computed result')
        ledger.note(contract,'SCORES_COMPUTED',{'payload_sha256':computed_hash,'attempt':attempt})
        # Environment/source must still match before a result is sealed.
        verify_bundle(root)
        checkpoint=write_checkpoint(result_path,{'bundle_sha256':manifest['sha256'],'snapshot_sha256':snap['sha256'],
            'attempt':attempt,'result':result,'generated_at_utc':datetime.now(timezone.utc).isoformat()})
        phase='CHECKPOINT_DURABLE'
        ledger.transition(contract,'RESULT_GENERATED',result_sha256=checkpoint['sha256'])
        ledger.transition(contract,'SEAL',result_sha256=checkpoint['sha256'])
        return {'status':'SEALED','result_sha256':checkpoint['sha256'],'evaluation_status':result['status']}
    except BaseException as exc:
        state=ledger.state(contract)
        if state['state'] in ('CLAIMED','INPUTS_OPENED'):
            ledger.transition(contract,'TECHNICAL_FAILURE',details={'type':type(exc).__name__,'reason':str(exc),
                'recovery':'same frozen inputs and code only','attempt':attempt,'phase':phase})
        raise
