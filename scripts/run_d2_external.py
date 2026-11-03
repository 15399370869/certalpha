"""External-source D2: freeze -> preflight -> prepare -> train -> shadow predict.

No action upgrades the legacy CSMAR models or grants trading admission.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from certalpha import d2_external_contract as dc
from certalpha import d2_factor_learning as learn
from certalpha.d2_input_assembly import predict_calendar_day
from certalpha.public_factor_catalog import file_sha, json_sha


def stamp():
    return datetime.now(timezone.utc).isoformat()


def freeze(a):
    from scripts.run_d2_factor_learning import load_pack
    manifest, pack = load_pack(a.legacy_inputs)
    try:
        contract = dc.make_contract(manifest, pack['stocks'].tolist(), pack['dates'].tolist())
        dc.verify_contract(contract)
        a.out.mkdir(parents=True, exist_ok=False)
        dc.write_new(a.out/'contract.json', contract)
        dc.write_new(a.out/'receipt.json', dict(contract_sha256=json_sha(contract),
            legacy_inputs=str(a.legacy_inputs.resolve()), feature_origin_sha256=file_sha(a.legacy_inputs/'manifest.json'),
            created_at=stamp(), old_model_compatibility=False))
    finally:
        pack.close()


def contract_for(a):
    c = dc.read(a.contract); dc.verify_contract(c)
    return c


def window(c, capture, day, *, train=False):
    if not train:
        from zoneinfo import ZoneInfo
        local = datetime.now(timezone.utc).astimezone(ZoneInfo('Asia/Shanghai'))
        if day > str(local.date()) or (day == str(local.date()) and local.hour < 18):
            raise dc.InputRejected([dict(type='SESSION_NOT_CLOSED', date=day)])
    plan, responses, _ = dc.load_capture(capture, c)
    cal = dc._table(responses['calendar.json'], ['calendar_date','is_trading_day'])
    sessions = cal.loc[cal.is_trading_day.eq('1'), 'calendar_date'].tolist()
    if train:
        dates = c['training_decision_dates']; last = sessions.index(dates[-1])
        extra = sessions[last+1:last+1+c['label_horizon']]
        if len(extra) != c['label_horizon'] or extra[-1] > c['max_label_date']:
            raise dc.InputRejected([dict(type='IMMATURE_OR_UNAUTHORIZED_LABELS')])
        return dates+extra
    if day not in sessions:
        raise dc.InputRejected([dict(type='MISSING_REQUESTED_SESSION', date=day)])
    # Full 20-day policy episode plus 20-day causal state history, with buffer.
    end = sessions.index(day)
    if end < 60:
        raise dc.InputRejected([dict(type='INSUFFICIENT_STATE_HISTORY')])
    return sessions[end-60:end+1]


def preflight(a):
    c = contract_for(a); reports = []
    for mode in ('training','daily'):
        try:
            dates = window(c, a.capture, a.day, train=mode == 'training')
            plan, responses, digest = dc.load_capture(a.capture, c)
            cal = dc._table(responses['calendar.json'], ['calendar_date','is_trading_day'])
            sessions = cal.loc[cal.is_trading_day.eq('1'), 'calendar_date'].tolist()
            pos = sessions.index(dates[0])-c['warmup_sessions']
            if pos < 0:
                raise dc.InputRejected([dict(type='INSUFFICIENT_WARMUP')])
            frames, eligibility, reasons, _ = dc.validate_market(c, plan, responses, sessions[pos], dates[-1])
            reports.append(dict(mode=mode, status='PASSED', capture_manifest_sha256=digest,
                first=sessions[pos], last=dates[-1], eligible_last=int(eligibility.iloc[-1].sum()),
                reason_counts={str(k):int(v) for k,v in reasons.stack().value_counts().items()}))
        except dc.InputRejected as exc:
            reports.append(dict(mode=mode, status='BLOCKED', issues=exc.issues))
    result = dict(schema='d2-external-preflight/v1', created_at=stamp(), contract_sha256=json_sha(c),
        capture_manifest_sha256=file_sha(a.capture/'manifest.json'), day=a.day, reports=reports,
        training_allowed=all(r['status']=='PASSED' for r in reports), prediction_published=False)
    a.out.mkdir(parents=True, exist_ok=False)
    dc.write_new(a.out/'report.json', result)
    print(json.dumps({k:v for k,v in result.items() if k!='reports'}), flush=True)
    if not result['training_allowed']:
        raise dc.InputRejected([dict(type='PREFLIGHT_BLOCKED', report=str(a.out/'report.json'))])


def prepare(a):
    c = contract_for(a)
    # Check the intended daily window before spending work on 455 features/fits.
    check = dc.read(a.preflight/'report.json')
    if (check.get('training_allowed') is not True or check['contract_sha256'] != json_sha(c)
        or check['capture_manifest_sha256'] != file_sha(a.capture/'manifest.json')):
        raise dc.InputRejected([dict(type='PREFLIGHT_NOT_APPROVED_FOR_INPUTS')])
    dates = window(c, a.capture, None, train=True)
    pack, frames, _, evidence = dc.assemble_capture(c, a.capture, dates)
    n = len(c['training_decision_dates']); close = frames['close'].loc[dates]
    opening = frames['open'].loc[dates]
    pack['y'] = (close.shift(-c['label_horizon'])/close-1).to_numpy(np.float32)
    pack['returns'] = (opening.shift(-2)/opening.shift(-1)-1).to_numpy(np.float32)
    for key in ('x','eligible','states','dates','y','returns'):
        pack[key] = pack[key][:n]
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(a.out/'panels.npz', **pack)
    dc.write_new(a.out/'data_contract.json', c)
    dc.write_new(a.out/'00_input_plan.json', dict(scope='EXTERNAL_EXPLORATORY_DEVELOPMENT',
        independent_evaluation=False, evidence=evidence, labels_end=dates[-1],
        training_decision_dates=c['training_decision_dates'], created_at=stamp()))
    origin = c['feature_spec']
    manifest = {k:origin[k] for k in ('schema','status','features','public_count','mined_count','exclusions')}
    fc = dict(origin['feature_contract'], data_contract_sha256=json_sha(c))
    manifest.update(feature_contract=fc, feature_contract_sha256=json_sha(fc),
        data_contract_sha256=json_sha(c), scope='EXTERNAL_EXPLORATORY_DEVELOPMENT',
        panel_sha256=file_sha(a.out/'panels.npz'), plan_sha256=file_sha(a.out/'00_input_plan.json'),
        raw_data_manifest_sha256=evidence['capture_manifest_sha256'],
        training_market_fingerprint=evidence['market_fingerprint'],
        formula_origin_manifest_sha256=json_sha(origin),
        provenance_note='legacy feature metadata is formula provenance only; all numeric fields are rebuilt from external capture')
    dc.write_new(a.out/'manifest.json', manifest)
    print(json.dumps(dict(status='READY_EXTERNAL_DEVELOPMENT', evidence=evidence)), flush=True)


def verified_inputs(path):
    from scripts.run_d2_factor_learning import load_pack
    c = dc.read(path/'data_contract.json'); dc.verify_contract(c)
    manifest, pack = load_pack(path)
    if (manifest.get('data_contract_sha256') != json_sha(c)
        or manifest['feature_contract'].get('data_contract_sha256') != json_sha(c)
        or pack['stocks'].tolist() != c['stocks'] or pack['dates'].tolist() != c['training_decision_dates']):
        pack.close()
        raise dc.InputRejected([dict(type='TRAINING_DATA_CONTRACT_MISMATCH')])
    return c, manifest, pack


def train(a):
    from scripts.run_d2_factor_learning import run
    c, manifest, pack = verified_inputs(a.inputs); pack.close()
    config = dc.read(a.protocol)
    fixed = dc.read(ROOT/'profiles/pku_certalpha/d2_factor_learning_v1.json')
    if config != fixed or config['horizon'] != c['label_horizon']:
        raise dc.InputRejected([dict(type='UNREGISTERED_TRAINING_PROTOCOL')])
    run(a)
    report = dc.read(a.out/'report.json')
    expected = {f'p{p}_s{s}_f{f}' for p in config['pool_seeds'] for s in config['seeds'] for f in range(config['folds'])}
    models = {p.parent.name:dict(path=str(p.resolve()), sha256=file_sha(p)) for p in a.out.glob('*/model.json')}
    if report['failed_jobs'] or set(models) != expected:
        raise dc.InputRejected([dict(type='INCOMPLETE_TRAINING_MATRIX')])
    dc.write_new(a.out/'registry.json', dict(schema='d2-external-model-registry/v1', created_at=stamp(),
        models=models, protocol=config, contract_sha256=json_sha(c),
        input_manifest_sha256=file_sha(a.inputs/'manifest.json'), inputs=str(a.inputs.resolve()),
        code_sha256=learn.model_digest(), production_use_allowed=False,
        scope='EXTERNAL_DEVELOPMENT_SHADOW_ONLY', selection='all predeclared cells; no performance-based promotion'))


def predict(a):
    registry_digest = file_sha(a.registry)
    registry = dc.read(a.registry)
    if registry.get('schema') != 'd2-external-model-registry/v1':
        raise dc.InputRejected([dict(type='NOT_AN_EXTERNAL_MODEL_REGISTRY')])
    inputs = Path(registry['inputs'])
    c, manifest, training = verified_inputs(inputs); training.close()
    if (registry['contract_sha256'] != json_sha(c) or registry['code_sha256'] != learn.model_digest()
        or registry['input_manifest_sha256'] != file_sha(inputs/'manifest.json')):
        raise dc.InputRejected([dict(type='MODEL_TRAINING_BINDING_CHANGED')])
    train_dates = window(c,a.capture,None,train=True)
    plan,responses,_ = dc.load_capture(a.capture,c)
    calendar = dc._table(responses['calendar.json'],['calendar_date','is_trading_day'])
    grid = calendar.loc[calendar.is_trading_day.eq('1'),'calendar_date'].tolist()
    begin = grid.index(train_dates[0])-c['warmup_sessions']
    if begin < 0:
        raise dc.InputRejected([dict(type='INSUFFICIENT_TRAINING_REVISION_HISTORY')])
    raw,eligibility,_,_ = dc.validate_market(c,plan,responses,grid[begin],train_dates[-1])
    if dc.market_fingerprint(raw,eligibility) != manifest.get('training_market_fingerprint'):
        raise dc.InputRejected([dict(type='TRAINING_HISTORY_REVISED_RETRAIN_REQUIRED')])
    dates = window(c, a.capture, a.day)
    pack, _, sessions, evidence = dc.assemble_capture(c, a.capture, dates)
    config = registry['protocol']
    if config != dc.read(ROOT/'profiles/pku_certalpha/d2_factor_learning_v1.json'):
        raise dc.InputRejected([dict(type='MODEL_PROTOCOL_CHANGED')])
    expected = {f'p{p}_s{s}_f{f}' for p in config['pool_seeds'] for s in config['seeds'] for f in range(config['folds'])}
    if set(registry['models']) != expected:
        raise dc.InputRejected([dict(type='INCOMPLETE_MODEL_ROSTER')])
    predictions = {}
    for ident, entry in registry['models'].items():
        path = Path(entry['path'])
        if file_sha(path) != entry['sha256']:
            raise dc.InputRejected([dict(type='MODEL_HASH_CHANGED', model=ident)])
        model = dc.read(path)
        if model['id'] != ident or model['config'] != config:
            raise dc.InputRejected([dict(type='MODEL_METADATA_MISMATCH', model=ident)])
        output = predict_calendar_day(pack, model, manifest, a.day, sessions)
        columns = [c['stocks'].index(s) for s in model['stocks']]
        active = pack['eligible'][-1, columns]
        if active.sum() < config['top_k'] or set(output['scores']) != set(learn.METHODS):
            raise dc.InputRejected([dict(type='INSUFFICIENT_ELIGIBLE_STOCKS_OR_METHODS', model=ident)])
        scores = {}
        for method, values in output['scores'].items():
            if values.shape != active.shape or not np.isfinite(values[active]).all() or np.isfinite(values[~active]).any():
                raise dc.InputRejected([dict(type='INVALID_PREDICTION_MASK', model=ident, method=method)])
            scores[method] = [float(v) if ok else None for v,ok in zip(values, active)]
        predictions[ident] = dict(stocks=model['stocks'], eligible=active.tolist(), scores=scores,
                                 policy_episode_start=output['policy_episode_start'])
    # Recheck the complete input chain immediately before publication.
    dc.verify_contract(c)
    _,_,capture_digest = dc.load_capture(a.capture,c)
    if (capture_digest != evidence['capture_manifest_sha256'] or file_sha(a.registry) != registry_digest
        or file_sha(inputs/'manifest.json') != registry['input_manifest_sha256']
        or any(file_sha(Path(v['path'])) != v['sha256'] for v in registry['models'].values())):
        raise dc.InputRejected([dict(type='INPUT_CHANGED_DURING_PREDICTION')])
    result = dict(schema='d2-external-shadow-prediction/v1', day=a.day, evidence=evidence,
        registry_sha256=registry_digest, predictions=predictions, prediction_published=True,
        publication_scope='SHADOW_ONLY', production_use_allowed=False, independent_evaluation=False)
    # Publish the entire day with one atomic rename, never partial model outputs.
    # Existing successful day is immutable; conflicting replays must use a new run.
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out/(a.day+'.json')
    if target.exists():
        if dc.read(target) != result:
            raise dc.InputRejected([dict(type='PUBLISHED_DAY_CONFLICT')])
        return
    import uuid
    tmp = a.out/(a.day+'.'+uuid.uuid4().hex+'.tmp')
    try:
        dc.write_new(tmp, result)
        # Windows rename refuses overwrites; on POSIX a hard link provides the
        # same no-replace atomic publication guarantee.
        if os.name == 'nt':
            os.rename(tmp, target)
        else:
            os.link(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    print(json.dumps(dict(status='PUBLISHED_SHADOW', day=a.day, sha256=file_sha(target))), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['freeze','preflight','prepare','train','predict'])
    for name in ('legacy-inputs','contract','capture','preflight','inputs','registry'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--day')
    p.add_argument('--protocol', type=Path, default=ROOT/'profiles/pku_certalpha/d2_factor_learning_v1.json')
    a = p.parse_args()
    required = dict(freeze=['legacy_inputs'], preflight=['contract','capture','day'],
        prepare=['contract','capture','preflight'], train=['inputs'], predict=['registry','capture','day'])
    for name in required[a.action]:
        if getattr(a, name) is None: p.error('--'+name.replace('_','-')+' is required')
    try:
        globals()[a.action](a)
    except Exception as exc:
        # Failure log is outside the successful publication namespace.
        logdir = a.out.parent/(a.out.name+'_errors'); logdir.mkdir(parents=True, exist_ok=True)
        import uuid
        log = logdir/(uuid.uuid4().hex+'.json')
        dc.write_new(log, dict(action=a.action, date=a.day, created_at=stamp(),
            status='BLOCKED', prediction_published=False, exception=type(exc).__name__,
            reason=str(exc), issues=getattr(exc,'issues',[])))
        print(json.dumps(dict(status='BLOCKED', error_log=str(log), reason=str(exc)),ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)


if __name__ == '__main__':
    main()
