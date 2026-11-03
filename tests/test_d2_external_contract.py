import copy
import json
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from certalpha import d2_external_contract as dc
from scripts import run_d2_external as runner


@pytest.fixture
def market():
    days = pd.date_range('2019-01-01','2019-06-30')
    sessions = days[days.dayofweek < 5].strftime('%Y-%m-%d').tolist()
    stocks = ['000010','600012']
    feature = dict(public_count=1, features=[dict(feature_id='f1',expression='$close')],
        feature_contract=dict(feature_ids=['f1']), feature_contract_sha256='origin')
    c = dc.make_contract(feature, stocks, sessions[30:90])
    plan = dict(provider='baostock', stocks=stocks, start='2019-01-01',end='2019-06-30')
    def response(endpoint, params, columns, rows):
        return dict(provider='baostock',endpoint=endpoint,parameters=params, columns=columns,rows=rows,
                    error_code='0',error_msg='',received_at='2019-07-01T00:00:00+00:00')
    r = {'calendar.json':response('query_trade_dates',dict(start_date=plan['start'],end_date=plan['end']),
        ['calendar_date','is_trading_day'],[[str(d.date()),str(int(d.dayofweek<5))] for d in days]),
         'basic.json':response('query_stock_basic',dict(stocks=stocks),['code','ipoDate','outDate','type','status'],
             [['sz.000010','2000-01-01','','1','1'],['sh.600012','2000-01-01','','1','1']])}
    for stock in stocks:
        symbol = ('sh.' if stock.startswith('6') else 'sz.')+stock
        params = dict(code=symbol,fields='date,code,open,high,low,close,volume,amount,tradestatus,isST',
            start_date=plan['start'],end_date=plan['end'],frequency='d',adjustflag='3')
        r[stock+'_bars.json'] = response('query_history_k_data_plus',params,
            ['date','code','open','high','low','close','volume','amount','tradestatus','isST'],
            [[d,symbol,'10','12','9','11','1000','11000','1','0'] for d in sessions])
        r[stock+'_adjust.json'] = response('query_adjust_factor',dict(code=symbol,start_date='1990-01-01',end_date=plan['end']),
            ['code','dividOperateDate','backAdjustFactor'],[[symbol,sessions[50],'2']])
    return c,plan,r,sessions


def saved(tmp_path, market):
    c,plan,responses,_ = market
    path = tmp_path/'capture'; path.mkdir()
    dc.write_new(path/'plan.json',plan)
    for name,r in responses.items(): dc.write_new(path/name,dict(payload=r,sha256=dc.json_sha(r)))
    dc.write_new(path/'manifest.json',dict(plan_sha256=dc.file_sha(path/'plan.json'),
        files={p.name:dc.file_sha(p) for p in path.glob('*.json')}))
    return path


def validate(market):
    c,p,r,s = market
    return dc.validate_market(c,p,r,s[30],s[90])


def test_prices_adjusted_but_volume_not_adjusted_and_no_future_event(market):
    raw,e,reason,_ = validate(market); s=market[3]
    assert raw['close'].loc[s[49],'000010'] == 11
    assert raw['close'].loc[s[50],'000010'] == 22
    assert raw['volume'].eq(1000).all().all()
    assert raw['amount'].eq(11000).all().all()
    assert e.all().all() and reason.eq('TRADING').all().all()


@pytest.mark.parametrize('kind',['missing','duplicate','nan_price','negative_volume','zero_turnover','bad_ohlc','unknown_status','wrong_adjust','wrong_symbol','bad_factor','duplicate_factor','missing_calendar','unknown_lifecycle'])
def test_corrupt_market_fails_closed(market,kind):
    c,p,r,s=market; bars=r['000010_bars.json']; row=bars['rows'][40]
    if kind=='missing': del bars['rows'][40]
    elif kind=='duplicate': bars['rows'].insert(40,copy.deepcopy(row))
    elif kind=='nan_price': row[5]='NaN'
    elif kind=='negative_volume': row[6]='-1'
    elif kind=='zero_turnover': row[7]='0'
    elif kind=='bad_ohlc': row[3]='1'
    elif kind=='unknown_status': row[8]=''
    elif kind=='wrong_adjust': bars['parameters']['adjustflag']='1'
    elif kind=='wrong_symbol': row[1]='sz.000011'
    elif kind=='bad_factor': r['000010_adjust.json']['rows'][0][2]='NaN'
    elif kind=='duplicate_factor': r['000010_adjust.json']['rows'] *= 2
    elif kind=='missing_calendar': del r['calendar.json']['rows'][40]
    elif kind=='unknown_lifecycle': r['basic.json']['rows'][0][4]='0'
    with pytest.raises(dc.InputRejected): validate(market)


def test_absence_never_becomes_suspension(market):
    del market[2]['000010_bars.json']['rows'][40]
    with pytest.raises(dc.InputRejected) as err: validate(market)
    assert err.value.issues[0]['type']=='MISSING_DAILY_STATUS_OR_BAR'
    assert market[3][40] in err.value.issues[0]['dates']


def test_explicit_suspension_and_delisting_are_auditable(market):
    c,p,r,s=market
    r['000010_bars.json']['rows'][40][8]='0'
    r['basic.json']['rows'][1][2]=s[70]; r['basic.json']['rows'][1][4]='0'
    r['600012_bars.json']['rows']=r['600012_bars.json']['rows'][:70]
    raw,e,reasons,_=validate(market)
    assert not e.loc[s[40],'000010'] and reasons.loc[s[40],'000010']=='SUSPENDED'
    assert not e.loc[s[70],'600012'] and reasons.loc[s[70],'600012']=='DELISTED'
    assert pd.isna(raw['close'].loc[s[70],'600012'])


def test_no_independent_claim_and_implementation_binding(market):
    c=market[0]; dc.verify_contract(c)
    assert not c['production_use_allowed']
    c['implementation']['certalpha/d2_factor_learning.py']='other'
    with pytest.raises(dc.InputRejected,match='IMPLEMENTATION_CHANGED'): dc.verify_contract(c)


def test_semantics_and_universe_cannot_drift(market):
    c=market[0]; c['units']['volume']='adjusted_volume'
    with pytest.raises(dc.InputRejected,match='SEMANTICS'): dc.verify_contract(c)


def test_source_receipts_and_payload_integrity(tmp_path,market):
    path=saved(tmp_path,market)
    dc.load_capture(path,market[0])
    (path/'000010_bars.json').write_text('{}')
    with pytest.raises(dc.InputRejected,match='SOURCE_HASH'): dc.load_capture(path,market[0])


def test_source_switch_and_missing_roster_rejected(tmp_path,market):
    market[1]['provider']='sina'; path=saved(tmp_path,market)
    with pytest.raises(dc.InputRejected,match='SOURCE_OR_ROSTER'): dc.load_capture(path,market[0])


def test_full_context_assembly_retained(tmp_path,market):
    path=saved(tmp_path,market); c=market[0]; dates=market[3][30:91]
    pack,_,_,ev=dc.assemble_capture(c,path,dates)
    assert pack['x'].shape==(61,2,1)
    assert pack['stocks'].tolist()==c['stocks']
    assert ev['input_validation']=='PASSED'
    assert ev['independent_evaluation'] is False


def test_training_guard_blocks_all_compute_when_daily_has_gap(tmp_path,market):
    c,p,r,s=market
    del r['000010_bars.json']['rows'][-1]
    path=saved(tmp_path,market); cp=tmp_path/'contract.json'; dc.write_new(cp,c)
    a=SimpleNamespace(contract=cp,capture=path,day=s[-1],out=tmp_path/'preflight')
    with pytest.raises(dc.InputRejected,match='PREFLIGHT_BLOCKED'): runner.preflight(a)
    report=dc.read(a.out/'report.json')
    assert not report['training_allowed'] and not report['prediction_published']
    assert report['reports'][1]['status']=='BLOCKED'


def test_future_session_and_training_label_boundary(tmp_path,market):
    path=saved(tmp_path,market)
    with pytest.raises(dc.InputRejected,match='SESSION_NOT_CLOSED'):
        runner.window(market[0],path,'2099-01-01')
    market[0]['max_label_date']='2019-03-01'
    with pytest.raises(dc.InputRejected,match='UNAUTHORIZED_LABELS'):
        runner.window(market[0],path,None,train=True)


def test_legacy_model_registry_never_publishes(tmp_path):
    registry=tmp_path/'registry.json'; dc.write_new(registry,dict(schema='old-csmar-registry'))
    a=SimpleNamespace(registry=registry,out=tmp_path/'published')
    with pytest.raises(dc.InputRejected,match='NOT_AN_EXTERNAL_MODEL'): runner.predict(a)
    assert not a.out.exists()


def publication_fixture(tmp_path,market,monkeypatch):
    c,p,r,s=market; capture=saved(tmp_path,market)
    # Test artifact construction is isolated from all real training and scores.
    inputs=tmp_path/'inputs'; inputs.mkdir()
    dc.write_new(inputs/'manifest.json',dict(test=True))
    manifest=dict(feature_contract=c['feature_spec']['feature_contract'])
    train_dates=runner.window(c,capture,None,train=True)
    first=s[s.index(train_dates[0])-c['warmup_sessions']]
    raw,eligible,_,_=dc.validate_market(c,p,r,first,train_dates[-1])
    manifest['training_market_fingerprint']=dc.market_fingerprint(raw,eligible)
    class Pack:
        def close(self): pass
    monkeypatch.setattr(runner,'verified_inputs',lambda path:(c,manifest,Pack()))
    config=dc.read(runner.ROOT/'profiles/pku_certalpha/d2_factor_learning_v1.json')
    config['top_k']=2
    original_read=dc.read
    monkeypatch.setattr(dc,'read',lambda p: config if Path(p).name=='d2_factor_learning_v1.json' else original_read(p))
    models={}
    for pool in config['pool_seeds']:
        for seed in config['seeds']:
            for fold in range(config['folds']):
                ident=f'p{pool}_s{seed}_f{fold}'; path=tmp_path/(ident+'.json')
                dc.write_new(path,dict(id=ident,config=config,stocks=c['stocks']))
                models[ident]=dict(path=str(path),sha256=dc.file_sha(path))
    reg=dict(schema='d2-external-model-registry/v1',inputs=str(inputs),models=models,protocol=config,
        contract_sha256=dc.json_sha(c),code_sha256=runner.learn.model_digest(),
        input_manifest_sha256=dc.file_sha(inputs/'manifest.json'))
    rp=tmp_path/'registry.json'; dc.write_new(rp,reg)
    def prediction(pack,model,manifest,day,sessions):
        return dict(scores={name:np.array([0.2,0.4]) for name in runner.learn.METHODS},policy_episode_start=s[-10])
    monkeypatch.setattr(runner,'predict_calendar_day',prediction)
    return SimpleNamespace(registry=rp,capture=capture,day=s[-1],out=tmp_path/'published'),reg


def test_atomic_complete_publication_and_idempotence(tmp_path,market,monkeypatch):
    a,reg=publication_fixture(tmp_path,market,monkeypatch)
    runner.predict(a); file=a.out/(a.day+'.json'); before=file.read_bytes()
    result=dc.read(file)
    assert len(result['predictions'])==18
    assert result['publication_scope']=='SHADOW_ONLY' and not result['production_use_allowed']
    runner.predict(a); assert file.read_bytes()==before
    assert not list(a.out.glob('*.tmp'))


def test_late_model_failure_leaves_no_partial_predictions(tmp_path,market,monkeypatch):
    a,reg=publication_fixture(tmp_path,market,monkeypatch)
    last=list(reg['models'].values())[-1]
    Path(last['path']).write_text('{}')
    with pytest.raises(dc.InputRejected,match='MODEL_HASH_CHANGED'): runner.predict(a)
    assert not a.out.exists()


def test_replay_conflict_does_not_replace_existing_day(tmp_path,market,monkeypatch):
    a,reg=publication_fixture(tmp_path,market,monkeypatch)
    a.out.mkdir(); target=a.out/(a.day+'.json'); dc.write_new(target,dict(existing=True))
    before=target.read_bytes()
    with pytest.raises(dc.InputRejected,match='PUBLISHED_DAY_CONFLICT'): runner.predict(a)
    assert target.read_bytes()==before


def test_changed_training_history_requires_retraining(tmp_path,market,monkeypatch):
    a,reg=publication_fixture(tmp_path,market,monkeypatch)
    old=runner.verified_inputs
    def changed(path):
        c,m,p=old(path); m['training_market_fingerprint']['close']='different'; return c,m,p
    monkeypatch.setattr(runner,'verified_inputs',changed)
    with pytest.raises(dc.InputRejected,match='TRAINING_HISTORY_REVISED'): runner.predict(a)
    assert not a.out.exists()


def test_collector_exhausted_retries_preserve_errors_without_circular_json(tmp_path,monkeypatch):
    import sys
    from scripts import collect_d2_external as collector
    legacy=tmp_path/'legacy'; legacy.mkdir()
    np.savez(legacy/'panels.npz',stocks=np.array(['000010']))
    out=tmp_path/'capture'; (out/'parts').mkdir(parents=True)
    class Failed:
        error_code='10002007'; error_msg='connection failed'; fields=['code']
    def query_stock_basic(**kwargs): return Failed()
    fake=SimpleNamespace(login=lambda:SimpleNamespace(error_code='0'),logout=lambda:None,
                         query_stock_basic=query_stock_basic)
    monkeypatch.setitem(sys.modules,'baostock',fake)
    monkeypatch.setattr(collector.time,'sleep',lambda seconds:None)
    monkeypatch.setattr(sys,'argv',['collector','--legacy-inputs',str(legacy),'--deps',str(tmp_path),
        '--out',str(out),'--end','2026-11-02','--resume','--worker-stock','000010'])
    with pytest.raises(RuntimeError,match='upstream request failed'): collector.main()
    failure=dc.read(out/'parts/basic_000010.json')['payload']
    assert failure['error_code']=='10002007' and len(failure['failed_attempts'])==3
    assert not (out/'manifest.json').exists()
