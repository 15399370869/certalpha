import pytest
from certalpha.production_anomalies import audit_rows, require_report, ProductionDataBlocked

def check(rows, kind='market_state', **kwargs):
    return audit_rows(rows,kind=kind,source='fixture/snapshot',source_sha256='a'*64,
        start='2026-11-02',end='2026-11-02',**kwargs)

def state(**kwargs):
    return dict(instrument='000001',date='2026-11-02',limit_status=0,**kwargs)

def test_unknown_limit_is_not_unlimited_and_has_full_disposition():
    row=state();row['limit_status']=None
    report=check([row])
    assert report['status']=='BLOCKED'
    item=report['anomalies'][0]
    assert item['reason_code']=='LIMIT_STATE_UNKNOWN'
    assert item['source_ref'] and item['source_sha256']=='a'*64
    assert item['effective_start']==item['effective_end']=='2026-11-02'
    assert item['action']=='QUARANTINE_AND_STOP_AFFECTED_TASK'
    with pytest.raises(ProductionDataBlocked):require_report(report)

@pytest.mark.parametrize('value',[None,'False',99,float('nan')])
def test_unrecognized_status_never_passes(value):
    row=state();row['limit_status']=value
    assert check([row])['status']=='BLOCKED'

def test_legacy_ipo_identity_is_quarantined_not_guessed():
    row=state();row['instrument']='730001'
    assert 'SECURITY_ID_UNRESOLVED' in {a['reason_code'] for a in check([row])['anomalies']}

def test_expired_single_day_ruling_cannot_override_unknown():
    row=state();row['limit_status']=None;row['ruling']={'status':'PASS','date':'2026-11-01'}
    assert check([row])['status']=='BLOCKED'

def test_cash_zero_is_distinct_from_missing_share_leg():
    row=dict(instrument='000001',date='2026-11-02',cash=0,split_numerator=1,split_denominator=1)
    assert check([row],kind='corporate_action')['status']=='OBSERVED_RULES_PASS'
    row['split_numerator']=None
    assert 'CORPORATE_ACTION_INCOMPLETE' in {a['reason_code'] for a in check([row],kind='corporate_action')['anomalies']}

def test_normal_observation_and_outside_interval():
    assert check([state()])['status']=='OBSERVED_RULES_PASS'
    row=state();row['date']='2026-11-03'
    assert check([row])['status']=='BLOCKED'

def test_empty_or_duplicate_scope_cannot_pass():
    assert check([])['status']=='BLOCKED'
    assert check([state(),state()])['status']=='BLOCKED'

def test_supported_shape_is_not_listing_qualification_and_legacy_ipo_blocks():
    row=state();row['instrument']='302132'
    assert check([row])['status']=='OBSERVED_RULES_PASS'
    row['instrument']='730001'
    assert check([row])['reason_counts']['SECURITY_ID_UNRESOLVED']==1
    row['instrument']='000001.SH'
    assert check([row])['status']=='BLOCKED'

def test_conflicting_limits_cannot_hide_behind_valid_scalar():
    assert 'LIMIT_STATE_CONFLICT' in check([state(is_limit_up=True,is_limit_down=True)])['reason_counts']

def test_execution_loaders_use_same_rule_before_materializing_bars(tmp_path,monkeypatch):
    from datetime import date
    from certalpha import execution_adapter as adapter
    source=tmp_path/'source.json';source.write_text('[]')
    monkeypatch.setattr(adapter,'_resolve_entry',lambda *a,**kw:({'fields_required':[]},source))
    monkeypatch.setattr(adapter,'_read_rows',lambda *a:[{'instrument':'000001','trade_date':'2026-11-02'}])
    with pytest.raises(ProductionDataBlocked) as exc:
        adapter.load_bars({},allowed_roots=[tmp_path],cutoff=date(2026,11,2))
    assert exc.value.report['reason_counts']=={'LIMIT_STATE_UNKNOWN':1}
    monkeypatch.setattr(adapter,'_read_rows',lambda *a:[{'instrument':'000001','ex_date':'2026-11-02','cash_dividend_per_share_adjustment':0}])
    with pytest.raises(ProductionDataBlocked) as exc:
        adapter.load_corporate_actions({},allowed_roots=[tmp_path],cutoff=date(2026,11,2))
    assert exc.value.report['reason_counts']=={'CORPORATE_ACTION_INCOMPLETE':1}
    monkeypatch.setattr(adapter,'_read_rows',lambda *a:[])
    with pytest.raises(ProductionDataBlocked) as exc:
        adapter.load_corporate_actions({},allowed_roots=[tmp_path],cutoff=date(2026,11,2))
    assert exc.value.report['reason_counts']=={'COVERAGE_UNKNOWN':1}

def test_strict_settlement_uses_same_missing_leg_rule():
    from certalpha.strict_execution_inputs import SettlementBook
    row={'instrument':'000001','ex_date':'2026-11-02','cash_dividend_per_share':0,'source_ref':'fixture'}
    with pytest.raises(ProductionDataBlocked) as exc:SettlementBook([row],'2026-11-01')
    assert 'CORPORATE_ACTION_INCOMPLETE' in exc.value.report['reason_counts']

