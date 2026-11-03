import hashlib,json
from pathlib import Path
import pandas as pd
import pytest
from certalpha.evaluation_protocol import content_hash
from certalpha.label_receipts import check_label_receipts
from certalpha.tax_cash_receipts import tax_debit_actions
from certalpha.portfolio_execution import run_portfolio_execution
from certalpha.trade_journal import validate_journal
from test_portfolio_execution_layer import _panel


def test_source_bound_receipt_requires_actual_arrival(tmp_path):
    source=tmp_path/'source';source.write_text('test dependency')
    expected={'sample_id':'a|2026-10-27|600036','contract_sha256':'contract','signal_sha256':'signal',
              'interval_end_at':'2026-10-29T15:00:00+08:00'}
    r={**expected,'computed_at':'2026-10-29T18:00:00+08:00','available_at':'2026-10-29T18:01:00+08:00',
       'dependency_available_at':['2026-10-29T17:00:00+08:00'],
       'source_files_sha256':{str(source):hashlib.sha256(source.read_bytes()).hexdigest()}}
    r['sha256']=content_hash(r)
    receipt=tmp_path/(hashlib.sha256(expected['sample_id'].encode()).hexdigest()+'.json')
    receipt.write_text(json.dumps(r),encoding='utf8')
    def check(t):return check_label_receipts(tmp_path,expected_samples=[expected],evaluation_at=t)
    assert check('2026-10-29T17:30:00+08:00')['status']=='BLOCKED'
    assert check('2026-10-29T18:02:00+08:00')['status']=='READY'
    source.write_text('changed')
    assert check('2026-10-29T18:02:00+08:00')['status']=='BLOCKED'


def test_missing_label_receipts_never_become_zero(tmp_path):
    r=check_label_receipts(tmp_path,expected_samples=[{'sample_id':'x'}],evaluation_at='2026-10-29T18:00:00+08:00')
    assert r['status']=='BLOCKED' and r['missing']==['x'] and not r['labels_replaced']


@pytest.fixture
def debit(tmp_path):
    p=tmp_path/'broker-receipt';p.write_text('synthetic test receipt')
    return {'receipt_id':'r1','account_id':'synthetic-account','liability_id':'liability1',
            'instrument':'600036','amount_cents':500,
            'source_ref':str(p),'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
            'debited_at':'2022-01-05T08:30:00+08:00','known_at':'2022-01-05T09:00:00+08:00'}


def test_tax_debit_survives_sale_of_security_and_reconciles_cash(debit):
    s,p=_panel(n_days=12,n_stocks=2)
    result=run_portfolio_execution(s,p,corporate_actions=[],top_n=1,
        tax_debit_rows=[debit],tax_account_id='synthetic-account')
    validate_journal(result['trade_journal'])
    day=next(d for d in result['trade_journal']['days'] if d['exec_date']=='2022-01-05')
    assert day['cash_row']['corp_actions_cents']==-500
    assert day['corp_actions_applied'][0]['qty']==0
    assert day['corp_actions_applied'][0]['kind']=='TAX_DEBIT'


def test_receipt_duplicate_and_wrong_account_block(debit):
    with pytest.raises(ValueError,match='different account'):tax_debit_actions([debit],account_id='other')
    with pytest.raises(ValueError,match='duplicate'):tax_debit_actions([debit,debit],account_id='synthetic-account')


def test_intraday_debit_not_moved_to_next_open(debit):
    debit['debited_at']='2022-01-05T10:00:00+08:00';debit['known_at']='2022-01-05T10:01:00+08:00'
    with pytest.raises(ValueError,match='intraday'):tax_debit_actions([debit],account_id='synthetic-account')


def test_formal_worker_stops_before_stats_without_receipts(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from certalpha import forward_worker as fw
    from certalpha import frozen_campaign as fc
    class AfterClose:
        @classmethod
        def now(cls,tz=None):
            return pd.Timestamp('2026-10-30T18:00:00+08:00').to_pydatetime()
    monkeypatch.setattr(fw,'datetime',AfterClose)
    dates=pd.bdate_range('2022-01-03',periods=8)
    contract={'sha256':'c','start_date':'2022-01-03'}
    method={'sha256':'m','contract_sha256':'c','code_inventory':{},
            'first_signal_date':'2022-01-03','signal_session_count':3,'label_horizon_sessions':1}
    signal={'sha256':'s','candidates':{'factor':{'600036':1.}}}
    monkeypatch.setattr(fw,'load_contract',lambda _:contract)
    monkeypatch.setattr(fw,'code_inventory',lambda _: {})
    monkeypatch.setattr(fw,'_verified',lambda p:method if p.name=='worker_method_v2.json' else signal)
    monkeypatch.setattr(fc,'_load_inputs',lambda *a:(SimpleNamespace(data=pd.DataFrame(index=dates)),{}))
    result=fw.evaluate_mature_window(tmp_path)
    assert result['status']=='WAITING_FOR_LABEL_RECEIPTS'
    assert result['new_results']==0 and not (tmp_path/'final_evaluation').exists()
