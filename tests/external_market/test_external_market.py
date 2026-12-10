"""Admission negatives and byte-bound offline replay, no live network."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from certalpha.external_market import (create_bundle, replay_bundle, evaluate_bundle,
    dump, content_hash, decode_capture, protocol, validate_plan, STATES,normalize_baostock_dividends)


def inputs(tmp_path):
    plan={'schema':'certalpha.external-market-plan/v1','scope':'EXPLORATORY_STAGING',
          'query_asof':'2026-10-30T23:00:00+08:00','securities':['688001.SH'],
          'dates':['2026-10-29','2026-10-30'], 'sources':{
              s:{'frequency':'daily','expected_dates':['2026-10-29','2026-10-30'],'adjustment':'raw'}
              for s in ('DSA_TENCENT','DSA_BAOSTOCK')}}
    captures=[]
    for source in plan['sources']:
        path=tmp_path/(source+'.csv')
        path.write_text('date,open,high,low,close,volume,amount\n2026-10-29,10,11,9,10,100,1000\n2026-10-30,10,11,9,10,100,1000\n')
        captures.append(dict(path=str(path),source=source,security_id='688001.SH',format='daily_standard_csv',endpoint='fixture',capture_level='sdk_return',retrieved_at='2026-10-30T22:00:00+08:00',available_at='2026-10-30T22:00:00+08:00'))
    return plan,captures


def test_matching_values_never_admit_production(tmp_path):
    plan,caps=inputs(tmp_path)
    report=create_bundle(tmp_path/'run',plan,caps)
    assert report['history_coverage_complete']
    assert report['cross_validation']['status']=='PASS'
    assert report['state_and_corporate_evidence']['state_missing_cells']==2*len(STATES)
    assert report['complete_PIT']=='NOT_CERTIFIED'
    assert report['status']=='STAGED_BLOCKED'
    assert report['production_use_allowed'] is False
    assert replay_bundle(tmp_path/'run')['status']=='REPLAY_MATCH'


def test_daily_st_rechecked_against_native_rows(tmp_path):
    plan,caps=inputs(tmp_path)
    plan['sources']['BAOSTOCK_NATIVE']=plan['sources'].pop('DSA_BAOSTOCK')
    cap=caps[1];cap['source']='BAOSTOCK_NATIVE'
    Path(cap['path']).write_text('date,code,open,high,low,close,volume,amount,isST\n'
                                '2026-10-29,sh.688001,10,11,9,10,100,1000,1\n')
    capture=tmp_path/'states.json'
    state=dict(date='2026-10-29',security_id='688001.SH',is_st=True,available_at=cap['available_at'],
               vintage_kind='current_query',source_ref='Baostock query_history_k_data_plus')
    capture.write_text(json.dumps(dict(rows=[state])))
    evidence=[dict(kind='state_observations',path=str(capture))]
    r=create_bundle(tmp_path/'st',plan,caps,evidence=evidence)['state_and_corporate_evidence']
    assert r['baostock_daily_st']==dict(verified_security_days=1,unknown_security_days=1)
    assert r['state_pit_qualified_cells']==0
    state['is_st']=False
    capture.write_text(json.dumps(dict(rows=[state])))
    with pytest.raises(ValueError,match='isST missing or conflicting'):
        create_bundle(tmp_path/'conflict',plan,caps,evidence=evidence)


@pytest.mark.parametrize('target',['inputs/0000.csv','code_snapshot/external_market.py','protocol.json','plan.json','captures.json','runtime.json'])
def test_actual_bytes_are_verified(tmp_path,target):
    plan,caps=inputs(tmp_path);run=tmp_path/'run';create_bundle(run,plan,caps)
    with (run/target).open('a') as f:f.write(' ')
    with pytest.raises(ValueError,match='binding mismatch'):replay_bundle(run)


@pytest.mark.parametrize('field',['code_sha256','data_sha256','protocol_sha256'])
def test_well_formed_false_digest_rejected_even_when_manifest_resigned(tmp_path,field):
    plan,caps=inputs(tmp_path);run=tmp_path/'run';create_bundle(run,plan,caps)
    m=json.loads((run/'bindings.json').read_text());m[field]='0'*64
    m['sha256']=content_hash({k:v for k,v in m.items() if k!='sha256'});dump(run/'bindings.json',m)
    with pytest.raises(ValueError,match='false code/data/protocol'):evaluate_bundle(run)


def test_missing_date_and_field_remain_in_denominator(tmp_path):
    plan,caps=inputs(tmp_path)
    Path(caps[0]['path']).write_text('date,open,high,low,close,volume,amount\n2026-10-30,10,11,9,10,100,\n')
    report=create_bundle(tmp_path/'run',plan,caps)
    assert report['expected_security_days']==4
    assert report['complete_security_days']==2
    missing=[r for r in report['coverage'] if r['source']=='DSA_TENCENT']
    assert not any(missing[0]['present'].values())
    assert not missing[1]['present']['amount']


def test_same_upstream_wrappers_do_not_become_independent(tmp_path):
    plan,caps=inputs(tmp_path)
    # A second capture from the same wrapper is a duplicate, not a new vote.
    with pytest.raises(ValueError,match='duplicate source'):create_bundle(tmp_path/'run',plan,caps+[copy.deepcopy(caps[0])])


def test_conflict_is_quarantined(tmp_path):
    plan,caps=inputs(tmp_path)
    p=Path(caps[1]['path']);p.write_text(p.read_text().replace(',10,100,1000',',10.5,100,1000'))
    r=create_bundle(tmp_path/'run',plan,caps)
    assert r['cross_validation']['status']!='PASS'
    assert any(x['decision']=='DISAGREEMENT_QUARANTINED' for x in r['cross_validation']['comparisons'])


def test_backdated_current_query_rejected(tmp_path):
    plan,caps=inputs(tmp_path);caps[0]['available_at']='2026-10-29T15:00:00+08:00'
    with pytest.raises(ValueError,match='backdated'):create_bundle(tmp_path/'run',plan,caps)


def test_current_status_is_observed_but_not_historical_pit(tmp_path):
    plan,caps=inputs(tmp_path);e=tmp_path/'states.json'
    dump(e,{'rows':[{'security_id':'688001.SH','date':'2026-10-29','is_st':False,'is_suspended':False,'available_at':'2026-10-30T22:00:00+08:00','vintage_kind':'current_query','source_ref':'fixture'}]})
    r=create_bundle(tmp_path/'run',plan,caps,evidence=[{'kind':'state_observations','path':str(e)}])
    s=r['state_and_corporate_evidence']
    assert s['state_observed_cells']==2 and s['state_pit_qualified_cells']==0


def test_dividend_query_alone_is_not_complete_corporate_coverage(tmp_path):
    plan,caps=inputs(tmp_path);e=tmp_path/'ca.json'
    dump(e,{'coverage':[dict(security_id='688001.SH',start=plan['dates'][0],end=plan['dates'][-1],available_at='2026-01-01T00:00:00+08:00',source_ref='fixture',vintage_kind='official_filing',query_complete=True,event_types=['cash_dividend'])]})
    r=create_bundle(tmp_path/'run',plan,caps,evidence=[{'kind':'corporate_actions','path':str(e)}])
    assert r['state_and_corporate_evidence']['corporate_action_qualified_security_days']==0


def test_impossible_corporate_date_rejected(tmp_path):
    plan,caps=inputs(tmp_path);e=tmp_path/'ca.json'
    dump(e,{'events':[dict(event_id='x',security_id='688001.SH',record_date='2026-10-30',ex_date='2026-10-29',available_at='2026-01-01T00:00:00+08:00',source_ref='fixture')]})
    with pytest.raises(ValueError,match='record must precede'):create_bundle(tmp_path/'run',plan,caps,evidence=[{'kind':'corporate_actions','path':str(e)}])


def test_independent_same_capture_sina_reparse_and_mutation(tmp_path):
    plan,_=inputs(tmp_path);plan['dates']=['2026-10-30']
    plan['sources']={'EASY_SINA':{'frequency':'snapshot','expected_dates':plan['dates'],'adjustment':'raw'}}
    quote=tmp_path/'quote.json';wire=tmp_path/'wire.bin'
    dump(quote,{'sh688001':dict(date='2026-10-30',open=10,high=11,low=9,now=10,close=8,turnover=100,volume=1000)})
    fields=['name','10','8','10','11','9','0','0','100','1000']+['0']*20+['2026-10-30','15:00:00']
    wire.write_bytes(('var hq_str_sh688001="'+','.join(fields)+'";').encode())
    cap=dict(path=str(quote),wire_paths=[str(wire)],source='EASY_SINA',format='easy_sina_json',sdk_version='0.7.7',endpoint='fixture',capture_level='wire_response',retrieved_at='2026-10-30T22:00:00+08:00',available_at='2026-10-30T22:00:00+08:00')
    r=create_bundle(tmp_path/'good',plan,[cap]);assert r['same_source_parser_checks'][0]['status']=='PASS'
    assert decode_capture(quote,cap)[0][0]['close']==10 # yesterday close must not be mistaken for current
    q=json.loads(quote.read_text());q['sh688001']['now']=10.5;dump(quote,q)
    r=create_bundle(tmp_path/'bad',plan,[cap]);assert r['same_source_parser_checks'][0]['status']=='FAIL'


def test_tencent_star_units_require_pinned_version(tmp_path):
    f=tmp_path/'q.json'
    dump(f,{'sh688001':{'datetime':'2026-10-30 15:00:00','open':10,'high':11,'low':9,'now':10,'volume':763103400,'成交额(万)':123,'价格/成交量(手)/成交额':'10/7631034/76310340'}})
    cap={'source':'EASY_TENCENT','format':'easy_tencent_077_json','sdk_version':'0.7.7'}
    row,fixes=decode_capture(f,cap);assert row[0]['volume']==7631034 and row[0]['amount']==76310340 and fixes==1
    cap['sdk_version']='new'
    with pytest.raises(ValueError,match='pinned SDK'):decode_capture(f,cap)


def test_source_adapter_spoof_rejected(tmp_path):
    p,c=inputs(tmp_path);c[0]['format']='easy_sina_json'
    with pytest.raises(ValueError,match='source/adapter'):create_bundle(tmp_path/'run',p,c)


def test_isolated_snapshot_replay_and_external_pin(tmp_path):
    plan,caps=inputs(tmp_path);run=tmp_path/'run';r=create_bundle(run,plan,caps)
    cli=Path(__file__).resolve().parents[2]/'scripts/replay_external_market.py'
    result=subprocess.run([sys.executable,str(cli),'--bundle',str(run),'--expected-binding',r['binding_sha256']],capture_output=True,text=True,timeout=45)
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)['status']=='REPLAY_MATCH'
    bad=subprocess.run([sys.executable,str(cli),'--bundle',str(run),'--expected-binding','0'*64],capture_output=True,text=True,timeout=10)
    assert bad.returncode!=0


def test_expected_report_replacement_rejected(tmp_path):
    p,c=inputs(tmp_path);run=tmp_path/'run';create_bundle(run,p,c)
    (run/'expected_report.json').write_text('{}')
    with pytest.raises(ValueError,match='report tampered'):replay_bundle(run)


def test_missing_manifest_path_and_path_escape_rejected(tmp_path):
    p,c=inputs(tmp_path);run=tmp_path/'run';create_bundle(run,p,c)
    m=json.loads((run/'bindings.json').read_text());m['files']['../escape']='0'*64
    m['sha256']=content_hash({k:v for k,v in m.items() if k!='sha256'});dump(run/'bindings.json',m)
    with pytest.raises(ValueError,match='outside bundle'):evaluate_bundle(run)


@pytest.mark.parametrize('name',['pandas.py','code_snapshot/__pycache__/external_market.cpython-312.pyc'])
def test_unbound_import_shadow_or_bytecode_rejected(tmp_path,name):
    p,c=inputs(tmp_path);run=tmp_path/'run';create_bundle(run,p,c)
    path=run/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('unbound')
    with pytest.raises(ValueError,match='unlisted file'):replay_bundle(run)


def test_dividend_extraction_preserves_unknown_payment_time_and_share_ratio():
    raw={'unparsed_vendor_queries':[{'security_id':'688001.SH','error_code':'0','retrieved_at':'2026-10-30T22:00:00+08:00',
        'columns':['dividRegistDate','dividOperateDate','dividPayDate','dividCashPsBeforeTax'],
        'rows':[['2026-06-10','2026-06-11','2026-06-11','0.5']]}]}
    doc=normalize_baostock_dividends(raw)
    assert doc['events'][0]['cash_dividend_per_share']==0.5
    assert doc['events'][0]['cash_available_at'] is None
    assert doc['events'][0]['share_multiplier'] is None
    assert doc['coverage']==[]
    assert doc['unparsed_vendor_queries']==raw['unparsed_vendor_queries']


def test_different_wrappers_same_actual_upstream_not_independent(tmp_path):
    p,c=inputs(tmp_path);p['dates']=['2026-10-30'];p['sources'].pop('DSA_BAOSTOCK')
    p['sources']['DSA_TENCENT']['expected_dates']=p['dates']
    p['sources']['EASY_TENCENT']=dict(frequency='snapshot',expected_dates=p['dates'],adjustment='raw')
    Path(c[0]['path']).write_text('date,open,high,low,close,volume,amount\n2026-10-30,10,11,9,10,100,1000\n')
    q=tmp_path/'tencent.json'
    dump(q,{'sh688001':{'datetime':'2026-10-30 15:00:00','open':10,'high':11,'low':9,'now':10,'volume':10000,'成交额(万)':1000}})
    cap={**c[0],'path':str(q),'source':'EASY_TENCENT','format':'easy_tencent_077_json','sdk_version':'0.7.7'}
    r=create_bundle(tmp_path/'run',p,[c[0],cap])
    assert all(x['decision']=='INSUFFICIENT_INDEPENDENCE' for x in r['cross_validation']['comparisons'])


@pytest.mark.parametrize('attempt',["open(sys.argv[2],'r')", "import socket; socket.socket().connect(('127.0.0.1',9))", "open(str(root/'plan.json'),'w')"])
def test_offline_process_denies_unbound_reads_network_and_writes(tmp_path,attempt):
    import importlib.util
    cli=Path(__file__).resolve().parents[2]/'scripts/replay_external_market.py'
    spec=importlib.util.spec_from_file_location('external_replay_cli',cli)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    p,c=inputs(tmp_path);run=tmp_path/'run';create_bundle(run,p,c)
    outside=tmp_path/'not_authorized.txt';outside.write_text('secret')
    code=module.BOOTSTRAP.split('from code_snapshot.external_market import replay_bundle')[0]+attempt
    r=subprocess.run([sys.executable,'-I','-B','-c',code,str(run),str(outside)],cwd=run,capture_output=True,text=True,timeout=15)
    assert r.returncode!=0
    assert 'PermissionError' in r.stderr
