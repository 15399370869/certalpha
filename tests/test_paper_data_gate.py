import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pymupdf
import pytest

from certalpha.paper_data_gate import check_paper_data, panel_fingerprint, SCHEMA
from certalpha.orchestrator import canonical_ast_hash
from certalpha.knowledge_model import write_pdf_page_store
from certalpha.evaluation_protocol import get_protocol, default_protocol_ref


@pytest.fixture
def data_case(tmp_path):
    pdf = tmp_path / 'paper.pdf'
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((30, 40), 'Sample: China equities. Variables: daily close. Target: next return.')
    doc.save(pdf); doc.close()
    sidecar = tmp_path / 'paper.pages.json'
    store = write_pdf_page_store(pdf, sidecar)
    text = store['pages'][0]['text']
    panel = pd.DataFrame(np.arange(25, dtype=float), index=pd.bdate_range('2022-01-03', periods=25),
                         columns=pd.MultiIndex.from_tuples([('close', '600000')]))
    dataset = tmp_path / 'data.bin'; dataset.write_bytes(b'isolated fixture data')
    label = get_protocol(default_protocol_ref('prescreen'))['label']
    source = 'pdf:' + store['pdf_sha256']
    entry = dict(expression='rank(close)', paper_sources=[source], data_source='static',
                 universe='hs300', start_date='2022-01-03', end_date='2022-02-04')
    binding = dict(schema=SCHEMA, ast_hash=canonical_ast_hash(entry['expression']),
        status='verified', reviewer='test-only', review_note='isolated fixture, not research evidence',
        source_references=[source], scope=dict(asset_class='equity', market='CN', universe='hs300',
            frequency='1d', target=label['name'], horizon=label['horizon_trading_days'],
            data_source='static', start_date=entry['start_date'], end_date=entry['end_date']),
        papers=[dict(page_store_path=str(sidecar), pdf_sha256=store['pdf_sha256'],
            evidence={role:dict(page_number=1, offsets=[0,len(text)], quote=text)
                      for role in ('sample','variables','target')})],
        data_files=[dict(path=str(dataset), provider_version='fixture-v1',
                        sha256=hashlib.sha256(dataset.read_bytes()).hexdigest())],
        required_fields=['close'], required_symbols=['600000'], min_observations=20,
        min_nonmissing_fraction=0.8, first_session='2022-01-03', last_session='2022-02-04',
        panel_sha256=panel_fingerprint(panel))
    path = tmp_path / 'profiles/paper_data_bindings' / (binding['ast_hash']+'.json')
    path.parent.mkdir(parents=True)
    def save(): path.write_text(json.dumps(binding), encoding='utf-8')
    save()
    return SimpleNamespace(root=tmp_path, entry=entry, binding=binding, path=path,
                           panel=panel, dataset=dataset, pdf=pdf, sidecar=sidecar, save=save)


def test_verified_files_and_real_panel_pass_and_zero_is_valid(data_case):
    c=data_case
    assert c.panel.iloc[0,0] == 0
    assert check_paper_data(c.entry,repo_root=c.root)['status']=='files_verified'
    assert check_paper_data(c.entry,repo_root=c.root,panel=c.panel)['status']=='panel_verified'


@pytest.mark.parametrize('mutation', ['missing_binding','missing_file','changed_file','demo',
    'wrong_market','wrong_frequency','wrong_universe','wrong_horizon','missing_field',
    'wrong_symbol','nan','changed_panel','missing_dates','changed_pdf','fake_quote',
    'pending_review','unbound_reference','too_few_rows','low_coverage_policy'])
def test_bad_data_fails_closed(data_case,mutation):
    c=data_case; demo=False
    if mutation=='missing_binding': c.path.unlink()
    elif mutation=='missing_file': c.dataset.unlink()
    elif mutation=='changed_file': c.dataset.write_bytes(b'new vendor version')
    elif mutation=='demo': demo=True
    elif mutation=='wrong_market': c.binding['scope']['market']='US'; c.save()
    elif mutation=='wrong_frequency': c.binding['scope']['frequency']='1m'; c.save()
    elif mutation=='wrong_universe': c.entry['data_source']='csmar'; c.entry['universe']='zz1000'
    elif mutation=='wrong_horizon': c.binding['scope']['horizon']=999; c.save()
    elif mutation=='missing_field': c.binding['required_fields'].append('bid_depth'); c.save()
    elif mutation=='wrong_symbol': c.binding['required_symbols']=['999999']; c.save()
    elif mutation=='nan': c.panel.iloc[:15,0]=np.nan
    elif mutation=='changed_panel': c.panel.iloc[0,0]=100
    elif mutation=='missing_dates': c.entry.pop('start_date')
    elif mutation=='changed_pdf': c.pdf.write_bytes(b'not original PDF')
    elif mutation=='fake_quote': c.binding['papers'][0]['evidence']['sample']['quote']='invented'; c.save()
    elif mutation=='pending_review': c.binding['status']='pending'; c.save()
    elif mutation=='unbound_reference': c.entry['paper_sources'].append('pdf:'+'e'*64)
    elif mutation=='too_few_rows': c.panel=c.panel.iloc[:10]
    elif mutation=='low_coverage_policy': c.binding['min_nonmissing_fraction']=0.1; c.save()
    report=check_paper_data(c.entry,repo_root=c.root,panel=c.panel,demo=demo)
    assert not report['allowed'], report
    assert report['status']=='paper_data_unavailable'
    exploration = check_paper_data(c.entry, repo_root=c.root, panel=c.panel, demo=demo, exploratory=True)
    if demo:
        assert not exploration['allowed']
    else:
        assert exploration['allowed'] and exploration['status'] == 'paper_inspired'
        assert not exploration['binding_verified']
        assert exploration['limitations'] and exploration['tested_scope']['frequency'] == '1d'


def test_exploration_needs_no_pdf_or_binding_and_reports_lags(data_case, monkeypatch):
    c = data_case
    c.path.write_text('not valid json')
    def forbidden(*_):
        raise AssertionError("inspiration does not read the audit file")
    monkeypatch.setattr('certalpha.paper_data_gate._hash', forbidden)
    assert check_paper_data(c.entry, repo_root=c.root, exploratory=True)['allowed']
    entry = dict(expression='rank(-(total_assets/delay(total_assets,252)-1))',
                 paper_data_required=True, data_source='csmar', universe='zz1000')
    r = check_paper_data(entry, repo_root=c.root, panel=c.panel, exploratory=True)
    assert r['tested_scope']['first_session'] == '2022-01-03'
    assert all(x in ''.join(r['limitations']) for x in ['中证1000', '披露', '252'])
    assert not check_paper_data(entry, repo_root=c.root, panel=c.panel.iloc[:0], exploratory=True)['allowed']
    assert not check_paper_data(entry, repo_root=c.root, panel=pd.DataFrame({'x':[1]}), exploratory=True)['allowed']
    assert check_paper_data(dict(expression='rank(volume)'), repo_root=c.root,
                            exploratory=True)['status'] == 'not_applicable'


def test_client_self_report_does_not_unlock(tmp_path):
    assert not check_paper_data(dict(expression='rank(close)', kb_docs=['a paper'],
        paper_data_binding={'status':'verified'}, data_available=True),repo_root=tmp_path)['allowed']


def test_known_paper_expression_cannot_drop_provenance(tmp_path):
    history=tmp_path/'certalpha_runs/workspace/history.jsonl'; history.parent.mkdir(parents=True)
    history.write_text(json.dumps({'factor':{'expression':'rank(close)','kb_docs':['paper']}}),encoding='utf-8')
    assert not check_paper_data({'expression':'rank(close)'},repo_root=tmp_path)['allowed']
    assert check_paper_data({'expression':'rank(volume)'},repo_root=tmp_path)['allowed']


def test_editing_known_paper_preserves_parent_data_requirement(tmp_path):
    history=tmp_path/'certalpha_runs/workspace/history.jsonl'; history.parent.mkdir(parents=True)
    history.write_text(json.dumps({'runId':'paper-parent',
        'factor':{'expression':'rank(close)','kb_docs':['paper']}}),encoding='utf-8')
    assert not check_paper_data({'expression':'rank(volume)','parent_run_id':'paper-parent'},
                               repo_root=tmp_path)['allowed']


def test_http_inspired_backtest_dispatches_with_limitations(monkeypatch):
    import threading
    import urllib.request
    import urllib.error
    from http.server import ThreadingHTTPServer
    from scripts import workspace_server as ws
    runner=SimpleNamespace(start=Mock(return_value={'runId':'fixture'}))
    monkeypatch.setattr(ws.Handler,'runner',runner)
    monkeypatch.setattr(ws,'_history_rows',lambda:[])
    server=ThreadingHTTPServer(('127.0.0.1',0),ws.Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    host='http://127.0.0.1:'+str(server.server_port)
    try:
        request=urllib.request.Request(host+'/api/workspace/runs', data=json.dumps({
            'kind':'prescreen','factor':{'expression':'rank(close)','kb_docs':['no dataset']}
        }).encode(),headers={'Content-Type':'application/json','Origin':host})
        with urllib.request.urlopen(request) as response:
            result=json.load(response)
            assert response.status==200
        assert result['precheck']['paper_data']['status']=='paper_inspired'
        assert result['precheck']['paper_data']['limitations']
        runner.start.assert_called_once()
    finally:
        server.shutdown(); server.server_close(); thread.join()


def test_unified_gate_reports_missing_paper_and_continues():
    from certalpha.unified_precheck import precheck
    report=precheck({'expression':'rank(close)','kb_docs':['unavailable paper']},'prescreen')
    assert report['allowed'] and report['checks']['paper_data']['limitations']


def test_chat_stops_before_subprocess(monkeypatch):
    from certalpha.research_chat import _Tools
    tools=_Tools.__new__(_Tools)
    tools.sources=[{'source_type':'paper','url':'https://example.invalid/paper'}]
    tools.demo_fallback=True
    run=Mock(side_effect=AssertionError('must not launch'))
    monkeypatch.setattr(subprocess,'run',run)
    out=tools.mine_factor('rank(close)',name='test')
    assert out.execution_status == 'not_executed' and '合成' in out.message
    run.assert_not_called()


def test_csmar_does_not_inherit_static_cache_demo_fallback(monkeypatch):
    from certalpha.research_chat import _Tools
    tools=_Tools.__new__(_Tools); tools.sources=[]; tools.demo_fallback=True
    gate=Mock(return_value={'allowed':False,'reason':'required data check'})
    monkeypatch.setattr('certalpha.paper_data_gate.check_paper_data',gate)
    assert tools.mine_factor('rank(close)',data_source='csmar').execution_status == 'not_executed'
    assert gate.call_args.kwargs['demo'] is False


def test_direct_cli_rejects_synthetic_substitution_before_loading_or_trial(tmp_path):
    root=Path(__file__).resolve().parents[1]
    output=tmp_path/'must_not_exist'
    command=[sys.executable,'-B',str(root/'scripts/_ws_run_factor.py'),'--mode','prescreen',
        '--factor-id','test','--expression','rank(close)','--workdir',str(output),
        '--demo','--paper-context-json',json.dumps({'paper_sources':['missing']})]
    proc=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',cwd=root)
    assert proc.returncode==0, proc.stderr
    result=json.loads(proc.stdout.split('##WS_RESULT## ')[-1])
    assert result['evaluated'] is False and result['metrics']=={}
    assert result['execution_state']=='paper_data_unavailable'
    assert not output.exists()


def test_runner_direct_entry_rejects_before_creating_run(tmp_path,monkeypatch):
    from scripts import workspace_server as ws
    monkeypatch.setattr(ws,'PKG_ROOT',tmp_path)
    monkeypatch.setattr(ws,'WORKDIR',tmp_path/'runs')
    runner=ws.ResearchRunner.__new__(ws.ResearchRunner); runner.mode='demo'
    with pytest.raises(ValueError,match='合成'):
        runner.start('prescreen',{'expression':'rank(close)','paper_sources':['x']})
    assert not (tmp_path/'runs').exists()


def test_reading_tool_exact_offsets_and_no_claim_of_understanding(data_case):
    from certalpha.paper_study import read_paper_section
    c=data_case
    sources=[dict(n=1,page_store_path=str(c.sidecar))]
    result=json.loads(read_paper_section(sources,1))
    assert result['next_cursor'] is None
    assert result['quote_offsets']==[0,len(result['text'])]
    assert result['reading_status']=='PAGE_EXCERPT_NOT_FULL_COMPREHENSION'
    with pytest.raises(ValueError):read_paper_section(sources,2)
    with pytest.raises(ValueError):read_paper_section(sources,1,page_number=0)
    c.pdf.write_bytes(b'changed')
    with pytest.raises(ValueError):read_paper_section(sources,1)
