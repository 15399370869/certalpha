from certalpha.intent_probe import inspect_factor
from certalpha.unified_precheck import precheck
import pytest
bad='rank(close/ts_mean(close,5)-1)'
good='rank(1-close/ts_mean(close,5))'

def factor(expr,**kw):
    return dict(expression=expr,research_intent='我要高分优先的5日反转',**kw)

def test_counterexample_and_mirror():
    for expr,allowed in [(bad,False),(good,True)]:
        r=inspect_factor(factor(expr))
        assert r['syntax']=='pass' and r['allowed']==allowed and r['window']=='pass'
        assert [p['down']>p['up'] for p in r['probes']]==[allowed]*2
        assert precheck(factor(expr),'prescreen')['allowed']==allowed

def test_windows_price_leg_and_precedence():
    for expr in ['rank(delay(close,20)/close)','rank(-close/ts_mean(volume,5))','rank(volume)']:
        assert not inspect_factor(factor(expr))['allowed']
    assert not inspect_factor(factor(bad,family='momentum'))['allowed']
    assert not inspect_factor(factor(bad,params={'direction':-1}))['allowed']
    assert inspect_factor(dict(hypothesis='过去5个交易日的反转，未来20个交易日持有',expression=good))['expected_windows']==[5]
    assert inspect_factor(dict(family='reversal',expression=good))['window']=='observed'

def test_separate_unknown_and_invalid():
    assert inspect_factor(dict(family='volume',expression='rank(volume)'))['direction']=='not_applicable'
    assert inspect_factor(factor('rank((('))['syntax']=='fail'
    assert not inspect_factor(factor('rank(-close+0*ts_mean(close,5))'))['allowed']
    assert not inspect_factor(factor('rank(ts_std(close,5))'))['allowed']
    assert not inspect_factor(dict(expression=good,params={'direction_contract':{'hypothesis_key':'reversal','window':20}}))['allowed']

def test_worker_gate_before_loading_data(tmp_path):
    import json, subprocess,sys
    from pathlib import Path
    worker=Path(__file__).resolve().parents[1]/'scripts/_ws_run_factor.py'
    p=subprocess.run([sys.executable,'-X','utf8',str(worker),'--mode','prescreen','--family','reversal',
        '--name','5日反转','--expression',bad,'--workdir',str(tmp_path),'--factor-id','counterexample'],capture_output=True,encoding='utf8',check=True)
    r=json.loads(p.stdout.split('##WS_RESULT## ')[-1])
    assert not r['evaluated'] and r['error_class']=='FACTOR_INTENT_CHECK_FAILED' and not r['metrics']
def test_chat_honors_user_over_model_and_repairs(tmp_path):
    from test_formula_generation_guard import make_session,reply
    s=make_session(tmp_path,[reply('动量候选：`'+bad+'`'),reply('五日反转：`'+good+'`')])
    text=s.send('给我一个5日反转因子')
    assert good in text and bad not in text and s.client.calls==2

def test_chat_contract_wrong_window_is_not_delivered(tmp_path):
    from test_formula_generation_guard import make_session
    import json
    cmd=json.dumps({'action':'reply','text':'候选','contract':{'expression':'rank(delay(close,20)/close)','family':'momentum','observable_fields':['close']}})
    s=make_session(tmp_path,[cmd,cmd])
    text=s.send('给我一个5日反转因子')
    assert '窗口不符' in text and '未通过校验' in text

def test_costeer_uses_feedback_to_repair_bad_seed():
    from certalpha.costeer_development import develop
    from unittest.mock import Mock
    client=Mock()
    import json
    client.chat.return_value=json.dumps({'expression':good})
    result=develop(client,'5日反转',bad,'static',intent={'research_intent':'5日反转'})
    assert result['accepted'] and result['expression']==good
    assert [a['ok'] for a in result['attempts']]==[False,True]
    assert '下跌股' in client.chat.call_args.args[1]
