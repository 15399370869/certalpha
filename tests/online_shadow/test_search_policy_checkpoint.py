import json
import pytest
from certalpha.factor_search.search_control import Controller, template_from_seed
from certalpha.factor_search.search_policy_checkpoint import load_policy
from certalpha.public_factor_catalog import file_sha


def fixture(tmp_path):
    t = template_from_seed({'candidate_id':'test', 'expression':'ts_mean(close, 20)'})
    c = Controller([t],17,'D',8,cap_fraction=1.)
    r = c.propose(0)
    c.observe({**r,'eligible_for_update':True,'reward':-.2})
    c.end_batch(0)
    scope = {'windows':{'full':['2019-01-01','2019-04-01']},'stocks':['a'],'data_manifest_sha256':'f'*64}
    contents = {'selected_templates.json':[t], 'policy.json':c.snapshot(),
                '00_registered_run.json':{**scope,'config':{'batch_size':12,'lineage_cap':1.}}}
    for name, value in contents.items():
        (tmp_path/name).write_text(json.dumps(value),encoding='utf-8')
    (tmp_path/'report.json').write_text(json.dumps({'artifacts':{p.name:file_sha(p) for p in tmp_path.iterdir()}}),encoding='utf-8')
    args = dict(report_sha256=file_sha(tmp_path/'report.json'),policy_rel='policy.json',seed=31,arm='D',budget=8,expected_scope=scope)
    return args, t


def test_restore_learned_observations_with_fresh_budget(tmp_path):
    args,t = fixture(tmp_path)
    c,receipt = load_policy(tmp_path,**args)
    assert c.values[t['lineage_id']]==[-.2]
    assert len(c.tpe.obs[t['lineage_id']])==1
    assert sum(c.counts.values())==0 and not c.history
    assert receipt['restored_economic_observations']==1
    assert not receipt['audit_feedback_loaded'] and not receipt['llm_weights_updated']
    assert c.propose(0)['parent_candidates']==[]


@pytest.mark.parametrize('attack',['report','policy','scope','arm','escape'])
def test_checkpoint_rejects_wrong_binding(tmp_path,attack):
    args,_ = fixture(tmp_path)
    if attack=='report':args['report_sha256']='0'*64
    if attack=='policy':(tmp_path/'policy.json').write_text('{}',encoding='utf-8')
    if attack=='scope':args['expected_scope']={**args['expected_scope'],'stocks':['b']}
    if attack=='arm':args['arm']='C'
    if attack=='escape':args['policy_rel']='../outside.json'
    with pytest.raises(ValueError):load_policy(tmp_path,**args)
