import copy
import json
from datetime import datetime,timezone
import pytest
from certalpha.evaluation_protocol import content_hash
from certalpha.knowledge_model import expression_node_inventory
from certalpha.research_intake import validate_candidate
from certalpha import forward_campaign as fc

def fixture():
    h=dict(mechanism='temporary pressure',prediction='reversal',observables=['close'],failure_conditions=['trend'],scope='daily')
    h['sha256']=content_hash(h)
    claim=dict(claim_id='c',claim_text='temporary pressure hypothesis',claim_type='AI_HYPOTHESIS',claim_role='ECONOMIC_MECHANISM',
        paper_id='',pdf_sha256='',page_number=None,section='',quote='',quote_offsets=[],retrieval_score=0,
        entailment_label='NOT_APPLICABLE',human_review_status='PENDING')
    expr='rank(close/delay(close,5)-1)'
    attrs=[dict(node_key=n['node_key'],node_text=n['node_text'],claim_type='AI_HYPOTHESIS',claim_ids=['c'],rationale='proposed',requires_revalidation=True) for n in expression_node_inventory(expr)]
    c=dict(expression=expr,hypothesis_sha256=h['sha256'],direction=-1,evidence_level='E1',implementation_type='AI 自主假设',
        knowledge_model=dict(schema='certalpha-knowledge-provenance-v1',claims=[claim],expression_attributions=attrs))
    return c,h

def test_ai_hypothesis_is_not_fake_paper():
    c,h=fixture(); assert validate_candidate(c,h)['ok']

@pytest.mark.parametrize('mutation',['missing_node','fake_paper','promotion','changed_hypothesis','future'])
def test_adversarial_intake_rejected(mutation):
    c,h=fixture()
    if mutation=='missing_node': c['knowledge_model']['expression_attributions'].pop()
    elif mutation=='fake_paper': c['knowledge_model']['claims'][0]['claim_type']='PAPER_EXPLICIT'
    elif mutation=='promotion': c['evidence_level']='E4'
    elif mutation=='changed_hypothesis': h['prediction']='changed after inspection'
    else: c['expression']='delay(close,-1)'
    with pytest.raises(ValueError): validate_candidate(c,h)

def test_immature_outcome_is_rejected(tmp_path,monkeypatch):
    today=datetime.now(timezone.utc).date().isoformat()
    contract={'sha256':'contract','holding_period_trading_days':5,'candidate_ids':['c']}
    monkeypatch.setattr(fc,'load_contract',lambda _:contract)
    (tmp_path/'signals').mkdir()
    signal={'contract_sha256':'contract'}; signal['sha256']=content_hash(signal)
    (tmp_path/'signals'/f'{today}.json').write_text(json.dumps(signal))
    artifact=tmp_path/'input.json'
    artifact.write_text(json.dumps({'signal_date':today,'label_exit_date':today,'candidates':{}}))
    with pytest.raises(fc.ForwardCampaignError,match='标签尚未成熟'): fc.record_outcomes(tmp_path,artifact)
