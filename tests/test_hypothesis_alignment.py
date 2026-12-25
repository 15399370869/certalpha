import copy
import json
from pathlib import Path
import pytest

from certalpha.evidence_units import make_evidence_unit
from certalpha.hypothesis_alignment import check_alignment, alignment_binding, observed_expression
from certalpha.hypothesis_evidence_gate import evaluate_hypothesis, mine_admits
from certalpha.knowledge_model import append_claim_review
from test_knowledge_model import _paper_claim, _store, _authorize, PAGE_TEXT, QUOTE, EXPR, PDF_SHA


def fixture():
    u,_=make_evidence_unit(PAGE_TEXT,paper_id='paper:1',quote=QUOTE,url='https://example.org/paper',title='Test only',
        paper_sha256=PDF_SHA,page=1,section='Introduction',market='US',frequency='daily',
        sample_period='2000-2020',population='equities',limitations=['test fixture'])
    c=dict(expression=EXPR,expected_sign='positive',hypothesis_id='H1',
        economic_mechanism={'mechanism_statement':'Past returns predict returns'},
        field_mapping=[dict(project_field='close',paper_variable='past return',transformation='close/delay(close,60)-1',
            availability='known at close',availability_phase='close',lag_bars=0)],
        falsification={'must_fail_if':['no OOS effect','no incremental effect']},risk_and_scope={'market_transfer_risk':'Must independently test new markets'})
    c['formula_alignment']=dict(paper_support=[dict(evidence_id=u.evidence_id,market='US',frequency='daily',sample_period='2000-2020',population='equities',
        mechanism='Past returns predict returns',signal_scope='cross_sectional',temporal_scales=['60d'],
        variables=[dict(name='past return',definition='60 bar price change',kind='price')])],
        transfer_inference=dict(target_market='US',rationale='Same construction; no new effectiveness claim',different_conditions=['New observation dates'],changes=[]),
        implementation=dict(expression=EXPR,fields=['close'],frequency='daily',signal_scope='cross_sectional',sorting='cross_sectional',
            windows=[dict(operator='delay',bars=60)],timing=dict(decision_at='after_close',execution_lag_bars=1)))
    return c,u


def reviewed(c,u,tmp_path,monkeypatch):
    claim=_paper_claim('PENDING')
    claim['financial_nli']['implementation_spec']['alignment_sha256']=alignment_binding(c,[u])
    auth=_authorize(monkeypatch,claim,reviewer='test-reviewer',decision='HUMAN_APPROVED')
    ledger=tmp_path/'review.jsonl'
    append_claim_review(ledger,claim,reviewer='test-reviewer',decision='HUMAN_APPROVED',interactive_authorization=auth)
    claim['human_review_status']='HUMAN_APPROVED'
    return dict(claims=[claim],review_ledger=str(ledger),page_stores={'paper:1':_store()})


def test_true_quote_and_model_pass_are_not_semantic_approval():
    c,u=fixture();c['adversarial_review']='pass'
    c['formula_alignment']['semantic_support_verified']=True
    result=evaluate_hypothesis(c,[u],texts={'paper:1':PAGE_TEXT},pool_ctx=dict(existing_canonical_hashes=[],max_abs_corr=.9,pairwise=[]))
    assert result['citation_status']=='machine_verified'
    assert result['formula_alignment_check']['structural_status']=='CONSISTENT'
    assert result['evidence_status']=='EXPLORATORY_IDEA_ONLY' and not result['mine_eligible']
    assert result['theory_tier']=='T2'


def test_existing_signed_human_review_unlocks_exact_formula(tmp_path,monkeypatch):
    c,u=fixture();ctx=reviewed(c,u,tmp_path,monkeypatch)
    result=evaluate_hypothesis(c,[u],texts={'paper:1':PAGE_TEXT},semantic_context=ctx,
        pool_ctx=dict(existing_canonical_hashes=[],max_abs_corr=.9,pairwise=[]))
    assert result['evidence_status']=='VERIFIED_THEORY_CANDIDATE',result
    assert result['mine_eligible'] and result['theory_tier']=='T3'
    pipeline=dict(select_robust=True,outer_robust=True,neg_control_pass=True)
    assert evaluate_hypothesis(c,[u],texts={'paper:1':PAGE_TEXT},semantic_context=ctx,pipeline_ctx=pipeline)['theory_tier']=='T4'
    pipeline.update(cost_pass=True,capacity_pass=True,incremental_pass=True)
    assert evaluate_hypothesis(c,[u],texts={'paper:1':PAGE_TEXT},semantic_context=ctx,pipeline_ctx=pipeline)['theory_tier']=='T5'
    row={**result,'expression':c['expression'],'hypothesis_card':c,'evidence_units':[vars(u)],'semantic_context':ctx}
    assert mine_admits(row)
    from certalpha.factor_search.theory_policy import TheoryPolicy
    assert TheoryPolicy([row]).mine_allowlist()==[]  # One formula cannot authorize all parameter variants.
    row['expression']='rank(close)'
    assert not mine_admits(row)


@pytest.mark.parametrize('change',['window','proxy','timing','source','direction'])
def test_material_change_invalidates_old_review(change,tmp_path,monkeypatch):
    c,u=fixture();ctx=reviewed(c,u,tmp_path,monkeypatch)
    if change=='window':c['expression']=EXPR.replace('60','20')
    elif change=='proxy':c['formula_alignment']['paper_support'][0]['variables'][0]['definition']='earnings growth'
    elif change=='timing':c['formula_alignment']['implementation']['timing']['execution_lag_bars']=2
    elif change=='source':u.paper_sha256='c'*64
    else:c['expected_sign']='negative'
    r=check_alignment(c,[u],ctx)
    assert not r['semantic_support_verified']
    assert any('review_binding_mismatch' in x['errors'] for x in r['review_reports'])


def test_forged_human_flag_does_not_unlock():
    c,u=fixture();claim=_paper_claim('HUMAN_APPROVED')
    claim['financial_nli']['implementation_spec']['alignment_sha256']=alignment_binding(c,[u])
    r=check_alignment(c,[u],dict(claims=[claim],page_stores={'paper:1':_store()},human_reviews={}))
    assert not r['semantic_support_verified']
    assert 'human_review_approval_untrusted' in r['review_reports'][0]['errors']


def test_signed_rejection_remains_rejected(tmp_path,monkeypatch):
    c,u=fixture();ctx=reviewed(c,u,tmp_path,monkeypatch);claim=ctx['claims'][0]
    auth=_authorize(monkeypatch,claim,reviewer='test-reviewer',decision='HUMAN_REJECTED')
    append_claim_review(ctx['review_ledger'],claim,reviewer='test-reviewer',decision='HUMAN_REJECTED',interactive_authorization=auth)
    r=check_alignment(c,[u],ctx)
    assert r['semantic_support_status']=='HUMAN_REJECTED' and not r['semantic_support_verified']


def test_tsmom_rank_change_is_explicit_even_if_declared_time_series():
    c,u=fixture();c['formula_alignment']['paper_support'][0]['signal_scope']='time_series'
    c['formula_alignment']['implementation']['signal_scope']='time_series'
    r=check_alignment(c,[u]);rules={x['rule_id'] for x in r['changes']}
    assert 'R01_TSMOM_TO_CROSS_SECTION' in rules
    assert 'implementation.signal_scope_mismatch' in r['errors']


def test_quarterly_fundamentals_daily_price_proxy_remains_inference():
    c,u=fixture();p=c['formula_alignment']['paper_support'][0]
    u.frequency=p['frequency']='quarterly';p['variables'][0]['kind']='fundamental';p['temporal_scales']=['1q']
    r=check_alignment(c,[u]);rules={x['rule_id'] for x in r['changes']}
    assert {'FUNDAMENTAL_TO_MARKET_PROXY','FREQUENCY_CHANGE','R10_TEMPORAL_SCALE_MISMATCH'}<=rules
    c['formula_alignment']['transfer_inference']['changes']=[dict(rule_id=k,reason='Explicit adaptation, not paper fact') for k in rules]
    r=check_alignment(c,[u]);assert r['structural_status']=='CONSISTENT'
    assert r['semantic_support_status']=='PENDING_REVIEW'


@pytest.mark.parametrize('change,error',[('window','implementation.windows_mismatch'),('lag','mapping.declared_lag_mismatch:close'),
    ('before_open','mapping.unavailable_at_decision:close'),('same_close','timing.execution_not_after_information'),
    ('transformation','mapping.transformation_not_in_expression:close')])
def test_formula_and_timing_declarations_are_recomputed(change,error):
    c,u=fixture();i=c['formula_alignment']['implementation']
    if change=='window':i['windows'][0]['bars']=20
    elif change=='lag':c['field_mapping'][0]['lag_bars']=1
    elif change=='before_open':i['timing']['decision_at']='before_open'
    elif change=='same_close':i['timing']['execution_lag_bars']=0
    else:c['field_mapping'][0]['transformation']='volume'
    assert error in check_alignment(c,[u])['errors']


def test_old_verified_rows_cannot_supply_theory_prior():
    from certalpha.factor_search.theory_policy import TheoryPolicy
    row=dict(evidence_status='VERIFIED_THEORY_CANDIDATE',mine_eligible=True,expression=EXPR)
    assert not mine_admits(row)
    assert TheoryPolicy([row]).mine_allowlist()==[]


def test_ast_distinguishes_cross_sectional_and_time_series_rank():
    observed=observed_expression('rank(ts_rank(delay(close,2),20))')
    assert observed['sorting']=='cross_sectional_and_time_series'
    assert observed['minimum_field_lag_bars']=={'close':2}


def test_extraction_registry_and_note_keep_three_layers(tmp_path):
    from certalpha import paper_miner as pm
    c,u=fixture();c['formula_alignment']['paper_support'][0]['evidence_id']=''
    c['formula_alignment']['transfer_inference']['rationale']='explanation_'*120
    payload={**c,'decision':'PROPOSE','hypothesis':'Test hypothesis','quote':QUOTE,
        'quote_context':{'page':1,'section':'Introduction'},'evidence_scope':dict(market='US',frequency='daily',sample_period='2000-2020',population='equities',limitations=['test']),
        'labels':{'paper_fact':QUOTE,'model_inference':'Hypothesis only','transfer_risk':'New dates'}}
    class Client:
        def chat(self,*args):return json.dumps(payload)
    doc=pm.DocMeta(title='Alignment test',source='local_text',source_url=u.url,paper_id=u.paper_id,fulltext=PAGE_TEXT)
    factors=pm._extract_via_llm(PAGE_TEXT,doc,Client())
    assert factors[0].formula_alignment==c['formula_alignment']
    pm.gate_factors(factors,doc,notes_dir=str(tmp_path))
    rows=[json.loads(line) for line in (tmp_path/'hypothesis_registry.jsonl').read_text(encoding='utf-8').splitlines()]
    assert rows[0]['hypothesis_card']['formula_alignment']['paper_support'][0]['evidence_id']
    assert rows[0]['formula_alignment_check']['semantic_support_status']=='PENDING_REVIEW'
    notes=pm.ingest_factors(factors,doc,notes_dir=str(tmp_path))
    note=Path(notes[0]).read_text(encoding='utf-8')
    assert all(title in note for title in ['原文支持','迁移推断','实际实现','PENDING_REVIEW'])
    assert 'explanation_'*120 in note
    assert '✅ 通过' not in note


def test_legacy_volume_quote_price_formula_is_not_verified():
    c,u=fixture()
    text='Abnormal trading volume predicts return drift over five days.'
    u,_=make_evidence_unit(text,paper_id='paper:volume',quote=text,url='https://example.org/volume',title='Volume',
        paper_sha256=PDF_SHA,page=1,market='US',frequency='daily',sample_period='2000-2020',population='equities',limitations=['test'])
    c.pop('formula_alignment')
    r=evaluate_hypothesis(c,[u],texts={u.paper_id:text})
    assert r['citation_status']=='machine_verified'
    assert r['evidence_status']=='EXPLORATORY_IDEA_ONLY'
    assert not r['mine_eligible']


def test_volume_variable_cannot_silently_become_price_momentum():
    c,u=fixture();variable=c['formula_alignment']['paper_support'][0]['variables'][0]
    variable.update(name='abnormal volume',definition='volume relative to normal trading',kind='volume')
    r=check_alignment(c,[u]);assert any('paper_variable_unbound' in e for e in r['errors'])
    c['field_mapping'][0]['paper_variable']='abnormal volume'
    r=check_alignment(c,[u]);assert any(x['rule_id']=='VARIABLE_PROXY_SUBSTITUTION' for x in r['changes'])
    assert not r['semantic_support_verified']


def test_present_subexpression_cannot_be_mapped_to_a_different_field():
    c,u=fixture();c['expression']='rank(close)+rank(volume)'
    c['formula_alignment']['implementation'].update(expression=c['expression'],fields=['close','volume'],windows=[])
    c['field_mapping'][0]['transformation']='volume'
    c['field_mapping'].append({**c['field_mapping'][0],'project_field':'volume'})
    r=check_alignment(c,[u])
    assert 'mapping.transformation_omits_field:close' in r['errors']
    assert any(x['rule_id']=='R10_TEMPORAL_SCALE_MISMATCH' for x in r['changes'])
