import pytest
from certalpha.akshare_dividend_evidence import normalize_detail,normalize_sina,propose_repairs


def row(**changes):
    return {'报告期':'2021-12-31','股权登记日':'2022-06-01','除权除息日':'2022-06-02',
        '送转股份-送股比例':0,'送转股份-转股比例':3,'送转股份-送转总比例':3,
        '现金分红-现金分红比例':2,'现金分红-现金分红比例描述':'10转3派2.00元(含税)',
        '方案进度':'实施分配',**changes}


def normalize(r):return normalize_detail(r,code='000001',source_ref='source#row=1',source_sha256='a'*64)


def target():
    return {'event_key':['000001','2021','2','1'],'source_ref':'csmar',
            'source_fields':{'Stkcd':'000001','Finyear':'2021.0','Regdt':'2022-06-01',
                             'Exdistdt':'2022-06-02','Perspt':None,'Pertran':None,'Btperdiv':'0.2'}}


def test_units_zero_and_missing_are_distinct():
    r=normalize(row())
    assert r['Perspt']=='0' and r['Perspt_state']=='explicit_zero'
    assert r['Pertran']=='0.3' and r['Btperdiv']=='0.2'
    assert normalize(row(**{'送转股份-送股比例':None}))['Perspt'] is None
    assert not r['strict_settlement_ready'] and not r['primary_announcement_verified']


@pytest.mark.parametrize('text,code',[('董事会决议通过',1),('股东大会决议通过',2),('实施分配',3),('未通过',4),('取消分红',None)])
def test_exact_stage_mapping_unknowns_not_implementation(text,code):
    assert normalize(row(**{'方案进度':text}))['Schedu']==code


def test_merged_values_never_split_or_inferred_even_when_total_zero():
    r=normalize(row(**{'送转股份-送股比例':None,'送转股份-转股比例':None,'送转股份-送转总比例':0}))
    assert r['Perspt'] is None and r['Pertran'] is None
    assert 'merged_share_ratio_not_split_without_announcement' in r['issues']


def test_total_and_cash_description_conflicts_quarantined():
    r=normalize(row(**{'送转股份-送转总比例':5,'现金分红-现金分红比例':20}))
    assert 'share_total_conflict' in r['issues'] and 'cash_description_unit_conflict' in r['issues']
    assert propose_repairs(target(),[r])['status']=='QUARANTINED'


def test_matching_requires_dates_and_unique_distribution():
    r=normalize(row());t=target()
    p=propose_repairs(t,[r]);assert p['status']=='SECONDARY_REPAIR_PROPOSAL'
    assert p['proposed_fields']['Perspt']['value']=='0'
    assert p['proposed_fields']['Pertran']['value']=='0.3'
    assert propose_repairs(t,[r,r])['status']=='NO_UNIQUE_MATCH'
    t['source_fields']['Exdistdt']=None
    assert propose_repairs(t,[r])['status']=='NO_UNIQUE_MATCH'


def test_existing_csmar_disagreement_never_overwritten():
    t=target();t['source_fields']['Btperdiv']='0.25'
    p=propose_repairs(t,[normalize(row())])
    assert p['status']=='CONFLICT' and p['conflicts'][0]['field']=='Btperdiv'


def test_board_approval_not_promoted_to_implemented_event():
    p=propose_repairs(target(),[normalize(row(**{'方案进度':'董事会决议通过'}))])
    assert p['status']=='QUARANTINED'


def test_sina_explicit_zeros_and_exact_date_identity_without_inventing_year():
    r=normalize_sina({'送股':0,'转增':0,'派息':2,'进度':'实施',
         '股权登记日':'2022-06-01','除权除息日':'2022-06-02'},
         code='000001',source_ref='sina#row=0',source_sha256='a'*64)
    assert r['fiscal_year'] is None and r['Perspt_state']=='explicit_zero'
    assert r['progress_mapping_version']=='sina-progress-v1'
    p=propose_repairs(target(),[r])
    assert p['status']=='SECONDARY_REPAIR_PROPOSAL'
    assert p['proposed_fields']['Perspt']['source']=='akshare/sina'
    r['record_date']='2022-05-01'
    assert propose_repairs(target(),[r])['status']=='NO_UNIQUE_MATCH'
