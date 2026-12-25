import copy
import hashlib
import json
import pytest
from certalpha.universe_coverage import load_snapshot, historical_security_code, members_sha256
from test_index_scope_acceptance_v3 import registry_fixture, put


def fixture(tmp_path):
    item, path, reg = registry_fixture(tmp_path)
    old, new = item['members'][0], '999999'
    evidence = put(tmp_path/'evidence.txt', {'fact':'synthetic code change'})
    rule = {'schema':'security-identity-mapping/v1', 'mapping_id':'synthetic:v1', 'version':1,
            'old_code':old, 'new_code':new, 'old_valid_from':'2010-01-01', 'new_valid_from':'2018-02-28',
            'index_code':'000300', 'snapshot_effective_date':item['effective_date'],
            'bound_snapshot_sha256':reg['snapshots'][0]['sha256'], 'bound_source_sha256':item['source_sha256'],
            'source_evidence':[{'path':'evidence.txt','sha256':evidence}],
            'normalized_members_sha256':members_sha256(item['members'])}
    # Fixture source already uses its historical code: normalization is idempotent.
    digest = put(tmp_path/'mapping.json', rule)
    reg['schema']='active-index-snapshots/v4'
    reg['snapshots'][0]['identity_mapping']={'path':'mapping.json','sha256':digest}
    reg['snapshots'][0]['identity_normalization_required']=True
    put(tmp_path/'active_registry_v4.json',reg)
    return item,rule,reg


@pytest.mark.parametrize('date,expected',[('2012-01-16','601313'),('2018-02-27','601313'),('2018-02-28','601360'),('2020-01-01','601360')])
def test_effective_date_boundary(date,expected):
    rule={'old_code':'601313','new_code':'601360','old_valid_from':'2012-01-16','new_valid_from':'2018-02-28'}
    assert historical_security_code('601360',date,rule)==expected
    assert historical_security_code('601313',date,rule)==expected
    assert historical_security_code('000001',date,rule)=='000001'


def test_before_listing_and_invalid_interval_fail():
    rule={'old_code':'601313','new_code':'601360','old_valid_from':'2012-01-16','new_valid_from':'2018-02-28'}
    with pytest.raises(ValueError):historical_security_code('601360','2012-01-15',rule)
    with pytest.raises(ValueError):historical_security_code('601360','2014-01-01',dict(rule,new_valid_from='2010-01-01'))


def test_v4_binds_sources_and_keeps_raw_snapshot(tmp_path):
    item,rule,reg=fixture(tmp_path)
    result=load_snapshot(tmp_path,'000300','2012-01-04')
    assert result['members']==item['members']
    assert result['raw_members']==item['members']
    assert result['identity_normalization']['mapping_id']=='synthetic:v1'
    assert result['identity_normalization']['historical_publication_verified'] is False
    assert result['active_registry_version']=='v4'


@pytest.mark.parametrize('attack',['mapping_hash','evidence_changed','evidence_missing','wrong_snapshot','wrong_source','wrong_date','wrong_index','output_hash','missing_mapping','path_escape','bad_schema'])
def test_bad_binding_cannot_fall_back_to_v3(tmp_path,attack):
    item,rule,reg=fixture(tmp_path)
    if attack=='mapping_hash':rule['version']=2
    elif attack=='evidence_changed':put(tmp_path/'evidence.txt',{})
    elif attack=='evidence_missing':(tmp_path/'evidence.txt').unlink()
    elif attack=='wrong_snapshot':rule['bound_snapshot_sha256']='0'*64
    elif attack=='wrong_source':rule['bound_source_sha256']='0'*64
    elif attack=='wrong_date':rule['snapshot_effective_date']='2011-12-29'
    elif attack=='wrong_index':rule['index_code']='000852'
    elif attack=='output_hash':rule['normalized_members_sha256']='0'*64
    elif attack=='missing_mapping':del reg['snapshots'][0]['identity_mapping']
    elif attack=='path_escape':rule['source_evidence'][0]['path']='../outside'
    elif attack=='bad_schema':reg['schema']='wrong'
    digest=put(tmp_path/'mapping.json',rule)
    if attack!='mapping_hash' and 'identity_mapping' in reg['snapshots'][0]:reg['snapshots'][0]['identity_mapping']['sha256']=digest
    put(tmp_path/'active_registry_v4.json',reg)
    with pytest.raises((ValueError,FileNotFoundError)):load_snapshot(tmp_path,'000300','2012-01-04')


def test_identity_collision_rejected(tmp_path):
    item,rule,reg=fixture(tmp_path)
    rule['new_code']=item['members'][1]
    reg['snapshots'][0]['identity_mapping']['sha256']=put(tmp_path/'mapping.json',rule)
    put(tmp_path/'active_registry_v4.json',reg)
    with pytest.raises(ValueError,match='collision'):load_snapshot(tmp_path,'000300','2012-01-04')


def test_snapshot_date_not_query_date_controls_mapping(tmp_path):
    item,rule,reg=fixture(tmp_path)
    historical_members=list(item['members'])
    item['members'][0]=rule['new_code']
    item['source_sha256']=put(tmp_path/'accepted_v3/source.json',{
        'index_code':item['index_code'],'effective_date':item['effective_date'],'members':item['members']})
    digest=put(tmp_path/'accepted_v3/000300_2011-12-30.json',item)
    reg['snapshots'][0]['sha256']=digest
    rule['bound_snapshot_sha256']=digest
    rule['bound_source_sha256']=item['source_sha256']
    reg['snapshots'][0]['identity_mapping']['sha256']=put(tmp_path/'mapping.json',rule)
    put(tmp_path/'active_registry_v4.json',reg)
    result=load_snapshot(tmp_path,'000300','2020-01-01')
    assert result['members']==historical_members
    assert rule['new_code'] in result['raw_members']
    assert result['identity_normalization']['changes']==[
        {'source_code':rule['new_code'],'historical_code':rule['old_code']}]
