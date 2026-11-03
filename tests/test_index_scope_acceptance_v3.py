import hashlib
import json
import pandas as pd
import pytest
from certalpha.historical_acceptance_policy import exclude_out_of_scope
from certalpha.universe_coverage import load_snapshot, replay_membership


def test_prelisting_notice_does_not_remove_listing_day_addition():
    events = pd.DataFrame([dict(Indexcd='000300', Chgsmp01='2013-09-18',
        Chgsmp02='000333', Chgsmp04='1', Chgsmp06='2013-09-12')])
    master = pd.DataFrame([dict(Stkcd='000333', Listdt='2013-09-18')])
    kept, counts, detail = exclude_out_of_scope(events, master, {})
    assert len(kept) == 1
    assert counts['excluded_union'] == 0
    assert detail.pre_security_listing_announcement.iloc[0]


@pytest.mark.parametrize('effective,index', [('2013-09-17','000300'), ('2014-10-16','000852')])
def test_effective_before_listing_or_index_launch_still_excluded(effective,index):
    events=pd.DataFrame([dict(Indexcd=index,Chgsmp01=effective,Chgsmp02='000333',Chgsmp04='1',Chgsmp06='2013-09-12')])
    master=pd.DataFrame([dict(Stkcd='000333',Listdt='2013-09-18')])
    kept,_,_=exclude_out_of_scope(events,master,{'000852':'2014-10-17'})
    assert kept.empty


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf8')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registry_fixture(tmp_path):
    members=[str(i).zfill(6) for i in range(1,301)]
    raw=tmp_path/'accepted_v3'/'source.json'
    sh=put(raw,{'index_code':'000300','effective_date':'2011-12-30','members':members})
    item={'index_code':'000300','effective_date':'2011-12-30','available_date':'2011-12-30',
          'members':members,'source_file':'source.json','source_sha256':sh,'provider_version':'RESSET:test',
          'source_format':'membership-json/v1','historical_publication_verified':False,
          'acceptance':{'status':'PASS','scope':'membership content at 2011-12-30 only'}}
    path=tmp_path/'accepted_v3'/'000300_2011-12-30.json'
    h=put(path,item)
    registry={'schema':'active-index-snapshots/v3','indices':['000300','000852'],
              'snapshots':[{'path':'accepted_v3/000300_2011-12-30.json','index_code':'000300','sha256':h}]}
    put(tmp_path/'active_registry_v3.json',registry)
    return item,path,registry


def test_registry_supersedes_legacy_and_does_not_backdate(tmp_path):
    item,path,reg=registry_fixture(tmp_path)
    put(tmp_path/'000300_broken_legacy.json',{'bad':'legacy is not active'})
    assert load_snapshot(tmp_path,'000300','2012-01-04')['members']==item['members']
    assert load_snapshot(tmp_path,'000300','2011-12-29') is None
    assert load_snapshot(tmp_path,'000852','2014-10-17') is None


@pytest.mark.parametrize('attack',['snapshot','source','resealed_members','missing','path_escape'])
def test_active_snapshot_fail_closed(tmp_path,attack):
    item,path,reg=registry_fixture(tmp_path)
    if attack=='snapshot':path.write_text('{}')
    if attack=='source':(path.parent/'source.json').write_text('{}')
    if attack=='missing':path.unlink()
    if attack=='path_escape':reg['snapshots'][0]['path']='../outside.json'
    if attack=='resealed_members':
        item['members'][0]='999999';reg['snapshots'][0]['sha256']=put(path,item)
    put(tmp_path/'active_registry_v3.json',reg)
    with pytest.raises((ValueError,FileNotFoundError)):
        load_snapshot(tmp_path,'000300','2012-01-04')


def test_snapshot_acceptance_not_promoted_to_whole_requested_range(tmp_path):
    item,_,_=registry_fixture(tmp_path)
    snap=load_snapshot(tmp_path,'000300','2012-01-04')
    ev=pd.DataFrame(columns=['dt','code','Chgsmp04'])
    mask=replay_membership(['2012-01-04'],snap['members'],ev,'000300',snap)
    audit=mask.attrs['universe_coverage']
    assert audit['membership_complete']
    assert audit['snapshot_content_acceptance']==item['acceptance']
    assert audit['requested_range']['start']=='2012-01-04'
    assert not audit['historical_publication_verified']
    assert audit['all_fields_pit_certified'] is False


def test_cardinality_alone_cannot_hide_invalid_event(tmp_path):
    item,_,_=registry_fixture(tmp_path)
    # Both operations are invalid, but naive set operations leave 300 members.
    ev=pd.DataFrame({'dt':['2012-01-04']*2,'code':['999999','000001'],'Chgsmp04':[2,1]})
    m=replay_membership(['2012-01-04'],item['members'],ev,'000300',item)
    assert not m.attrs['universe_coverage']['membership_complete']
    assert m.attrs['universe_coverage']['event_integrity_errors']


def test_v2_legacy_exclusion_is_reproducible():
    events=pd.DataFrame([dict(Indexcd='000300',Chgsmp01='2013-09-18',Chgsmp02='000333',Chgsmp04='1',Chgsmp06='2013-09-12')])
    master=pd.DataFrame([dict(Stkcd='000333',Listdt='2013-09-18')])
    kept,counts,_=exclude_out_of_scope(events,master,{},exclude_prelisting_announcement=True)
    assert kept.empty and counts['prelisting_announcement_is_exclusion']
