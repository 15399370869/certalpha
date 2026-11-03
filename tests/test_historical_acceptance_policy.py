import copy,json,shutil
from pathlib import Path
import pandas as pd
import pytest
from certalpha.historical_acceptance_policy import (compare_ohlc,exclude_out_of_scope,apply_index_policy,POLICY,ROOT)

@pytest.mark.parametrize('value,expected',[('100',True),('103',True),('97',True),('103.000001',False),('96.999999',False),('0',False),('-1',False),('NaN',False),('Infinity',False),(None,False)])
def test_3percent_each_field_inclusive(value,expected):
    observed=dict.fromkeys(['open','high','low','close'],'100');observed['high']=value
    reference=dict.fromkeys(observed,'100')
    assert compare_ohlc(observed,reference)['accepted']==expected

@pytest.mark.parametrize('value',['0','-1','NaN','Infinity',None])
def test_bad_reference_is_not_small_error(value):
    obs=dict.fromkeys(['open','high','low','close'],'100');ref=dict(obs,low=value)
    assert not compare_ohlc(obs,ref)['accepted']

def event(code,effective,published,index='000852'):
    return {'Indexcd':index,'Chgsmp01':effective,'Chgsmp02':code,'Chgsmp04':'1','Chgsmp06':published}

def test_two_exclusions_overlap_and_initial_notice_retained():
    raw=pd.DataFrame([event('000001','2014-01-01','2013-12-01'),event('000002','2014-01-01','2013-12-01'),
        event('000002','2014-11-01','2014-10-01'),event('000003','2014-10-17','2014-09-18'),event('000004','2014-11-01','2014-10-20')])
    master=pd.DataFrame({'Stkcd':['000001','000002','000003'],'Listdt':['2000-01-01','2014-10-15','2001-01-01']})
    result,counts,detail=exclude_out_of_scope(raw,master,{'000852':'2014-10-17'})
    assert counts['pre_index_launch']==2
    assert counts['pre_security_listing_union']==1
    assert counts['overlap_index_and_security']==1
    assert counts['excluded_union']==2
    assert counts['unknown_listing_rows_retained']==1
    assert counts['pre_security_listing_announcement']==2
    assert counts['prelisting_announcements_retained']==1
    assert result.Chgsmp02.tolist()==['000002','000003','000004']
    assert len(raw)==5

def test_conflicting_listing_date_is_unknown_not_minimum_guess():
    raw=pd.DataFrame([event('600018','2004-01-01','2003-12-01','000300')])
    master=pd.DataFrame({'Stkcd':['600018','600018'],'Listdt':['2000-07-19','2006-10-26']})
    kept,count,_=exclude_out_of_scope(raw,master,{})
    assert len(kept)==1 and count['unknown_listing_rows_retained']==1
    assert count['ambiguous_listing_codes']==['600018']

@pytest.fixture
def official_case(tmp_path):
    config=json.loads(POLICY.read_text(encoding='utf8'));r=config['index_event_rulings'][0]
    for b in r['sources']:
        p=tmp_path/b['path'];p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/b['path'],p)
    # Reconstruct the archived conflicting supplier event, not the corrected rows.
    original=pd.DataFrame(r['official_rows']);original.loc[original.Chgsmp02.eq('002505')&original.Chgsmp04.eq('2'),'Chgsmp02']='002085'
    original.loc[original.Chgsmp02.eq('601872')&original.Chgsmp04.eq('2'),'Chgsmp02']='300228'
    catch=pd.DataFrame([event(code,'2014-12-16','2014-12-16') for code in ['300228','002085','002505','601872']]);catch.loc[2:,'Chgsmp04']='2'
    raw=pd.concat([original,catch],ignore_index=True)
    master=pd.DataFrame({'Stkcd':raw.Chgsmp02.unique(),'Listdt':'2000-01-01'})
    return tmp_path,config,raw,master

def run_case(case):
    root,config,raw,master=case;p=root/'policy.json';p.write_text(json.dumps(config),encoding='utf8')
    return apply_index_policy(raw,master,p,root)

def test_official_precedence_supersedes_catchup(official_case):
    before=official_case[2].copy();corrected,_=run_case(official_case)
    assert len(corrected)==182
    assert not corrected.Chgsmp01.eq('2014-12-16').any()
    removed=set(corrected.loc[corrected.Chgsmp04.eq('2'),'Chgsmp02'])
    assert {'002505','601872'}<=removed and not {'002085','300228'}&removed
    pd.testing.assert_frame_equal(before,official_case[2])

def test_original_event_correction_does_not_need_future_catchup(official_case):
    full,_=run_case(official_case)
    root,config,raw,master=official_case
    prefix,_=run_case((root,config,raw[raw.Chgsmp01.le('2014-12-15')].copy(),master))
    keys=['Indexcd','Chgsmp01','Chgsmp02','Chgsmp04','Chgsmp06']
    pd.testing.assert_frame_equal(full[keys].sort_values(keys).reset_index(drop=True),prefix[keys].sort_values(keys).reset_index(drop=True))

@pytest.mark.parametrize('attack',['source_hash','attachment_changed','provider_row','catchup_row','orphan_catchup','configured_fake_code','missing_source'])
def test_official_fail_closed(official_case,attack):
    root,c,raw,m=official_case;r=c['index_event_rulings'][0]
    if attack=='source_hash':r['sources'][0]['sha256']='0'*64
    if attack=='attachment_changed':(root/r['attachment_path']).write_bytes(b'changed')
    if attack=='provider_row':raw.loc[0,'Chgsmp02']='999999'
    if attack=='catchup_row':raw.loc[len(raw)-1,'Chgsmp02']='999999'
    if attack=='orphan_catchup':official_case=(root,c,raw.iloc[-4:].copy(),m)
    if attack=='configured_fake_code':r['official_rows'][0]['Chgsmp02']='999999'
    if attack=='missing_source':r['sources']=[]
    with pytest.raises(ValueError):run_case(official_case)

def test_live_start_applies_to_both_public_loaders(monkeypatch):
    from certalpha import csmar_loader,pit_data
    assert csmar_loader._UNIVERSE_LIVE_START['zz1000']==pd.Timestamp('2014-10-17')
    with pytest.raises(ValueError):pit_data._load_base_bundle(pd.Timestamp('2012-01-01'),pd.Timestamp('2014-10-16'),'zz1000')
    with pytest.raises(ValueError):csmar_loader.load_csmar_bundle('20120101','20141016','zz1000')
