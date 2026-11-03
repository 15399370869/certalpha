import copy,hashlib,json
import pandas as pd
import pytest
from certalpha.limit_status_rulings import apply_limit_status_rulings
from certalpha.historical_source_replay import digest,verified_financial_values,replay_special_entitlement,reconcile_transfer_totals

@pytest.fixture
def source(tmp_path):
    p=tmp_path/'source.pdf';p.write_bytes(b'frozen original evidence')
    return tmp_path,{'path':'source.pdf','sha256':hashlib.sha256(p.read_bytes()).hexdigest()}

def status_case(source):
    root,b=source
    raw={'Stkcd':'600610','Trddt':'2012-08-28','Opnprc':'10.76','Clsprc':'10.76','Hiprc':'10.76','Loprc':'10.76',
        'LimitUp':'10.76','LimitDown':'9.74','PreClosePrice':'10.25','LimitStatus':'0.0'}
    rule={'code':raw['Stkcd'],'date':raw['Trddt'],'anomaly_id':'test-case','original':{k:v for k,v in raw.items() if k not in ('Stkcd','Trddt')},'corrected_status':1,'sources':[b]}
    return pd.DataFrame([raw]),rule

def apply(source,frame,rows):
    root,_=source;p=root/'registry.json';p.write_text(json.dumps({'rows':rows}),encoding='utf8')
    return apply_limit_status_rulings(frame,registry=p,root=root)

def test_status_corrects_only_flag_and_preserves_raw(source):
    f,r=status_case(source);old=f.copy(deep=True);got=apply(source,f,[r])
    pd.testing.assert_frame_equal(f,old)
    pd.testing.assert_frame_equal(got.drop(columns='LimitStatus'),f.drop(columns='LimitStatus'))
    assert got.iloc[0].LimitStatus=='1.0'
    assert got.attrs['limit_status_rulings_applied']==['test-case']

@pytest.mark.parametrize('attack',['changed_raw','missing_source','hash','escape','absolute','duplicate_rule','duplicate_raw','wrong_status','bad_bounds','no_sources','cached_wrong_hash'])
def test_status_fail_closed(source,attack):
    f,r=status_case(source);root,b=source;rules=[r]
    if attack=='changed_raw':f.loc[0,'Clsprc']='10.75'
    if attack=='missing_source':(root/'source.pdf').unlink()
    if attack=='hash':r['sources'][0]['sha256']='0'*64
    if attack=='escape':r['sources'][0]['path']='../source.pdf'
    if attack=='absolute':r['sources'][0]['path']=str(root/'source.pdf')
    if attack=='duplicate_rule':rules.append(copy.deepcopy(r))
    if attack=='duplicate_raw':f=pd.concat([f,f],ignore_index=True)
    if attack=='wrong_status':r['corrected_status']=-1
    if attack=='bad_bounds':f.loc[0,'Hiprc']='11';r['original']['Hiprc']='11'
    if attack=='no_sources':r['sources']=[]
    if attack=='cached_wrong_hash':r['sources'].append(dict(b,sha256='0'*64))
    with pytest.raises((ValueError,FileNotFoundError)):apply(source,f,rules)

def financial_case(source):
    _,b=source;raw={'assets':'123.45','missing':None}
    return raw,{'sources':[b],'review_status':'REVIEWED_CURRENT_CONSOLIDATED_COLUMNS','report_period':'2012-12-31','available_date':'2013-03-28',
        'raw_values_sha256':digest(raw),'fields':{'assets':{'value':'123.45','page':39,'label':'assets','column':'current consolidated'}}}

def test_financial_publication_boundary_and_missing_not_filled(source):
    raw,r=financial_case(source)
    assert verified_financial_values(r,raw,asof='2013-03-27',root=source[0])=={}
    assert verified_financial_values(r,raw,asof='2013-03-28',root=source[0])=={'assets':'123.45'}

def test_financial_explicit_unit_conversion(source):
    raw,r=financial_case(source);r['fields']['assets'].update(printed_value='0.00012345',unit_multiplier='1000000')
    assert verified_financial_values(r,raw,asof='2013-03-28',root=source[0])=={'assets':'123.45'}
    r['fields']['assets']['unit_multiplier']='10000'
    with pytest.raises(ValueError,match='unit conversion'):verified_financial_values(r,raw,asof='2013-03-28',root=source[0])

@pytest.mark.parametrize('attack',['raw','source','review','date','field','location','malformed_date'])
def test_financial_rejects_unbound_evidence(source,attack):
    raw,r=financial_case(source)
    if attack=='raw':raw['assets']='999'
    if attack=='source':(source[0]/'source.pdf').write_bytes(b'replaced')
    if attack=='review':r['review_status']='VALUE_OCCURRENCES_ONLY'
    if attack=='date':r['available_date']='2012-01-01'
    if attack=='field':r['fields']['assets']['value']='999'
    if attack=='location':r['fields']['assets'].pop('column')
    if attack=='malformed_date':r['available_date']='20130328'
    with pytest.raises(ValueError):verified_financial_values(r,raw,asof='2013-03-28',root=source[0])

def special_case(source):
    return {'event_id':'compensation','sources':[source[1]],'kind':'COMPENSATION_TRANSFER','publication_date':'2013-06-20',
        'record_date':'2013-06-21','available_date':'2013-06-25','allowed_roles':['ELIGIBLE_NON_DONOR_HOLDER'],
        'numerator':1,'denominator':3,'announced_shares':100,'distributed_shares':96,'retained_shares':4}

def replay(source,r,**kw):
    args=dict(shares=300,account_role='ELIGIBLE_NON_DONOR_HOLDER',record_date='2013-06-21',asof='2013-06-25',root=source[0]);args.update(kw)
    return replay_special_entitlement(r,**args)

def test_special_pending_then_credit_and_no_double_application(source):
    r=special_case(source);pending=replay(source,r,asof='2013-06-21')
    assert (pending['share_delta'],pending['pending_share_entitlement'])==(0,100)
    credited=replay(source,r,applied_events=pending['applied_events'])
    assert (credited['ending_shares'],credited['cash_delta'])==(400,'0')
    with pytest.raises(ValueError,match='already applied'):replay(source,r,applied_events=credited['applied_events'])

@pytest.mark.parametrize('attack',['fraction','unknown_role','wrong_record','date_conflict','future_holdings','source','negative','boolean','early_availability','unavailable_source'])
def test_special_guardrails(source,attack):
    r=special_case(source);kw={}
    if attack=='fraction':kw['shares']=100
    if attack=='unknown_role':kw['account_role']='UNKNOWN'
    if attack=='wrong_record':kw['record_date']='2013-06-20'
    if attack=='date_conflict':r['date_conflict']=True
    if attack=='future_holdings':kw['asof']='2013-06-20'
    if attack=='source':r['sources'][0]['sha256']='0'*64
    if attack=='negative':kw['shares']=-1
    if attack=='boolean':kw['shares']=True
    if attack=='early_availability':r['available_date']='2013-06-20'
    if attack=='unavailable_source':r['publication_date']='2013-06-26'
    with pytest.raises(ValueError):replay(source,r,**kw)

def test_restructuring_does_not_give_ordinary_holder_bonus(source):
    r=special_case(source);r.update(kind='NON_PRO_RATA_RESTRUCTURING',allowed_roles=['ORDINARY_SECONDARY_MARKET_HOLDER'])
    got=replay(source,r,account_role='ORDINARY_SECONDARY_MARKET_HOLDER')
    assert (got['share_delta'],got['cash_delta'],got['ending_shares'])==(0,'0',300)

def test_completed_transfer_retention_conserved(source):
    r=special_case(source)
    assert reconcile_transfer_totals(r,distributed=96,retained=4,announced=100,root=source[0])['conserved']
    with pytest.raises(ValueError):reconcile_transfer_totals(r,distributed=100,retained=4,announced=100,root=source[0])
    r['distributed_shares']=95
    with pytest.raises(ValueError,match='conservation'):reconcile_transfer_totals(r,distributed=95,retained=4,announced=100,root=source[0])
