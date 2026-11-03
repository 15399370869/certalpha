"""Reproduce narrowly reviewed evidence decisions; unresolved cases stay blocked."""
from pathlib import Path
from fractions import Fraction
from decimal import Decimal
import hashlib,json,sys
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.historical_source_replay import digest,verified_financial_values,replay_special_entitlement,reconcile_transfer_totals
from certalpha.limit_status_rulings import apply_limit_status_rulings
from certalpha.csmar_limit_guard import require_consistent_limits
from certalpha.production_anomalies import ProductionDataBlocked
OUT=ROOT/'certalpha_runs/historical_source_adjudication_20261103_v1'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(name,obj):(OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def binding(p):return {'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}

def limits():
    report=read(OUT/'limit_adjudication.json')
    frame=pd.DataFrame([dict(r['original'],Stkcd=r['code'],Trddt=r['date'],code=r['code'],dt=pd.Timestamp(r['date'])) for r in report['rows']])
    before=frame.copy(deep=True);corrected=apply_limit_status_rulings(frame)
    pd.testing.assert_frame_equal(frame,before)
    passed=0;blocked=0
    for i,r in enumerate(report['rows']):
        try:require_consistent_limits(corrected.iloc[[i]])
        except ProductionDataBlocked:
            blocked+=1;r['release_status']='QUARANTINED_PENDING_RULE_AND_EVENT_BINDING'
        else:
            if r['anomaly_id'] not in corrected.attrs['limit_status_rulings_applied']:raise ValueError('unregistered release')
            passed+=1;r['release_status']='STATUS_ONLY_CORRECTED_WITH_BOUND_SOURCES'
        r['verified_status_after']=None if pd.isna(corrected.iloc[i].LimitStatus) else str(corrected.iloc[i].LimitStatus)
    if (passed,blocked)!=(64,305):raise ValueError('unexpected adjudication result')
    report.update(released=passed,still_quarantined=blocked,raw_input_unchanged=True,
        registry=binding(ROOT/'profiles/pku_certalpha/limit_status_rulings_2012_2014_v1.json'),
        boundary='369 price matches are a cross-service check, not proven independent upstreams; 64 status-only rulings do not certify ST or exchange limit levels.')
    write('limit_adjudication.json',report);pd.DataFrame(report['rows']).to_csv(OUT/'limit_adjudication.csv',index=False,encoding='utf-8-sig')
    return {'total':369,'status_only_corrected':passed,'still_quarantined':blocked}

def financial(receipts):
    # Manually checked original PDF consolidated statements and current-year columns.
    locations={'total_assets':(39,'资产总计'),'total_liab':(40,'负债合计'),'equity':(40,'所有者权益合计'),
        'equity_parent':(40,'归属于母公司所有者权益合计'),'minority_eq':(40,'少数股东权益'),
        'goodwill':(39,'商誉'),'cash':(38,'货币资金'),'inventory':(38,'存货'),'receiv':(38,'应收账款'),
        'intangible':(39,'无形资产'),'defer_tax_ast':(39,'递延所得税资产'),'shares':(40,'实收资本（或股本）'),
        'net_profit':(44,'归属于母公司所有者的净利润'),'revenue':(43,'营业收入'),
        'op_cost':(43,'营业成本'),'income_tax':(44,'所得税费用')}
    steel_locations={k:(63 if k in {'total_assets','cash','inventory','receiv','intangible','defer_tax_ast'} else 65 if k in {'net_profit','revenue','op_cost','income_tax'} else 64,v[1]) for k,v in locations.items() if k!='goodwill'}
    steel_locations.update(short_loan=(64,'短期借款'),long_loan=(64,'长期借款'))
    rules=[];checks=[]
    for row in read(OUT/'financial_version_evidence.json')['rows']:
        if row['code'] not in {'000554','000898'}:continue
        code=row['code'];ident='62285796' if code=='000554' else '63752231'
        source=next(r for r in receipts if r['code']==code and r['announcement_id']==ident)
        loc=locations if code=='000554' else steel_locations;unit=1 if code=='000554' else 1000000
        fields={k:{'value':v,'printed_value':str(Decimal(v)/unit),'unit_multiplier':str(unit),'page':loc[k][0],'label':loc[k][1],
            'column':row['report_period'][:4]+'年本期金额 / 期末余额；合并报表'} for k,v in row['source_values'].items() if k in loc}
        rule={'rule_id':code+'_'+row['report_period'].replace('-','')+'_'+row['table'],'code':code,'report_period':row['report_period'],
            'publication_date':source['publication_date'],'available_date':source['publication_date'],
            'intraday_boundary':'date-level only; no assertion of availability before market open',
            'review_status':'REVIEWED_CURRENT_CONSOLIDATED_COLUMNS','raw_values_sha256':digest(row['source_values']),
            'raw_values':row['source_values'],'fields':fields,'sources':[{'path':source['path'],'sha256':source['sha256']},
                {'path':row['raw_file'],'sha256':row['raw_file_sha256']}],
            'rejected_provider_date':row['raw_identity']['DeclareDate'],
            'boundary':'Field-scoped recovery. Blank/zero unmapped fields remain unknown; original row is still quarantined; not a global PIT release.'}
        available=source['publication_date']
        for when in [row['report_period'],str((pd.Timestamp(available)-pd.Timedelta(days=1)).date()),available]:
            result=verified_financial_values(rule,row['source_values'],asof=when,root=ROOT)
            if bool(result)!=(when>=available):raise ValueError('publication replay failed')
            checks.append({'rule_id':rule['rule_id'],'asof':when,'visible_fields':len(result),'passed':True})
        rules.append(rule)
    write('reviewed_financial_field_rules.json',{'rules':rules,'replay_checks':checks,'fields_reviewed':sum(len(r['fields']) for r in rules),'production_bulk_release':False})
    return {'source_candidates':80,'fully_matched_numeric_occurrence_rows':75,'reviewed_rows':len(rules),'reviewed_nonzero_fields':sum(len(r['fields']) for r in rules),'unreviewed_rows':80-len(rules),'bulk_release':False}

def specials(receipts):
    # Original implementation announcements. Confirmation documents are audit-only,
    # excluded from the pre-announced entitlement calculation.
    specs=[
      ('000035','61843804','2012-11-30','2012-11-30',38947147,None),
      ('000751','63415685','2013-12-31','2013-12-31',299735988,'63444245'),
      ('000972','62133369','2013-02-22','2013-02-22',289230250,None),
      ('000155','1202868053','2016-12-13','2016-12-13',800000000,'1202883890'),
      ('002608','1202925335','2016-12-27','2016-12-27',519931171,None),
      ('600817','61340010','2012-07-30','2012-08-01',32182016,'61364899'),
      ('000935','62597142','2013-06-21','2013-06-25',22246847,'62610192'),
      ('002131','62590484','2013-06-21','2013-06-25',2380510,'62612274')]
    rules=[];results=[]
    original=ROOT/'certalpha_runs/historical_pit_hardening_20261103_v1/special_action_quarantine.json'
    identities={x['event_key'][0]:x for x in read(original)['rejected']}
    for code,ident,record,available,total,confirmation in specs:
        doc=next(r for r in receipts if r['code']==code and r['announcement_id']==ident)
        sources=[{'path':doc['path'],'sha256':doc['sha256']}]
        compensation=code in {'000935','002131'}
        role='ELIGIBLE_NON_DONOR_HOLDER' if compensation else 'ORDINARY_SECONDARY_MARKET_HOLDER'
        rule={'event_id':code+'_'+record,'code':code,'publication_date':doc['publication_date'],
            'record_date':record,'available_date':available,'kind':'COMPENSATION_TRANSFER' if compensation else 'NON_PRO_RATA_RESTRUCTURING',
            'allowed_roles':[role],'sources':sources,'source_url':doc['url'],'date_conflict':code=='600817',
            'announced_shares':total,'ordinary_ex_rights_applied':False,
            'boundary':'Dedicated scenario replay, not broker-certified allocations or complete historical settlement.'}
        rule.update(provider_event_key=identities[code]['event_key'],provider_source_ref=identities[code]['source_ref'],
            provider_source_sha256=identities[code]['source_sha256'],original_quarantine_binding=binding(original))
        if code=='000935':rule.update(numerator=78603384,denominator=537258616,excluded_holders=['拉法基中国','拉法基四川非流通股'],fractional_rule='Full-register largest remainder, or broker receipt required')
        if code=='002131':rule.update(numerator=2380510,denominator=301120000,excluded_holders=['长沙天鹅原股东'],fractional_rule='Full-register largest remainder, or broker receipt required')
        if code=='600817':rule['date_conflict_detail']='Implementation page 1 says July 30; page 2 says July 26. August 1 transfer receipt does not establish individual record-date ownership.'
        shares=Fraction(rule['numerator'],rule['denominator']).denominator if compensation else 1000
        try:
            result=replay_special_entitlement(rule,shares=shares,account_role=role,record_date=record,asof=available,root=ROOT)
        except ValueError as e:
            if code!='600817':raise
            result={'status':'BLOCKED','reason':str(e)}
        result.update(code=code,input_is_synthetic_opening_position=True,actual_account_certified=False)
        if compensation:
            pending=replay_special_entitlement(rule,shares=shares,account_role=role,record_date=record,asof=record,root=ROOT)
            result['pending_before_availability']=pending
            try:replay_special_entitlement(rule,shares=1000,account_role=role,record_date=record,asof=available,root=ROOT)
            except ValueError as e:result['fractional_1000_shares_rejected']=str(e)
            else:raise ValueError('fractional holdings unexpectedly accepted')
        if confirmation:
            completion=next(r for r in receipts if r['code']==code and r['announcement_id']==confirmation)
            rule['completion_source']={'path':completion['path'],'sha256':completion['sha256'],'publication_date':completion['publication_date'],'url':completion['url']}
            if code in {'000935','002131','600817'}:
                retained=96 if code=='000935' else 0
                settlement=dict(rule,sources=sources+[rule['completion_source']],distributed_shares=total-retained,retained_shares=retained)
                result['issuer_completed_transfer_reconciliation']=reconcile_transfer_totals(settlement,distributed=total-retained,retained=retained,announced=total,root=ROOT)
                result['issuer_completed_transfer_reconciliation']['knowledge_available_date']=completion['publication_date']
        rules.append(rule);results.append(result)
    write('special_event_rules.json',{'rules':rules,'ordinary_settlement_guard_retained':True})
    write('special_event_replay.json',{'results':results,'source_rule_replays_passed':7,'account_replay_blocked':1,
        'actual_account_certification':False,'issuer_completed_transfer_reconciliations':3,'not_full_portfolio_replay':True})
    return {'source_rule_replays_passed':7,'source_date_conflict_blocked':1,'issuer_transfer_reconciliations':3,'actual_accounts_certified':0}

def indices():
    sources=read(OUT/'rule_index_sources.json')
    frames=[];raw_bindings=[]
    for year in range(2012,2017):
        for p in sorted((ROOT/'data_csmar/IDX_Samples').glob(str(year)+'*.parquet')):
            frames.append(pd.read_parquet(p));raw_bindings.append(binding(p))
    all_rows=pd.concat(frames,ignore_index=True);all_rows=all_rows[all_rows.Indexcd.isin(['000300','000852'])]
    bindings=[];event_checks=[]
    for tag,effective,publication in [('201406','2014-06-16','2014-06-03'),('201412','2014-12-15','2014-12-01'),('201506','2015-06-15','2015-06-01')]:
        xls=OUT/'rules_index'/f'csi300_{tag}_list.xls'
        notice=next(x for x in sources if x['id']==f'csi300_{tag}_notice')
        for index in ['000300','000852']:
            pairs=set()
            for sheet,direction in [('调入','1'),('调出','2')]:
                df=pd.read_excel(xls,sheet_name=sheet,dtype=str);f=df[df.iloc[:,0].str.zfill(6).eq(index)]
                pairs.update((str(code).zfill(6),direction) for code in f.iloc[:,2])
            if not pairs:continue
            group=all_rows[all_rows.Indexcd.eq(index)&all_rows.Chgsmp01.eq(effective)]
            actual=set(zip(group.Chgsmp02.str.zfill(6),group.Chgsmp04.astype(str)))
            passed=pairs==actual and len(group)==len(actual) and bool(group.Chgsmp06.eq(publication).all())
            event_checks.append({'index':index,'effective_date':effective,'official_count':len(pairs),'provider_count':len(group),'passed':passed,
                'only_official':sorted(pairs-actual),'only_provider':sorted(actual-pairs)})
            if not passed:continue
            bindings.extend(dict(index=index,code=c,direction=d,effective_date=effective,publication_date=publication,
                official_list=binding(xls),notice=notice,status='OFFICIAL_ANNOUNCEMENT_AND_LIST_BOUND') for c,d in sorted(pairs))
    census=[]
    for index,g in all_rows.groupby('Indexcd'):
        bound=sum(r['index']==index for r in bindings)
        prelaunch=int(g.Chgsmp01.lt('2014-10-17').sum()) if index=='000852' else 0
        census.append({'index':index,'raw_adjustment_rows_2012_2016':len(g),'bound_rows_this_run':bound,'remaining_unbound_rows':len(g)-bound,
            'prelaunch_backfilled_rows_not_contemporaneous':prelaunch,'postlaunch_rows':len(g)-prelaunch,'postlaunch_unbound_rows':len(g)-prelaunch-bound,
            'initial_roster_verified':False,'full_membership_pit_certified':False})
    correction=all_rows[all_rows.Indexcd.eq('000852')&all_rows.Chgsmp01.eq('2014-12-16')]
    write('index_announcement_bindings.json',{'rows':bindings,'coverage':census,'event_checks':event_checks,'raw_sources':raw_bindings,
        'unverified_following_day_correction_rows':correction.to_dict(orient='records'),
        'following_day_boundary':'Provider entries reverse the two mismatched removals on Dec 16. This does not prove Dec 15 membership or the publication time of a correction.',
        'boundary':'Only exactly matched dated events are bound. No initial roster inferred from news, current members or adjustment inversion.'})
    return {'bound_event_rows':len(bindings),'coverage':census,'initial_rosters_certified':0}

def main():
    receipts=read(OUT/'collection.json')['receipts']
    result={'financial':financial(receipts),'limits':limits(),'special_actions':specials(receipts),'index':indices(),
        'global_pit_certified':False,'overall_status':'PARTIAL_SOURCE_ADJUDICATION_WITH_EXPLICIT_BLOCKS'}
    write('adjudication_summary.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
