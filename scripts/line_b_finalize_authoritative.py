"""Source-bound exchange listing state and supplier-semantic correction."""
from pathlib import Path
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
import json,re
import requests,pandas as pd
from certalpha.daily_sim_campaign import verified,save_new,sha

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'certalpha_runs/parallel_abcd_20261030/B'

def semantic_assertions(text):
    # These tokens must occur in supplier-served JavaScript, not third-party docs.
    required={'limit_up':'price_ceiling:t[47]','limit_down':'price_floor:t[48]','previous_close':'zsj:t[4]'}
    for name,term in required.items():
        if term not in text:raise ValueError('supplier mapping absent '+name)
    compact=re.sub(r'\s+','',text)
    if '昨收:' not in compact or 'this.props.codeState.hq[4]' not in text:
        raise ValueError('previous-close display label not verified')
    return {name:{'token':term,'excerpt':text[max(0,text.index(term)-90):text.index(term)+len(term)+140]} for name,term in required.items()}

def main():
    out=Path(json.loads((BASE/'authority_probe_latest.json').read_text())['run'])
    now=datetime.now(timezone.utc).isoformat();today=datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat()
    js=out/'tencent_bundle_js.body';text=js.read_text(encoding='utf8');proof=semantic_assertions(text)
    labelpos=text.index('this.props.codeState.hq[4]')
    proof['previous_close']['display_excerpt']=text[labelpos-180:labelpos+80]
    supplier_meta=verified(out/'tencent_bundle_js.json')
    save_new(out/'supplier_field_semantics.json',{'source_url':supplier_meta['url'],
        'page_source_url':'https://gu.qq.com/sh600018/gp','javascript_sha256':sha(js),'field_mapping':proof,
        'reference_field_4_means':'previous close only, not independently certified ex-right reference',
        'limits_scope':'vendor-published price ceiling/floor, not real-account fill permission'})
    risk={};events={};errors={}
    for board in ('0','1'):
        try:
            params={'sqlId':'PL_SSGSXX_FXJSBGPLB','domesticIndicator':'S','productType':board}
            r=requests.get('https://query.sse.com.cn/commonSoaQuery.do',params=params,
                headers={'Referer':'https://www.sse.com.cn/','User-Agent':'Mozilla/5.0'},timeout=15)
            p=out/('sse_risk_'+board+'.body');p.write_bytes(r.content);r.raise_for_status();j=r.json()
            result=j['result']
            if not isinstance(result,list):raise ValueError('risk list not a list')
            risk[board]=result
            save_new(out/('sse_risk_'+board+'.json'),{'url':r.url,'response_sha256':sha(p),'observed_at_utc':now,
                'rows':len(result),'whole_nonpaginated_result':True})
        except Exception as exc:errors['risk_'+board]=str(exc)
    try:
        r=requests.get('https://query.sse.com.cn/sseQuery/commonQuery.do',params={
            'sqlId':'COMMON_SSE_XXPL_JYTS_TFPXX_L','SEARCH_DATE':today,'isPagination':'true',
            'pageHelp.pageSize':10000,'pageHelp.pageNo':1},headers={'Referer':'https://www.sse.com.cn/'},timeout=15)
        p=out/'sse_suspension_day.body';p.write_bytes(r.content);r.raise_for_status();j=r.json()
        events=j
        save_new(out/'sse_suspension_day.json',{'url':r.url,'response_sha256':sha(p),'observed_at_utc':now,
            'query_date':today,'scope':'official daily event query; not assumed complete persistent-state reconstruction'})
    except Exception as exc:errors['suspension_day']=str(exc)
    ptr=json.loads((ROOT/'certalpha_runs/akshare_market_bridge/latest.json').read_text())
    codes=verified(Path(ptr['run'])/'membership/receipt.json')['codes']
    lookup={};refs={}
    for board in ('1','8'):
        p=out/('sse_'+board+'.parquet');f=pd.read_parquet(p)
        for idx,r in f.iterrows():lookup[str(r['A_STOCK_CODE'])]=({'listing_date_raw':r['LIST_DATE'],'name':r['SEC_NAME_CN'],
            'current_listed':True,'raw_delist_date':r['DELIST_DATE'],'raw_state_code':r['STATE_CODE']},str(p.resolve())+'#row='+str(idx))
        refs[str(p.resolve())]=sha(p)
    p=out/'szse.parquet';f=pd.read_parquet(p)
    for idx,r in f.iterrows():
        code=str(r['A股代码']).split('.')[0].zfill(6)
        lookup[code]=({'listing_date_raw':str(r['A股上市日期']),'name':r['A股简称'],'current_listed':True},str(p.resolve())+'#row='+str(idx))
    refs[str(p.resolve())]=sha(p)
    rows=[]
    for code in codes:
        item,ref=lookup.get(code,({},None));raw=str(item.get('listing_date_raw',''));date=pd.to_datetime(raw,errors='coerce')
        board='1' if code.startswith('688') else '0'
        boardrisk=risk.get(board);riskcodes={str(x.get('INSTRUMENT_ID','')) for x in boardrisk} if boardrisk is not None else None
        row={'instrument':code,'source_ref':ref,'official_current_listed':item.get('current_listed'),
            'official_current_delisted':False if item.get('current_listed') else None,
            'listing_date':None if pd.isna(date) else str(date.date()),'source_list_date_raw':raw,
            'name':item.get('name'),'observed_at_utc':now,'source_effective_scope':'current exchange list snapshot observed now; no historical publication timestamp inferred',
            'official_risk_warning':code in riskcodes if code.startswith('6') and riskcodes is not None else None,
            'risk_warning_basis':'SSE complete official risk-board query; not name inference' if code.startswith('6') and riskcodes is not None else None,
            'suspended':None,'partial_suspension':None,'buy_allowed':None,'sell_allowed':None,'M_trade':None,
            'state_membership_does_not_establish_order_permission':True}
        if code=='600018':row['listing_date_scope_note']='Exchange LIST_DATE=20000719 identifies predecessor security lineage; issuer overall listing 2006-10-26 is separately retained, never overwrites listing-date field'
        rows.append(row)
    save_new(out/'authoritative_state.json',{'rows':rows,'source_files_sha256':refs,
        'supplier_semantics_sha256':sha(out/'supplier_field_semantics.json'),
        'risk_queries_complete_boards':list(risk),'daily_event_query_has_complete_state_semantics':False})
    report={'requested':300,'official_listed_observations':sum(r['official_current_listed'] is True for r in rows),
        'official_listing_dates':sum(r['listing_date'] is not None for r in rows),
        'official_risk_warning_known':sum(r['official_risk_warning'] is not None for r in rows),
        'official_suspension_state_known':0,'M_trade_known':0,'errors':errors,
        'supplier_semantics_closed':['47 price_ceiling','48 price_floor','4 previous close'],
        'reference_price_exright_certified':False,'old_frozen_code_modified':False,
        'remaining':['SZSE explicit risk status feed; official name is not used as a negative-status substitute',
            'persistent full/partial suspension state and complete interval source',
            'side-specific order permission and independent exchange ex-right reference'],
        'state_path':str((out/'authoritative_state.json').resolve()),'state_sha256':sha(out/'authoritative_state.json')}
    save_new(out/'report.json',report)
    (BASE/'authoritative_latest.json').write_text(json.dumps({'run':str(out.resolve()),'report_sha256':sha(out/'report.json')},indent=2),encoding='utf8')
    print(json.dumps(report,ensure_ascii=True,indent=2))

if __name__=='__main__':main()
