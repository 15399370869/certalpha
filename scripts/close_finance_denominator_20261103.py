"""Separate true date gaps from scope/identity issues; materialize expected keys."""
import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

from pathlib import Path
import hashlib,json
import polars as pl
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'certalpha_runs/state_rights_finance_closure_20261103_v1'
DATA=ROOT/'data_csmar';START='2015-01-01';END='2026-09-11'
BOUND={}


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def scan(t):
    files=sorted((DATA/t).glob('*.parquet'))
    for p in files:BOUND[str(p)]=sha(p)
    return pl.scan_parquet(files)


def dump(n,x):
    (OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    resset_raw=Path(_ca_path('CERTALPHA_USER_ROOT', '/Documents/Codex/2026-10-09/d3-freeze/finance_source_audit/resset_delisting_20261102/RESSET_DELINFO_1.xlsx'))
    BOUND[str(resset_raw)]='6c3e35e20fea0f32fec619464af7dfd87fde4d12e4ab51214a65d79878a457f5'
    if sha(resset_raw)!=BOUND[str(resset_raw)]:raise ValueError('RESSET original source changed')
    market=scan('TRD_Dalyr').filter(pl.col('Trddt').is_between(pl.lit(START),pl.lit(END)) & pl.col('Markettype').cast(pl.Float64).is_in([1.,4.,16.,32.,64.])).select('Stkcd','Trddt').collect()
    codes=market.select('Stkcd').unique()
    master=scan('AF_Co').group_by('Stkcd').agg(pl.col('Listdt').min()).collect()
    source=ROOT/'certalpha_runs/full_data_certification_20261103_v1/financial_unknown_availability.csv'
    BOUND[str(source)]=sha(source)
    missing=pl.read_csv(source,schema_overrides={'Stkcd':pl.String})
    fin=missing.join(codes.with_columns(pl.lit(True).alias('observed_a')),on='Stkcd',how='left').join(master,on='Stkcd',how='left')
    fin=fin.with_columns(pl.when(pl.col('observed_a').fill_null(False) & (pl.col('rp')<pl.col('Listdt'))).then(pl.lit('BEFORE_CURRENT_CODE_LISTING_DATE'))
        .when(pl.col('observed_a').fill_null(False)).then(pl.lit('OBSERVED_A_UNRESOLVED'))
        .when(pl.col('Stkcd').str.starts_with('2')|pl.col('Stkcd').str.starts_with('900')).then(pl.lit('B_SHARE_OUTSIDE_A_SCOPE'))
        .otherwise(pl.lit('UNRESOLVED_SECURITY_IDENTITY')).alias('classification'))
    fin.write_csv(OUT/'financial_date_gap_classification.csv')
    pre=scan('FIN_PreDisclosure').select('Stkcd','Accper','Actudt').filter(pl.col('Actudt').is_not_null()).collect()
    balances=scan('FS_Combas').filter(pl.col('Stkcd').is_in(['001872','000022','001914','000043']) & (pl.col('Typrep')=='A') & (pl.col('IfCorrect')=='0.0')).collect()
    numeric=[c for c,dtype in balances.schema.items() if dtype.is_numeric()]
    proposals=[]
    alias_sources=json.loads((OUT/'alias_sources.json').read_text(encoding='utf-8'))
    for new,old,start in [('001872','000022','2018-12-26'),('001914','000043','2019-12-16')]:
        proof=next(x for x in alias_sources if x['code']==new)
        BOUND[proof['path']]=proof['sha256']
        for row in missing.filter((pl.col('Stkcd')==new) & (pl.col('IfCorrect').cast(pl.Float64)==0)).iter_rows(named=True):
            period=row['rp'];p=pre.filter((pl.col('Stkcd')==old)&(pl.col('Accper')==period))
            nr=balances.filter((pl.col('Stkcd')==new)&(pl.col('Accper')==row['Accper']))
            oldrows=balances.filter((pl.col('Stkcd')==old)&(pl.col('Accper')==row['Accper']))
            if not p.height or nr.height!=1 or oldrows.height!=1:continue
            n,o=nr.to_dicts()[0],oldrows.to_dicts()[0]
            if any(n[k]!=o[k] for k in numeric):continue
            actual=p['Actudt'].min()
            proposals.append({'code':new,'old_code':old,'report_period':period,'source_Accper':row['Accper'],
                'actual_publication_date':actual,'new_code_available_from':max(actual,start),'alias_effective_date':start,
                'equal_numeric_fields':len(numeric),'source_url':proof['url'],'source_pdf_sha256':proof['sha256'],
                'numeric_sha256':hashlib.sha256(json.dumps({k:n[k] for k in sorted(numeric)},sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                'source_pdf_path':str(Path(proof['path']).relative_to(ROOT)),
                'status':'METADATA_RECOVERED_EXACT_BALANCE_SHEET_MATCH'})
    dump('financial_alias_date_recovery.json',{'rows':proposals,'count':len(proposals),
        'boundary':'Only exact matching original balance sheets; no revised rows or other statement fields auto-filled. New-code access cannot predate code activation.'})
    (ROOT/'profiles/pku_certalpha/financial_date_supplements_20261103_v1.json').write_text(json.dumps(
        {'version':'balance-sheet-first-disclosure-alias-v1','table':'FS_Combas','numeric_fields':sorted(numeric),'rows':proposals},ensure_ascii=False,indent=2),encoding='utf-8')
    dump('financial_date_closure.json',{'original_unknown_metadata_rows':missing.height,
        'classification':fin.group_by('classification').len().to_dicts(),'recovered_alias_metadata_rows':len(proposals),
        'missing_after_current_code_listing':fin.filter(pl.col('classification')=='OBSERVED_A_UNRESOLVED').height,
        'prelisting_reports_still_need_publication_evidence':True,'full_financial_PIT_certified':False,
        'correction':'The earlier 9123 total was not an A-share post-listing missing-publication count.'})
    print('Finance classified',fin.group_by('classification').len().to_dicts(),'alias recovered',len(proposals),flush=True)

    # A calendar from a separately collected index series, not target-stock rows.
    calendar=scan('IDX_Idxtrd').filter((pl.col('Indexcd')=='000300')&pl.col('Idxtrd01').is_between(pl.lit(START),pl.lit(END))).select(pl.col('Idxtrd01').alias('Trddt')).unique().collect().sort('Trddt')
    calendar.write_csv(OUT/'reference_index_sessions.csv')
    observed_calendar=market.select('Trddt').unique()
    missing_sessions=calendar.join(observed_calendar,on='Trddt',how='anti')
    extra_sessions=observed_calendar.join(calendar,on='Trddt',how='anti')
    events=scan('SPT_LTDSTACHG').filter(pl.col('Stkstatac')=='终止上市').group_by('Stkcd').agg(pl.col('Execudt').min().alias('terminal')).collect()
    # Restrict provisional denominator to identifiable Shanghai/Shenzhen A codes.
    intervals=master.filter(pl.col('Stkcd').str.contains(r'^(000|001|002|003|300|301|302|600|601|603|605|688|689)\d{3}$')).join(events,on='Stkcd',how='left')
    # Bound known legacy codes at their officially announced code migration.
    intervals=intervals.with_columns(pl.when(pl.col('Stkcd')=='000022').then(pl.lit('2018-12-26'))
        .when(pl.col('Stkcd')=='000043').then(pl.lit('2019-12-16')).otherwise(pl.col('terminal')).alias('terminal'))
    rp=OUT/'resset_master_normalized.parquet';BOUND[str(rp)]=sha(rp)
    resbase=pl.read_parquet(rp).filter((pl.col('StkType')=='A') & pl.col('ExchFlg').is_in([1,2])).select(
        pl.col('StkCdoTrd').cast(pl.Int64).cast(pl.String).str.zfill(6).alias('Stkcd'),
        pl.col('DelstDt').cast(pl.String).str.slice(0,10).alias('resset_terminal')).unique()
    unique_end=resbase.filter(pl.len().over('Stkcd')==1)
    intervals=intervals.join(unique_end,on='Stkcd',how='left').with_columns(pl.coalesce('terminal','resset_terminal').alias('terminal'))
    intervals.write_csv(OUT/'provisional_security_intervals.csv')
    expected=intervals.join(calendar,how='cross').filter((pl.col('Trddt')>=pl.col('Listdt')) & (pl.col('terminal').is_null()|(pl.col('Trddt')<pl.col('terminal')))).select('Stkcd','Trddt')
    susp=scan('LIQ_SUSPENSION').filter((pl.col('AllDay')=='Y')&pl.col('Suspdate').is_between(pl.lit(START),pl.lit(END))).select('Stkcd',pl.col('Suspdate').alias('Trddt')).unique().collect()
    gaps=expected.join(market,on=['Stkcd','Trddt'],how='anti')
    explained=gaps.join(susp,on=['Stkcd','Trddt'])
    unexplained=gaps.join(susp,on=['Stkcd','Trddt'],how='anti')
    unexplained.write_parquet(OUT/'provisional_unexplained_stock_days.parquet')
    expected.write_parquet(OUT/'provisional_expected_stock_days.parquet')
    unexplained.group_by('Stkcd').agg(pl.len().alias('missing_days'),pl.col('Trddt').min().alias('first'),pl.col('Trddt').max().alias('last')).sort('missing_days',descending=True).write_csv(OUT/'provisional_missing_by_code.csv')

    # Truly separate supplier, but this file is a delisting/NEEQ roster, not all active A stocks.
    rp=OUT/'resset_master_normalized.parquet';BOUND[str(rp)]=sha(rp)
    res=pl.read_parquet(rp).filter((pl.col('StkType')=='A') & pl.col('ExchFlg').is_in([1,2]))
    res=res.select(pl.col('StkCdoTrd').cast(pl.Int64).cast(pl.String).str.zfill(6).alias('Stkcd'),
        pl.col('LstDt').cast(pl.String).str.slice(0,10).alias('Listdt'),pl.col('DelstDt').cast(pl.String).str.slice(0,10).alias('terminal')).unique()
    dup=res.group_by('Stkcd').len().filter(pl.col('len')>1)
    ambiguous=set(dup['Stkcd'].to_list())|{'601975'}
    res=res.filter(~pl.col('Stkcd').is_in(list(ambiguous)))
    rex=res.join(calendar,how='cross').filter((pl.col('Trddt')>=pl.col('Listdt')) & pl.col('terminal').is_not_null() & (pl.col('Trddt')<pl.col('terminal'))).select('Stkcd','Trddt')
    rgaps=rex.join(market,on=['Stkcd','Trddt'],how='anti');runexpl=rgaps.join(susp,on=['Stkcd','Trddt'],how='anti')
    runexpl.write_parquet(OUT/'resset_expected_unexplained_days.parquet')
    rex.write_parquet(OUT/'resset_expected_retired_stock_days.parquet')
    terminal_docs=json.loads((OUT/'terminal_gap_receipts.json').read_text(encoding='utf-8'))
    last_days={'600175':'2020-08-07','603003':'2025-06-30','600804':'2025-06-30','600193':'2026-06-29'}
    explained_terminal=[]
    for r in runexpl.iter_rows(named=True):
        code=r['Stkcd']
        if code in last_days and r['Trddt']>last_days[code]:
            doc=next(x for x in terminal_docs if x['code']==code)['receipts'][0]
            BOUND[doc['path']]=doc['sha256']
            explained_terminal.append({**r,'last_trading_date':last_days[code],'classification':'AFTER_FINAL_TRADING_BEFORE_DELISTING',
                'source_url':doc['url'],'source_sha256':doc['sha256']})
    dump('terminal_nontrading_days.json',explained_terminal)
    extra_sources=json.loads((OUT/'denominator_extra_sources.json').read_text(encoding='utf-8'))
    for item in extra_sources:BOUND[item['path']]=item['sha256']
    # 600849 was renamed before this audit's 2015 start; it is not a second live security.
    final_expected=expected.filter(pl.col('Stkcd')!='600849')
    final_gaps=final_expected.join(market,on=['Stkcd','Trddt'],how='anti').join(susp,on=['Stkcd','Trddt'],how='anti')
    event_exempt=pl.DataFrame([{'Stkcd':r['Stkcd'],'Trddt':r['Trddt']} for r in explained_terminal]+[{'Stkcd':'000022','Trddt':'2018-12-25'}])
    final_unexplained=final_gaps.join(event_exempt,on=['Stkcd','Trddt'],how='anti')
    final_expected.write_parquet(OUT/'reviewed_expected_stock_days.parquet')
    final_unexplained.write_csv(OUT/'reviewed_unexplained_stock_days.csv')
    shsz=market.filter(pl.col('Stkcd').str.contains(r'^(000|001|002|003|300|301|302|600|601|603|605|688|689)\d{3}$'))
    outside=shsz.join(final_expected,on=['Stkcd','Trddt'],how='anti')
    outside.write_parquet(OUT/'observed_outside_provisional_lifecycle.parquet')
    dump('historical_denominator.json',{'scope':'2015-01-01..2026-09-11; Shanghai/Shenzhen A; Beijing excluded; complex relisting intervals not certified; RESSET subset exclusions listed separately',
        'calendar_sessions':calendar.height,'index_sessions_missing_from_target_panel':missing_sessions.height,'target_dates_not_in_index_calendar':extra_sessions.height,
        'provisional_master_codes':intervals.height,'provisional_expected_stock_days':expected.height,'missing_price_rows':gaps.height,
        'missing_but_full_day_suspension':explained.height,'unexplained_provisional_stock_days':unexplained.height,
        'resset_independent_master_codes':res.height,'resset_expected_stock_days':rex.height,'resset_missing_price_days':rgaps.height,
        'resset_unexplained_after_suspension':runexpl.height,'resset_excluded_ambiguous_codes':sorted(ambiguous),
        'resset_explained_terminal_nontrading_days':len(explained_terminal),
        'resset_unexplained_after_event_review':runexpl.height-len(explained_terminal),
        'reviewed_expected_stock_days':final_expected.height,'reviewed_unexplained_missing_days':final_unexplained.height,
        'observed_shsz_rows_outside_master_intervals':outside.height,
        'calendar_source':'CSMAR separate CSI300 index observations; not an independently certified exchange calendar',
        'master_source':'CSMAR AF_Co + first terminal events; independent RESSET retired subset separately evaluated',
        'full_market_denominator_certified':False,'status':'DENOMINATORS_MATERIALIZED_WITH_EXPLICIT_LIMITS'})
    print('Denominator',expected.height,'unexplained',unexplained.height,'RESSET',rex.height,'unexplained',runexpl.height,flush=True)
    for path,h in BOUND.items():
        if sha(path)!=h:raise ValueError('changed source '+path)
    dump('finance_denominator_source_manifest.json',BOUND)


if __name__=='__main__':main()
