"""Inspect four separate data acceptance domains; never infer coverage from rows.

Run with the isolated audit environment containing polars. No forward labels.
"""
import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

import hashlib
import json
from pathlib import Path
import sys
import polars as pl

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data_csmar'
OUT=ROOT/'certalpha_runs/data_acceptance_2015_20261103'
START='2015-01-01'
END='2026-10-26'  # do not consume the registered forward interval
AUDIT=Path(_ca_path('CERTALPHA_USER_ROOT', r'\Documents\Codex\2026-10-09\d3-freeze\finance_source_audit'))
bound={}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def scan(table):
    files=[p for p in sorted((DATA/table).glob('*.parquet'))
           if not p.name[:4].isdigit() or int(p.name[:4])<=int(END[:4])]
    for p in files:bound[str(p)]=sha(p)
    return pl.scan_parquet(files)


def interval(col):return pl.col(col).is_between(pl.lit(START),pl.lit(END))


def write(name,value):
    with (OUT/name).open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    write('audit_contract.json',{'start':START,'requested_end':END,
        'market_types':[1,4,16,32,64],'time_scope':'2015 onward; forward interval excluded',
        'claims':['full market history','full PIT','adjustment chain','settlement'],
        'ohlc_tolerance':'8*float64 epsilon*row maximum absolute OHLC',
        'adjustment_error':'descriptive discrepancy distribution; no arbitrary pass threshold',
        'independent_expected_universe_calendar':'must be evidenced separately; observed rows are not denominator',
        'prior_event_exclusion':'600887/1995/2/1 per separately hashed user scope policy'})
    fields=['Stkcd','Trddt','Markettype','Opnprc','Hiprc','Loprc','Clsprc',
            'Dnshrtrd','Dnvaltrd','Adjprcwd','Adjprcnd','Dretwd','Dretnd','Trdsta','LimitStatus']
    market=scan('TRD_Dalyr').filter(interval('Trddt')).select(fields).collect()
    market=market.filter(pl.col('Markettype').cast(pl.Float64,strict=False).is_in([1.,4.,16.,32.,64.]))
    print('market rows',market.height,flush=True)
    annual=market.group_by(pl.col('Trddt').str.slice(0,4).alias('year')).agg(
        pl.len().alias('rows'),pl.col('Stkcd').n_unique().alias('stocks'),
        pl.col('Trddt').n_unique().alias('observed_dates'),pl.col('Trddt').min().alias('first'),
        pl.col('Trddt').max().alias('last')).sort('year')
    annual.write_csv(OUT/'history_by_year.csv')
    duplicates=market.group_by('Stkcd','Trddt').len().filter(pl.col('len')>1)
    duplicates.write_csv(OUT/'duplicate_price_keys.csv')
    badnums={}
    for c in ['Opnprc','Hiprc','Loprc','Clsprc','Adjprcwd','Adjprcnd','Dnshrtrd','Dnvaltrd']:
        bad=(pl.col(c).is_null() | ~pl.col(c).is_finite() | (pl.col(c)<=0 if c not in ['Dnshrtrd','Dnvaltrd'] else pl.col(c)<0))
        badnums[c]=market.filter(bad).height
    tol=pl.max_horizontal('Opnprc','Hiprc','Loprc','Clsprc').abs()*8*2.220446049250313e-16
    ohlc_bad=market.filter((pl.col('Loprc')>pl.min_horizontal('Opnprc','Clsprc')+tol)
        |(pl.col('Hiprc')+tol<pl.max_horizontal('Opnprc','Clsprc'))|(pl.col('Loprc')>pl.col('Hiprc')+tol))
    ohlc_bad.head(1000).write_csv(OUT/'ohlc_invalid_examples.csv')
    codes=market['Stkcd'].unique().sort().to_list()
    master=scan('AF_Co').select('Stkcd','Listdt','Updt').collect()
    lists=master.group_by('Stkcd').agg(pl.col('Listdt').drop_nulls().min())
    joined=market.select('Stkcd','Trddt').join(lists,on='Stkcd',how='left')
    missing_master=joined.filter(pl.col('Listdt').is_null())['Stkcd'].unique().sort().to_list()
    before_listing=joined.filter(pl.col('Trddt')<pl.col('Listdt'))
    before_listing.head(1000).write_csv(OUT/'before_master_listing_examples.csv')
    write('history_profile.json',{'scope_start':START,'observed_end':market['Trddt'].max(),
        'rows':market.height,'codes':len(codes),'duplicate_keys':duplicates.height,
        'invalid_numeric_counts':badnums,'ohlc_invalid_rows':ohlc_bad.height,
        'missing_listing_master_codes':missing_master,'rows_before_master_listing':before_listing.height,
        'expected_full_market_denominator_verified':False,'official_full_exchange_calendar_verified':False,
        'status':'NOT_FULLY_ACCEPTED','annual':annual.to_dicts()})

    names=scan('STK_MKT_DALYR').filter(interval('TradingDate')).select(
        pl.col('Symbol').alias('Stkcd'),pl.col('TradingDate').alias('Trddt'),'ShortName').collect()
    name_dups=names.group_by('Stkcd','Trddt').len().filter(pl.col('len')>1).height
    matched=market.select('Stkcd','Trddt','Trdsta').join(names.unique(['Stkcd','Trddt']),on=['Stkcd','Trddt'],how='left')
    no_name=matched.filter(pl.col('ShortName').is_null()|pl.col('ShortName').str.strip_chars().eq(''))
    no_name.head(1000).write_csv(OUT/'observed_market_missing_st_name_examples.csv')
    status=pl.col('Trdsta').cast(pl.Float64,strict=False)
    stcodes=[2.,3.,5.,6.,8.,9.,11.,12.,14.,15.]
    conflict=matched.filter(status.is_in([float(i) for i in range(1,17)]) & pl.col('ShortName').is_not_null()
        & (status.is_in(stcodes) != pl.col('ShortName').str.to_uppercase().str.contains('ST',literal=True)))
    conflict.head(1000).write_csv(OUT/'st_name_trdsta_conflict_examples.csv')
    suspension=scan('LIQ_SUSPENSION').filter(interval('Suspdate')).select('Stkcd','Suspdate','ST','AllDay').collect()
    susp=suspension.filter(pl.col('Stkcd').is_in(codes))
    finance=scan('FS_Combas').filter(interval('Accper')).select('Stkcd','Accper','Typrep','DeclareDate','IfCorrect').collect()
    industry=scan('STK_INDUSTRYCLASS').filter(interval('ImplementDate')).select('Symbol','ImplementDate','IndustryClassificationID').collect()
    listing=scan('SPT_LTDSTACHG').filter(interval('Execudt')).select('Stkcd','Annoudt','Execudt','Stkstatac').collect()
    write('pit_profile.json',{'status':'NOT_FULLY_ACCEPTED','market_rows_checked':matched.height,
        'missing_daily_name_rows':no_name.height,'daily_name_duplicate_keys':name_dups,
        'name_vs_trdsta_conflicts':conflict.height,
        'suspension_rows_for_observed_codes':susp.height,
        'unknown_suspension_st_rows':susp.filter(pl.col('ST').is_null()|~pl.col('ST').is_in(['Y','N'])).height,
        'financial_rows':finance.height,'financial_missing_declare_date':finance['DeclareDate'].null_count(),
        'financial_correction_flags':finance.group_by('IfCorrect').len().to_dicts(),
        'financial_version_primary_key':'Stkcd,Accper,Typrep,DeclareDate; duplicate versions require content review',
        'financial_duplicate_version_keys':finance.group_by(['Stkcd','Accper','Typrep','DeclareDate']).len().filter(pl.col('len')>1).height,
        'industry_effective_rows':industry.height,'industry_announcement_time_field_present':False,
        'listing_state_events':listing.height,'listing_missing_announcement_date':listing['Annoudt'].null_count(),
        'limitations':['observed rows and suspension events do not prove every expected stock-day',
            'first-listing/first-terminal model does not certify relisting intervals',
            'industry effective date alone does not establish historical announcement availability',
            'full financial original/revision pair completeness unproven']})
    print('PIT profiles complete',flush=True)
    ordered=market.sort(['Stkcd','Trddt'])
    adjustment={}
    for price,ret in [('Adjprcwd','Dretwd'),('Adjprcnd','Dretnd')]:
        checked=ordered.select('Stkcd','Trddt',price,ret,
            (pl.col(price)/pl.col(price).shift(1).over('Stkcd')-1-pl.col(ret)).alias('residual'))
        valid=checked.filter(pl.col('residual').is_finite())
        adjustment[price]={'finite_adjacent_pairs':valid.height,
            'max_abs_return_residual':valid['residual'].abs().max(),
            'median_abs_return_residual':valid['residual'].abs().median(),
            'p99_abs_return_residual':valid['residual'].abs().quantile(.99),
            'invalid_adjusted_price_rows':badnums[price]}
        valid.with_columns(pl.col('residual').abs().alias('abs_residual')).sort('abs_residual',descending=True).head(100).write_csv(OUT/(price+'_largest_residuals.csv'))
    write('adjustment_profile.json',{'status':'NOT_FULLY_ACCEPTED','source':'CSMAR same-source internal identity check',
        'checks':adjustment,'full_cross_source_certification':False,
        'note':'quoted comparable prices and returns may have different precision; residual is diagnostic, not automatic corruption',
        'remaining':['post-2015 complete corporate-action identities','complete share capital changes and rights issues',
            'all-security split/cash/rights adjustment replay','cross-source adjustment normalization and prefix invariance']})
    actions=scan('CD_Dividend').filter(pl.col('Schedu')==3).collect()
    scoped=actions.filter(interval('Exdistdt'))
    undated=actions.filter(pl.col('Exdistdt').is_null() & ((pl.col('Finyear')>=2015)
        |pl.col('Ddadt').is_between(pl.lit(START),pl.lit(END))))
    nulls={c:scoped[c].null_count() for c in ['Perspt','Pertran','Btperdiv','Atperdiv','Regdt','Exdistdt','Divdt','Paydt','Ddadt']}
    undated.select('Stkcd','Finyear','Rank','Ddadt','Regdt','Exdistdt','Annocont').write_csv(OUT/'post2015_undated_actions.csv')
    write('corporate_action_profile.json',{'scope':START+' through '+END,'implemented_dated_rows':scoped.height,
        'undated_post2015_rows':undated.height,'missing_fields':nulls,
        'note':'null counts are not error counts; need event-bound zero and not-applicable classification',
        'all_event_settlement_certified':False})
    # Independently reread the prior 193-code bounded reconciliation output.
    prior=AUDIT/'delisted_source_probe/ruling_5pct_v2'
    staged=prior/'accepted_2022_combined.parquet'
    frame=pl.read_parquet(staged)
    summary=json.loads((prior/'summary.json').read_text(encoding='utf-8'))
    keys=frame.select('code','day')
    write('retained_2022_reconciliation.json',{'rows':frame.height,'codes':frame['code'].n_unique(),
        'duplicate_keys':keys.height-keys.unique().height,'sha256':sha(staged),
        'summary_sha256':sha(prior/'summary.json'),'previous_rule':summary,
        'scope':'193 codes and 2022 reference keys only; not 2015 onward full market'})
    bound[str(staged)]=sha(staged);bound[str(prior/'summary.json')]=sha(prior/'summary.json')
    for name in ['reconciliation_v3/acceptance.json','reconciliation_v3/expanded_financial_replay.json',
                 'reconciliation_v3/csi500_missing_pair.json']:
        p=AUDIT/name;bound[str(p)]=sha(p)
    bound[str(Path(__file__).resolve())]=sha(Path(__file__).resolve())
    write('observed_codes.json',codes)
    changed=[p for p,h in bound.items() if sha(p)!=h]
    if changed:raise ValueError('audit inputs changed: '+str(changed))
    write('source_manifest.json',bound)
    print(json.dumps({'rows':market.height,'codes':len(codes),'actions':scoped.height,
                      'observed_end':market['Trddt'].max(),'inputs_verified':len(bound)},ensure_ascii=False))


if __name__=='__main__':main()
