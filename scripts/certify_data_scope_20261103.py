"""Scope-limited certification under the user's three-percentage-point rule."""
import json
import hashlib
import sys
from pathlib import Path
import polars as pl
import audit_four_data_domains_2015 as base

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'certalpha_runs/full_data_certification_20261103_v1'
PRIOR = ROOT / 'certalpha_runs/st_adjustment_investigation_20261103'
LIMIT = 0.03


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def scan(table):
    return pl.scan_parquet(sorted((ROOT / 'data_csmar' / table).glob('*.parquet')))


def interval(col):
    return pl.col(col).is_between(pl.lit(base.START), pl.lit(base.END))


def extras():
    market = scan('TRD_Dalyr').filter(interval('Trddt') & pl.col('Markettype').cast(pl.Float64).is_in([1.,4.,16.,32.,64.])).select(
        'Stkcd','Trddt','Clsprc','Dretwd','Dretnd','Adjprcwd','Adjprcnd','Trdsta','LimitStatus').collect().sort(['Stkcd','Trddt'])
    ledger = json.loads((PRIOR / 'st_451_resolution_ledger.json').read_text(encoding='utf-8'))
    for row in ledger:
        if base.sha(row['source_path']) != row['source_sha256']:
            raise ValueError('ST announcement changed')
    resolved = pl.DataFrame([{'Stkcd':r['Stkcd'],'Trddt':r['Trddt'], 'expected_st':r['reviewed_is_st']} for r in ledger])
    conflicts = pl.read_csv(OUT / 'st_name_trdsta_conflict_examples.csv', schema_overrides={'Stkcd':pl.String})
    if conflicts.height != json.loads((OUT / 'pit_profile.json').read_text())['name_vs_trdsta_conflicts']:
        raise ValueError('Conflict input truncated')
    conflicts = conflicts.join(resolved, on=['Stkcd','Trddt'], how='left')
    unresolved = conflicts.filter(pl.col('expected_st').is_null() | (pl.col('expected_st') != pl.col('ShortName').str.to_uppercase().str.contains('ST',literal=True)))
    unresolved.write_csv(OUT / 'unresolved_st_conflicts.csv')
    names = scan('STK_MKT_DALYR').filter(interval('TradingDate')).select(pl.col('Symbol').alias('Stkcd'),pl.col('TradingDate').alias('Trddt'),'ShortName').collect()
    susp = scan('LIQ_SUSPENSION').filter(interval('Suspdate')).select('Stkcd',pl.col('Suspdate').alias('Trddt'),'ST').collect()
    codes = market['Stkcd'].unique()
    susp = susp.filter(pl.col('Stkcd').is_in(codes.implode()))
    overlap = susp.join(names, on=['Stkcd','Trddt'], how='left')
    disagreement = overlap.filter(pl.col('ST').is_in(['Y','N']) & pl.col('ShortName').is_not_null() &
        ((pl.col('ST')=='Y') != pl.col('ShortName').str.to_uppercase().str.contains('ST',literal=True)))
    disagreement.write_csv(OUT/'st_name_suspension_conflicts.csv')
    susp_conflicts = susp.group_by('Stkcd','Trddt').agg(pl.col('ST').drop_nulls().n_unique().alias('distinct_flags')).filter(pl.col('distinct_flags')>1)
    susp_conflicts.write_csv(OUT/'st_suspension_duplicate_conflicts.csv')
    st = {'status':'OBSERVED_SCOPE_PASS' if not unresolved.height and not disagreement.height and not susp_conflicts.height else 'FAIL',
          'observed_market_rows':market.height,'observed_codes':len(codes),'resolved_trdsta_conflicts':conflicts.height-unresolved.height,
          'unresolved_trdsta_conflicts':unresolved.height, 'name_suspension_conflicts':disagreement.height,
          'suspension_conflicting_keys':susp_conflicts.height, 'suspension_rows':susp.height,
          'suspension_without_same_day_name':overlap.filter(pl.col('ShortName').is_null()).height,
          'full_historical_stock_day_denominator_verified':False, 'complete_full_market_st_certified':False}
    dump('st_certification.json',st)
    print('ST complete',st,flush=True)

    adjusted = market.with_columns(pl.when((pl.col('Stkcd')=='002076') & (pl.col('Trddt')=='2024-06-21'))
        .then(pl.col('Clsprc')*6.7202).otherwise(pl.col('Adjprcwd')).alias('Adjprcwd'))
    checks = {}
    for field, ret in [('Adjprcwd','Dretwd'),('Adjprcnd','Dretnd')]:
        x = adjusted.select('Stkcd','Trddt',field,ret,
            pl.col(field).shift(1).over('Stkcd').alias('previous_price'),
            pl.col('Trddt').shift(1).over('Stkcd').alias('previous_date'))
        x = x.with_columns((pl.col(field)/pl.col('previous_price')-1-pl.col(ret)).alias('residual'))
        eligible = x.filter(pl.col('previous_date').is_not_null())
        finite = eligible.filter(pl.col('residual').is_finite() & (pl.col(field)>0) & (pl.col('previous_price')>0))
        failed = finite.filter(pl.col('residual').abs()>LIMIT)
        failed.write_csv(OUT/(field+'_over_3pp.csv'))
        finite.group_by(pl.col('Trddt').str.slice(0,4).alias('year')).agg(pl.len().alias('pairs'),
            (pl.col('residual').abs()>LIMIT).sum().alias('failed_pairs'), pl.col('residual').abs().max().alias('max_abs_residual')).sort('year').write_csv(OUT/(field+'_by_year.csv'))
        checks[field]={'eligible_pairs':eligible.height,'finite_positive_pairs':finite.height,
            'invalid_pairs':eligible.height-finite.height,'over_tolerance':failed.height,
            'failed_codes':failed['Stkcd'].n_unique(),'max_abs_residual':finite['residual'].abs().max(),
            'status':'PASS_USER_TOLERANCE' if failed.height==0 and finite.height==eligible.height else 'FAIL'}
    dump('adjustment_certification.json',{'absolute_return_difference_limit':LIMIT,
        'manual_override':{'code':'002076','date':'2024-06-21','field':'Adjprcwd','factor':6.7202,'authority':'USER_RULING'},
        'checks':checks, 'all_adjustment_modes_pass':all(c['status']=='PASS_USER_TOLERANCE' for c in checks.values()),
        'all_corporate_actions_independently_replayed':False,'complete_adjustment_chain_certified':False})
    print('Adjustment complete',checks,flush=True)

    f=scan('FS_Combas').filter(interval('Accper') & (pl.col('Typrep')=='A')).select('Stkcd','Accper','DeclareDate','IfCorrect').collect()
    f=f.with_columns(pl.col('Accper').str.to_date().alias('rp'))
    jan=pl.col('rp').dt.strftime('%m-%d')=='01-01'
    f=f.with_columns((~jan).cast(pl.Int8).alias('origin'),pl.when(jan).then(pl.col('rp')-pl.duration(days=1)).otherwise(pl.col('rp')).alias('rp'))
    f=f.filter((pl.col('origin')==1)|(pl.col('origin').max().over('Stkcd','rp')==0))
    p=scan('FIN_PreDisclosure').select('Stkcd','Accper','Actudt').filter(pl.col('Actudt').is_not_null()).collect()
    p=p.with_columns(pl.col('Accper').str.to_date().alias('rp')).group_by('Stkcd','rp').agg(pl.col('Actudt').min())
    j=f.join(p,on=['Stkcd','rp'],how='left').with_columns(pl.when(pl.col('IfCorrect').cast(pl.Float64)>0).then(pl.col('DeclareDate'))
        .otherwise(pl.min_horizontal('DeclareDate','Actudt')).alias('effective'))
    missing=j.filter(pl.col('effective').is_null())
    missing.write_csv(OUT/'financial_unknown_availability.csv')
    limit_value=pl.col('LimitStatus').cast(pl.Float64, strict=False)
    limits=market.filter(limit_value.is_null() | ~limit_value.is_in([-1.,0.,1.]))
    dump('pit_certification.json',{'status':'NOT_CERTIFIED','financial_metadata_rows':j.height,
        'financial_unknown_effective_date_rows':missing.height,'financial_unknown_effective_date_codes':missing['Stkcd'].n_unique(),
        'unknown_limit_status_rows':limits.height,'financial_original_revision_completeness_verified':False,
        'industry_announcement_availability_verified':False,'historical_index_announcement_completeness_verified':False,
        'relisting_intervals_verified':False,'independent_exchange_calendar_denominator_verified':False,
        'boundary':'Unknown dates are not imputed; observed daily coverage is not a complete PIT certificate.'})
    print('PIT complete: unknown financial metadata',missing.height,flush=True)


def main():
    if '--extras-only' not in sys.argv:
        OUT.mkdir(parents=True,exist_ok=False)
        dump('user_acceptance_policy.json',{'date':'2026-11-03','scope_start':base.START,'audit_end_cap':base.END,
            'future_validation_interval':'not consumed','return_error_definition':'abs(adjusted_price_t / adjusted_price_previous - 1 - vendor_daily_return)',
            'max_absolute_error':LIMIT,'units':'fractional return; 0.03 = three percentage points, not relative percent',
            'authority':'explicit user acceptance threshold','data_vendor_issue_disposition':'USER_RULED',
            'unknowns_and_missing_rows':'not accepted by numeric tolerance','complete_PIT_not_implied':True})
        base.OUT=OUT
        base.main()
    extras()
    sources=json.loads((OUT/'source_manifest.json').read_text(encoding='utf-8'))
    for p,h in sources.items():
        if base.sha(p)!=h:raise ValueError('Audit source changed: '+p)
    dump('completion.json',{'scan_complete':True,'source_bindings_verified':len(sources),
        'script_sha256':base.sha(__file__),'complete_full_market_certified':False})


if __name__=='__main__':main()
