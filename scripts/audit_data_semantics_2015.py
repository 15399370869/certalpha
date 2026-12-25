"""Follow-up on raw null counts and diagnostic discrepancies; read-only."""
import hashlib
import json
from pathlib import Path
import polars as pl

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data_csmar'
OUT=ROOT/'certalpha_runs/data_acceptance_2015_20261103'


def main():
    files=[]
    def scan(table):
        paths=sorted((DATA/table).glob('*.parquet'));files.extend(paths)
        return pl.scan_parquet(paths)
    f=scan('FS_Combas').filter(pl.col('Accper').is_between(pl.lit('2015-01-01'),pl.lit('2026-09-11'))
        & (pl.col('Typrep')=='A')).select('Stkcd','Accper','DeclareDate','IfCorrect').collect()
    f=f.with_columns(pl.col('Accper').str.to_date().alias('rp'))
    jan=pl.col('rp').dt.strftime('%m-%d')=='01-01'
    f=f.with_columns((~jan).cast(pl.Int8).alias('origin'),
        pl.when(jan).then(pl.col('rp')-pl.duration(days=1)).otherwise(pl.col('rp')).alias('rp'))
    f=f.filter((pl.col('origin')==1)|(pl.col('origin').max().over('Stkcd','rp')==0))
    p=scan('FIN_PreDisclosure').select('Stkcd','Accper','Actudt').filter(pl.col('Actudt').is_not_null()).collect()
    p=p.with_columns(pl.col('Accper').str.to_date().alias('rp')).group_by('Stkcd','rp').agg(pl.col('Actudt').min())
    j=f.join(p,on=['Stkcd','rp'],how='left').with_columns(
        pl.when(pl.col('IfCorrect').cast(pl.Float64)>0).then(pl.col('DeclareDate'))
        .otherwise(pl.min_horizontal('DeclareDate','Actudt')).alias('effective'))
    missing=j.filter(pl.col('effective').is_null())
    missing.write_csv(OUT/'financial_unresolved_after_native_preference.csv')
    fin={'report_metadata_rows':j.height,'missing_own_declare_date':j['DeclareDate'].null_count(),
        'recovered_first_disclosure_dates':j.filter(pl.col('DeclareDate').is_null()&pl.col('effective').is_not_null()).height,
        'remaining_unknown_effective_date_rows':missing.height,
        'unknown_effective_date_codes':missing['Stkcd'].n_unique(),
        'rule':'Typrep A, normalize Jan1 to preceding year-end, native-period preference, first-publication fallback only for uncorrected rows',
        'boundary':'metadata audit; per-feature valid-value filtering may further reduce rows; not proof all corrected reports have complete prior versions'}
    conflicts=pl.read_csv(OUT/'st_name_trdsta_conflict_examples.csv',schema_overrides={'Stkcd':pl.String})
    conflicts.group_by('Stkcd').agg(pl.len().alias('rows'),pl.col('Trddt').min().alias('first'),pl.col('Trddt').max().alias('last')).sort('rows',descending=True).write_csv(OUT/'st_conflict_by_code_verified.csv')
    prior=json.loads((OUT/'pit_profile.json').read_text(encoding='utf-8'))
    if conflicts.height!=prior['name_vs_trdsta_conflicts']:raise ValueError('conflict list was truncated')
    # Source-linked concrete example; no edits to comparable-price series.
    x=scan('TRD_Dalyr').filter((pl.col('Stkcd')=='002076')&pl.col('Trddt').is_between(
        pl.lit('2024-06-19'),pl.lit('2024-06-25'))).select('Stkcd','Trddt','Clsprc','Dretwd','Dretnd','Adjprcwd','Adjprcnd').collect().sort('Trddt')
    x.write_csv(OUT/'002076_adjustment_example_verified.csv')
    full=json.loads((OUT/'all_observed_codes_strict_settlement.json').read_text(encoding='utf-8'))
    unsupported=[r for r in full['rejected'] if 'unsupported_or_unknown_CNY_A_share' in r['reasons']]
    undated=[r for r in full['rejected'] if 'missing_or_invalid:Exdistdt' in r['reasons']]
    def post2015(r):
        f=r['source_fields'];year=float(f['Finyear']) if f['Finyear'] else 0
        return year>=2015 or any(f.get(k) and f[k]>='2015-01-01' for k in ['Ddadt','Regdt','Divdt','Paydt'])
    report={'financial_dates':fin,'st_conflicting_rows':conflicts.height,'st_conflicting_codes':conflicts['Stkcd'].n_unique(),
        'strict_unsupported_rows':len(unsupported),'unsupported_codes':sorted({r['event_key'][0] for r in unsupported}),
        'strict_unknown_exdate_rows':len(undated),'unknown_exdate_with_post2015_evidence':sum(map(post2015,undated)),
        'unknown_exdate_other_historical_records':sum(not post2015(r) for r in undated),
        'scope_note':'only the explicitly ruled 1995 Yili event was excluded automatically; other ambiguous history is retained separately',
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_files_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    with (OUT/'semantics_followup.json').open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ['unsupported_codes','source_files_sha256']},ensure_ascii=False))


if __name__=='__main__':main()
