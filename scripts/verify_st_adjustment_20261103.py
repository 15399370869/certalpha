"""Reproduce the narrowly scoped ST / 002076 adjudication from preserved inputs."""
import hashlib
import json
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.pit_data import _st_panels, _market_panels, PIT_DATA_VERSION

OUT = ROOT / 'certalpha_runs/st_adjustment_investigation_20261103'


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    ledger = json.loads((OUT / 'st_451_resolution_ledger.json').read_text(encoding='utf-8'))
    if len(ledger) != 451 or len({(r['Stkcd'], r['Trddt']) for r in ledger}) != 451:
        raise ValueError('Expected exactly 451 unique registered ST cells')
    checked = []
    for year in sorted({r['Trddt'][:4] for r in ledger}):
        rows = [r for r in ledger if r['Trddt'].startswith(year)]
        dates = pd.to_datetime(sorted({r['Trddt'] for r in rows}))
        codes = sorted({r['Stkcd'] for r in rows})
        panels = _st_panels(dates, codes)
        for r in rows:
            for field in ('is_st', 'is_star_st'):
                got = panels[field].loc[pd.Timestamp(r['Trddt']), r['Stkcd']]
                if pd.isna(got) or bool(got) != r['reviewed_' + field]:
                    raise ValueError('Production ST mismatch: ' + str((r['Stkcd'], r['Trddt'], field)))
            if sha(r['source_path']) != r['source_sha256']:
                raise ValueError('Announcement source hash mismatch')
            checked.append((r['Stkcd'], r['Trddt']))
        print('ST verified', year, len(rows), flush=True)

    raw = pd.read_csv(OUT / '002076_original_june.csv', dtype={'Stkcd': str})
    raw['code'] = raw.Stkcd
    raw['dt'] = pd.to_datetime(raw.Trddt)
    dates = pd.DatetimeIndex(raw.dt)
    market = _market_panels(raw.copy(), dates, ['002076'], 'raw')
    blocks = {}
    for mode in ('csmar_total_return', 'csmar_price_return'):
        try:
            _market_panels(raw.copy(), dates, ['002076'], mode)
        except ValueError as e:
            if 'ADJUSTMENT_SOURCE_QUARANTINED' not in str(e):
                raise
            blocks[mode] = str(e)
        else:
            raise ValueError('Adjusted panel was not blocked')
    a = raw.set_index('Trddt')
    calculated = float(a.loc['2024-06-24', 'Clsprc'] / a.loc['2024-06-21', 'Clsprc'] - 1)
    tencent = json.loads((OUT / 'tencent_raw.json').read_text(encoding='utf-8'))['response']
    quote_rows = tencent['data']['sz002076']['day']
    comparisons = []
    for row in quote_rows:
        if row[0] in a.index:
            comparisons.append({'date': row[0], 'csmar_close': float(a.loc[row[0], 'Clsprc']),
                                'tencent_close': float(row[2]),
                                'match': abs(float(a.loc[row[0], 'Clsprc']) - float(row[2])) < 1e-8})
    if len(comparisons) != 19 or not all(r['match'] for r in comparisons):
        raise ValueError('Raw close cross-check failed')
    manifest = json.loads((ROOT / 'data_csmar/manifest.json').read_text(encoding='utf-8'))
    file_checks = []
    original_rows = []
    for f in manifest['tables']['TRD_Dalyr']['files']:
        if '2024' in f['file']:
            path = ROOT / 'data_csmar' / f['file']
            actual = sha(path)
            file_checks.append({'path': str(path), 'sha256': actual, 'ingestion_manifest_hash': f['sha256'],
                                'matches_recorded_prefix': actual.startswith(f['sha256'])})
            values = ['Clsprc', 'Dretwd', 'Dretnd', 'Adjprcwd', 'Adjprcnd']
            source = pd.read_parquet(path, columns=['Stkcd', 'Trddt'] + values)
            source = source[source.Stkcd.astype(str).str.zfill(6).eq('002076')].copy()
            source['Trddt'] = pd.to_datetime(source.Trddt).dt.strftime('%Y-%m-%d')
            original_rows.extend(source[source.Trddt.isin(a.index)].to_dict('records'))
    if len(original_rows) != len(raw):
        raise ValueError('Raw source row-count mismatch')
    for row in original_rows:
        for field in values:
            if abs(float(row[field]) - float(a.loc[row['Trddt'], field])) > 1e-10:
                raise ValueError('Extract does not match original parquet: ' + field)
    source_bindings = []
    years = {r['Trddt'][:4] for r in ledger}
    for table in ('STK_MKT_DALYR', 'LIQ_SUSPENSION'):
        for path in sorted((ROOT / 'data_csmar' / table).glob('*.parquet')):
            if path.name[:4] in years or path.name.startswith('ALL'):
                source_bindings.append({'path': str(path), 'sha256': sha(path)})
    result = {'scope': '451 registered ST conflicts; 002076 June 2024 raw/comparable prices',
              'pit_data_version': PIT_DATA_VERSION, 'st_rows_verified': len(checked),
              'st_codes': len({r[0] for r in checked}), 'st_normal_rows': sum(not r['reviewed_is_st'] for r in ledger),
              'human_review_status': 'NOT_REVIEWED', 'raw_source_rows_overwritten': 0,
              'raw_close_comparisons': comparisons, 'return_20240624': calculated,
              'csmar_dretwd': float(a.loc['2024-06-24', 'Dretwd']),
              'adjusted_panel_blocks': blocks, 'data_file_checks': file_checks,
              'extracted_rows_reverified_from_parquet': len(original_rows),
              'st_source_bindings': source_bindings,
              'claim_boundary': 'Scoped official-announcement reconciliation and PIT adjusted-panel quarantine; not full PIT certification or supplier root-cause proof.'}
    (OUT / 'production_verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ['st_rows_verified', 'st_codes', 'st_normal_rows', 'return_20240624', 'data_file_checks']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
