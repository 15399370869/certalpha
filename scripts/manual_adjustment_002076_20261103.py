"""User-directed single-cell repair; preserve original source and quarantine."""
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'certalpha_runs/st_adjustment_investigation_20261103/002076_original_june.csv'
OUT = ROOT / 'certalpha_runs/adjustment_manual_002076_20261103_v1'


def main():
    source_bytes = SOURCE.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    bound = json.loads((SOURCE.parent / 'delivery_manifest.json').read_text(encoding='utf-8'))
    entry = next(x for x in bound['files'] if x['path'].replace('\\', '/').endswith(SOURCE.name))
    if source_hash != entry['sha256']:
        raise ValueError('Original audited source changed')
    reader = csv.DictReader(io.StringIO(source_bytes.decode('utf-8-sig')))
    fields = reader.fieldnames
    original = list(reader)
    rows = [dict(r) for r in original]
    targets = [r for r in rows if r['Stkcd'] == '002076' and r['Trddt'] == '2024-06-21']
    if len(targets) != 1:
        raise ValueError('Expected one repair target')
    row = targets[0]
    if row['Adjprcwd'] != '9.284216' or row['Clsprc'] != '1.61':
        raise ValueError('Unexpected original value')
    factor = Decimal('6.7202')
    repaired = Decimal(row['Clsprc']) * factor
    before = row['Adjprcwd']
    row['Adjprcwd'] = format(repaired, '.6f')
    differences = [(i, f) for i, (a, b) in enumerate(zip(original, rows)) for f in fields if a[f] != b[f]]
    if differences != [(rows.index(row), 'Adjprcwd')]:
        raise ValueError('Repair changed more than the authorized cell')
    indexed = {r['Trddt']: r for r in rows}
    checks = []
    for day, prev in [('2024-06-21', '2024-06-20'), ('2024-06-24', '2024-06-21')]:
        observed = Decimal(indexed[day]['Adjprcwd']) / Decimal(indexed[prev]['Adjprcwd']) - 1
        source_return = Decimal(indexed[day]['Dretwd'])
        checks.append({'date': day, 'adjusted_return': str(observed), 'source_Dretwd': str(source_return),
                       'difference_bps': str((observed - source_return) * 10000)})
    OUT.mkdir(parents=True, exist_ok=False)
    csv_path = OUT / '002076_june_manual_adjusted.csv'
    with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pd.read_csv(csv_path, dtype={'Stkcd': str}).to_parquet(OUT / '002076_june_manual_adjusted.parquet', index=False)
    manifest = {'revision': '002076-user-factor-6.7202-v1', 'status': 'MANUAL_OVERRIDE_NOT_CERTIFIED',
                'code': '002076', 'date': '2024-06-21', 'field': 'Adjprcwd', 'before': before,
                'raw_close': row['Clsprc'], 'user_supplied_factor': str(factor), 'after': row['Adjprcwd'],
                'factor_provenance': 'Explicit user instruction; external standard not independently certified',
                'source_path': str(SOURCE), 'source_sha256': source_hash,
                'changed_cells': 1, 'row_count': len(rows), 'continuity_checks': checks,
                'production_activated': False, 'quarantine_retained': True,
                'remaining_limit': 'Factor differs from adjacent CSMAR basis; Adjprcnd remains quarantined. Original data and returns unchanged.',
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'outputs': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file()}}
    if SOURCE.read_bytes() != source_bytes:
        raise ValueError('Original source unexpectedly changed')
    (OUT / 'manual_correction.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
