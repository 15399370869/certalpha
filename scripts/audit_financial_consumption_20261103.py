"""Read-only source probe and scoped artifact dependency inventory; no re-training."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha import csmar_loader as loader
from certalpha.financial_temporal_guard import FinancialTemporalError, validate_events


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def expressions(obj, path=''):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ('expression', 'canonical_expression', 'expr') and isinstance(v, str):
                yield path + '/' + k, v
            else:
                yield from expressions(v, path + '/' + k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from expressions(v, path + '/' + str(i))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--prior-audit', type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bindings, tables = {}, {}
    for table in ('FIN_PreDisclosure', 'FS_Combas', 'FS_Comins', 'FS_Comscfd'):
        pieces = []
        for path in sorted((ROOT/'data_csmar'/table).glob('*.parquet')):
            bindings[str(path)] = sha(path)
            pieces.append(pd.read_parquet(path, filters=[('Stkcd', '=', '000554')]))
        tables[table] = pd.concat(pieces, ignore_index=True)
    original = loader._load_table
    loader._load_table = lambda name, *a, **kw: tables[name].copy()
    try:
        loader.load_finance_panels_b(pd.to_datetime(['2012-06-08', '2012-06-11']), ['000554'])
        probe = {'status': 'UNEXPECTED_ACCEPTANCE'}
    except FinancialTemporalError as ex:
        probe = ex.report
    finally:
        loader._load_table = original
    financial = set(loader.FIN_CSMAR_FIELDS) | {'roe', 'debt_ratio', 'gross_margin', 'bps'}
    candidates = list((ROOT/'certalpha_runs/workspace').glob('*/report_snapshot.json'))
    candidates += [ROOT/'certalpha_runs/d2_factor_learning_20261030/inputs_v1/manifest.json']
    candidates += [ROOT/'certalpha_runs/factor_forward_accounts_20261103_v1/campaign_v3/source_factor_manifest.json']
    # Only inspect metadata. Do not open sealed labels, predictions or results.
    records = []
    for path in sorted(candidates):
        if not path.exists():
            continue
        raw = json.loads(path.read_text(encoding='utf-8-sig'))
        found = []
        parse_errors = []
        count = 0
        for pointer, expr in expressions(raw):
            count += 1
            try:
                names = {n.id for n in ast.walk(ast.parse(expr.replace('$', ''), mode='eval')) if isinstance(n, ast.Name)}
                hits = sorted(names & financial)
                if hits:
                    found.append({'pointer': pointer, 'expression': expr, 'financial_fields': hits})
            except SyntaxError:
                parse_errors.append(pointer)
        factor = raw.get('factor', {})
        data = raw.get('data', {})
        records.append({'path': str(path), 'sha256': sha(path), 'expression_count': count,
            'financial_references': found, 'parse_errors': parse_errors,
            'data_source': factor.get('data_source', data.get('source')), 'universe': factor.get('universe', data.get('universe')),
            'start': data.get('start'), 'end': data.get('end'), 'run_status': raw.get('status'),
            'status': ('FINANCIAL_DEPENDENCY_NEEDS_ROW_LINEAGE' if found else
                       'UNKNOWN_DEPENDENCY' if parse_errors or not count else 'NO_DIRECT_FINANCIAL_REFERENCE'),
            'boundary': 'Expression dependency only; no claim about arbitrary code, attached-but-unused columns or hidden preprocessing.'})
    result = {'schema': 'financial-pit-impact-audit/v1', 'real_loader_probe': probe,
        'source_files_sha256': bindings, 'artifacts': records,
        'summary': {s: sum(r['status'] == s for r in records) for s in
            ('FINANCIAL_DEPENDENCY_NEEDS_ROW_LINEAGE', 'UNKNOWN_DEPENDENCY', 'NO_DIRECT_FINANCIAL_REFERENCE')},
        'confirmed_affected_historical_models': [],
        'boundary': 'No historical consumption log proves a specific model used the 80 suspect table rows. Absence of direct references is not whole-project certification.',
        'code_sha256': {str(ROOT/n): sha(ROOT/n) for n in
            ('certalpha/csmar_loader.py', 'certalpha/financial_temporal_guard.py', 'scripts/audit_financial_consumption_20261103.py')}}
    frozen = []
    for path in sorted((ROOT/'certalpha_runs').rglob('csmar_loader.py')):
        if args.out.resolve() in path.resolve().parents:
            continue
        frozen.append({'path': str(path), 'sha256': sha(path),
            'contains_temporal_guard_import': 'financial_temporal_guard' in path.read_text(encoding='utf-8-sig'),
            'action': 'Historical/frozen copy untouched; rebind before future use; actual job consumption not inferred.'})
    result['frozen_code_inventory'] = frozen
    if args.prior_audit:
        prior = []
        for table in ('FS_Combas', 'FS_Comins'):
            path = args.prior_audit/(table+'_availability_before_period_end.csv')
            frame = pd.read_csv(path, dtype={'Stkcd': str})
            for _, row in frame.iterrows():
                prepared = pd.DataFrame([dict(code=row.Stkcd, rp=pd.Timestamp(row.rp),
                    eff=pd.Timestamp(row.effective), DeclareDate=pd.Timestamp(row.DeclareDate),
                    _first_publication=pd.to_datetime(row.Actudt), IfCorrect=row.IfCorrect, value=1.)])
                try:
                    validate_events(prepared, table=table, field='TEMPORAL_METADATA_ONLY', codes=[row.Stkcd], end='2016-12-31')
                    blocked = False
                except FinancialTemporalError:
                    blocked = True
                prior.append({'code': row.Stkcd, 'table': table, 'report_period': row.rp,
                    'effective': row.effective, 'blocked': blocked, 'audit_file_sha256': sha(path)})
        result['prior_temporal_metadata_recheck'] = prior
        if not prior or not all(r['blocked'] for r in prior):
            raise ValueError('previous temporal anomaly escaped')
    (args.out/'financial_consumption_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'probe': probe['status'], 'summary': result['summary']}, ensure_ascii=False))
    if probe['status'] != 'BLOCKED':
        raise SystemExit('production counterexample was not blocked')


if __name__ == '__main__':
    main()
