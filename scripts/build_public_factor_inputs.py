"""Build isolated, source-bound Qlib/RD-Agent multi-factor development inputs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from certalpha import pku_data as data
from certalpha.external_factor_registry import extract_literal_catalog
from certalpha.public_factor_catalog import canonical_expression, extract_qlib_catalogs, file_sha, json_sha
from certalpha.public_factor_values import PublicFactorEvaluator, parse_expression

QLIB = '54355232463878d2eebb91fe0ee5fa7fa1f5976c'
RD = '484776c211e4fbbeef03e0ec00d6bbee7362a4f4'


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def build_catalog(source):
    catalogs = [('qlib', name, values) for name, values in extract_qlib_catalogs(source / 'qlib/loader.py.txt').items()]
    catalogs += [('rd_agent', name, values) for name, values in extract_literal_catalog(source / 'rd_agent/qlib.py.txt', ('ALPHA20', 'ALPHA158')).items()]
    records, unique = [], {}
    for library, catalog, values in catalogs:
        for name, expression in values.items():
            feature_id = f'{library}_{catalog.lower()}_{name.lower()}'
            key = canonical_expression(expression)
            record = {'feature_id': feature_id, 'library': library, 'catalog': catalog, 'upstream_name': name,
                      'expression': expression, 'expression_ast_sha256': json_sha(key),
                      'source_status': 'EXTERNAL_UNVERIFIED', 'alias_of': unique.get(key),
                      'source_url': (f'https://github.com/microsoft/qlib/blob/{QLIB}/qlib/contrib/data/loader.py'
                                     if library == 'qlib' else f'https://github.com/microsoft/RD-Agent/blob/{RD}/rdagent/utils/qlib.py')}
            unique.setdefault(key, feature_id)
            records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, default=ROOT / 'external_factor_registry/d2_public_v1/raw')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--end', default='2023-08-07')
    parser.add_argument('--catalogs', default='Alpha158,Alpha360,ALPHA20,ALPHA158')
    parser.add_argument('--catalog-only', action='store_true')
    args = parser.parse_args()
    import pandas as pd
    if pd.Timestamp(args.end) >= pd.Timestamp(data.FINAL_VAL_START):
        raise ValueError('end must precede sealed holdout')
    source = args.sources.resolve()
    receipt = json.loads((source / 'receipt.json').read_text(encoding='utf-8'))
    for entry in receipt['files']:
        path = (source / entry['path']).resolve()
        if not path.is_relative_to(source) or file_sha(path) != entry['sha256']:
            raise ValueError('upstream source snapshot changed')
    for lib in ('qlib', 'rd_agent'):
        if 'MIT License' not in (source / lib / 'LICENSE.txt').read_text(encoding='utf-8'):
            raise ValueError('missing upstream license notice')
    selected = args.catalogs.split(',')
    if set(selected) - {'Alpha158', 'Alpha360', 'ALPHA20', 'ALPHA158'}:
        raise ValueError('unknown catalog')
    catalog = build_catalog(source)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source, out / 'sources')
    plan = {'schema': 'certalpha-public-factor-input-plan/v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
            'source_receipt_sha256': file_sha(source / 'receipt.json'), 'catalogs': selected, 'end': args.end,
            'data_root': str(data.DATA), 'data_manifest_sha256': data.batch_data_manifest_hash(),
            'holdout_start': data.FINAL_VAL_START, 'data_split': 'train',
            'performance_filter': 'none; no single-factor IC threshold or label-based selection',
            'dedup': 'exact canonical expression AST only; retain all source aliases',
            'preprocessing': 'raw finite values masked by current-day universe and positive close; daily average percentile rank*2-1; missing kept NaN in artifacts and filled with zero only by read adapter',
            'operator_policy': 'local pandas/NumPy Qlib-style semantics, min_periods=1, Std ddof=1, rolling Rank; not certified upstream numerical equivalence',
            'vwap_policy': 'missing registered VWAP is blocked; amount/volume is not substituted for adjusted VWAP',
            'label': 'development-only adjusted close(t+5)/close(t)-1; daily cross-sectional rank*2-1; last five dates unlabeled',
            'evidence_status': 'DEVELOPMENT_FEATURE_INPUTS_ONLY; no accepted alpha, model freeze, trading acceptance or independent evidence',
            'code_sha256': {rel: file_sha(ROOT / rel) for rel in ['certalpha/public_factor_catalog.py', 'certalpha/public_factor_values.py', 'certalpha/public_factor_dataset.py', 'scripts/build_public_factor_inputs.py']}}
    write_json(out / '00_input_plan.json', plan)
    write_json(out / 'catalog.json', {'schema': 'certalpha-public-factor-catalog/v1', 'records': catalog})
    if args.catalog_only:
        print(json.dumps({'catalog_records': len(catalog), 'out': str(out)}))
        return
    started = time.monotonic()
    print('[load] registered CSMAR development panels only', flush=True)
    data.require_unlagged_market_prices()
    panels = {name: data.load_panel('train', name).loc[:args.end].astype(float)
              for name in ('open', 'high', 'low', 'close', 'volume')}
    close = panels['close']
    member = data.load_panel('train', 'universe_member').loc[:args.end]
    for name, frame in {**panels, 'universe': member}.items():
        if not frame.index.equals(close.index) or not frame.columns.equals(close.columns):
            raise ValueError('misaligned input: ' + name)
    eligible = member.eq(True) & np.isfinite(close) & close.gt(0)
    _, label_raw = data.development_forward_returns(close, horizon=5)
    label = (label_raw.where(eligible).rank(axis=1, method='average', pct=True)*2 - 1).astype('float32')
    eligible.to_parquet(out / 'eligibility.parquet')
    label.to_parquet(out / 'label_y5_rank.parquet')
    features_root = out / 'features'
    features_root.mkdir()
    evaluator = PublicFactorEvaluator(panels)
    features, exclusions, seen = [], [], {}
    records = [record for record in catalog if record['catalog'] in selected]
    for i, record in enumerate(records):
        key, feature_id = record['expression_ast_sha256'], record['feature_id']
        if key in seen:
            exclusions.append({'feature_id': feature_id, 'status': 'EXACT_EXPRESSION_ALIAS', 'alias_of': seen[key]})
            continue
        seen[key] = feature_id
        _, fields = parse_expression(record['expression'])
        if fields - set(panels):
            exclusions.append({'feature_id': feature_id, 'status': 'MISSING_REGISTERED_FIELD', 'fields': sorted(fields - set(panels))})
            continue
        if record['catalog'] == 'Alpha360' and record['upstream_name'] in {'CLOSE0', 'VOLUME0'}:
            exclusions.append({'feature_id': feature_id, 'status': 'STRUCTURAL_CONSTANT_OR_NEAR_CONSTANT'})
            continue
        raw = evaluator.evaluate(record['expression']).where(eligible)
        ranked = (raw.rank(axis=1, pct=True, method='average')*2 - 1).astype('float32')
        target = features_root / f'{feature_id}.parquet'
        ranked.to_parquet(target, compression='zstd')
        observed = np.isfinite(raw.to_numpy())
        entry = {**record, 'path': target.relative_to(out).as_posix(), 'sha256': file_sha(target),
                 'value_transform': 'daily_cs_rank_minus1_plus1', 'observed_count': int(observed.sum()),
                 'eligible_count': int(eligible.to_numpy().sum()),
                 'coverage': float(observed.sum()/max(1, eligible.to_numpy().sum())),
                 'dtype': 'float32', 'shape': list(raw.shape), 'bytes': target.stat().st_size}
        features.append(entry)
        print(f'[feature {len(features)}] {feature_id} coverage={entry["coverage"]:.4f} ({time.monotonic()-started:.0f}s)', flush=True)
    def artifact(path):
        return {'path': path, 'sha256': file_sha(out / path)}
    manifest = {'schema': 'certalpha-public-factor-d2-inputs/v1', 'status': 'READY_DEVELOPMENT_INPUTS',
                'source_provider': 'CSMAR', 'input_plan': artifact('00_input_plan.json'),
                'catalog': artifact('catalog.json'), 'source_receipt': artifact('sources/receipt.json'),
                'date_range': [str(close.index[0].date()), str(close.index[-1].date())],
                'stock_count': len(close.columns), 'holdout_start': data.FINAL_VAL_START,
                'feature_count': len(features), 'features': features, 'exclusions': exclusions,
                'eligibility': artifact('eligibility.parquet'), 'label': artifact('label_y5_rank.parquet'),
                'feature_selection_used_labels': False, 'independent_evaluation': False,
                'asof_rule': 'after_close', 'training_usage': 'new development experiment only; purge label horizons and embargo in each fold; no inherited D2 validation status',
                'seconds': time.monotonic()-started}
    manifest['manifest_sha256'] = json_sha(manifest)
    write_json(out / 'feature_manifest.json', manifest)
    print(json.dumps({'status': manifest['status'], 'feature_count': len(features), 'excluded': len(exclusions), 'out': str(out)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
