"""Standalone checks for the new isolated importer; does not reseal frozen test inventory."""
from pathlib import Path
import ast
import json
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from certalpha.public_factor_catalog import TemplateReader, extract_qlib_catalogs
from certalpha.public_factor_values import PublicFactorEvaluator, parse_expression, rolling_index, rolling_regression
from certalpha.public_factor_dataset import PublicFactorDataset
from certalpha.public_factor_catalog import file_sha, json_sha
from scripts.build_public_factor_inputs import build_catalog

SOURCE = ROOT / 'external_factor_registry/d2_public_v1/raw'
CHECK_TEMP = ROOT / '.runtime/public_factor_checks'
CHECK_TEMP.mkdir(parents=True, exist_ok=True)


def example():
    rng = np.random.default_rng(24)
    index = pd.bdate_range('2018-01-02', periods=85)
    close = pd.DataFrame(30 + np.cumsum(rng.normal(size=(85, 4)), axis=0), index=index, columns=list('ABCD'))
    volume = pd.DataFrame(rng.integers(100, 10000, size=close.shape).astype(float), index=index, columns=close.columns)
    panels = {'close': close, 'open': close*.99, 'high': close*1.02, 'low': close*.98, 'volume': volume}
    for value in panels.values():
        value.iloc[12, 1] = np.nan
    return panels


class PublicFactorChecks(unittest.TestCase):
    def fixture_dataset(self, root):
        idx = pd.bdate_range('2020-01-02', periods=4)
        feature = pd.DataFrame({'A': [1., np.nan, .5, .2], 'B': [-1., -.2, -.5, -.2]}, index=idx)
        eligible = pd.DataFrame(True, index=idx, columns=feature.columns)
        eligible.iloc[0, 1] = False
        label = feature.copy()
        label.iloc[-1] = np.nan
        def artifact(name, frame):
            frame.to_parquet(root/name)
            return {'path': name, 'sha256': file_sha(root/name)}
        manifest = {'status': 'READY_DEVELOPMENT_INPUTS', 'date_range': ['2020-01-02', str(idx[-1].date())],
                    'holdout_start': '2023-08-08', 'features': [{'feature_id': 'f', **artifact('f.parquet', feature)}],
                    'eligibility': artifact('eligible.parquet', eligible), 'label': artifact('label.parquet', label)}
        manifest['manifest_sha256'] = json_sha(manifest)
        (root/'feature_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        return PublicFactorDataset(root)

    def test_prediction_rows_do_not_depend_on_labels(self):
        with tempfile.TemporaryDirectory(dir=CHECK_TEMP) as temp:
            dataset = self.fixture_dataset(Path(temp))
            X, y = dataset.rows('2020-01-02', '2020-01-07')
            train, target = dataset.rows('2020-01-02', '2020-01-07', training=True)
            self.assertIsNone(y)
            self.assertEqual(len(X), 7)
            self.assertEqual(len(train), 4)
            self.assertEqual(len(target), len(train))
            self.assertEqual(float(X.loc[(pd.Timestamp('2020-01-03'), 'A'), 'f']), 0.)

    def test_loader_rejects_tampered_features(self):
        with tempfile.TemporaryDirectory(dir=CHECK_TEMP) as temp:
            root = Path(temp)
            dataset = self.fixture_dataset(root)
            (root/'f.parquet').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'hash/path'):
                dataset.rows('2020-01-02', '2020-01-07')

    def test_loader_rejects_holdout_and_unknown_features(self):
        with tempfile.TemporaryDirectory(dir=CHECK_TEMP) as temp:
            dataset = self.fixture_dataset(Path(temp))
            with self.assertRaises(ValueError):
                dataset.rows('2020-01-02', '2023-08-08')
            with self.assertRaises(ValueError):
                dataset.rows('2020-01-02', '2020-01-07', ['not_registered'])

    def test_loader_rejects_changed_manifest(self):
        with tempfile.TemporaryDirectory(dir=CHECK_TEMP) as temp:
            root = Path(temp)
            self.fixture_dataset(root)
            path = root/'feature_manifest.json'
            manifest = json.loads(path.read_text())
            manifest['date_range'][1] = '2024-01-01'
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                PublicFactorDataset(root)

    def test_catalog_counts_and_direct_qlib_provenance(self):
        catalogs = extract_qlib_catalogs(SOURCE / 'qlib/loader.py.txt')
        self.assertEqual({k: len(v) for k, v in catalogs.items()}, {'Alpha158': 158, 'Alpha360': 360})
        records = build_catalog(SOURCE)
        self.assertEqual(len(records), 696)
        self.assertEqual(catalogs['Alpha360']['CLOSE0'], '$close/$close')

    def test_template_refuses_arbitrary_calls_and_statements(self):
        reader = TemplateReader()
        for source in ['__import__("os")', 'open("anything")', '(lambda: 1)()']:
            with self.assertRaises((ValueError, KeyError)):
                reader.value(ast.parse(source, mode='eval').body, {})
        with self.assertRaises(ValueError):
            reader.statements(ast.parse('import os').body, {})

    def test_expression_refuses_future_refs_and_code(self):
        for expression in ['Ref($close,-1)', 'Mean($close,0)', '__import__("os")', '$close.iloc[0]', 'Ref($close,1.5)']:
            with self.assertRaises(ValueError):
                parse_expression(expression)

    def test_every_available_formula_is_prefix_invariant(self):
        panels = example()
        full = PublicFactorEvaluator(panels)
        prefix = PublicFactorEvaluator({k: v.iloc[:65] for k, v in panels.items()})
        count = 0
        for record in build_catalog(SOURCE):
            _, fields = parse_expression(record['expression'])
            if 'vwap' in fields:
                continue
            actual = full.evaluate(record['expression']).iloc[:65]
            expected = prefix.evaluate(record['expression'])
            np.testing.assert_allclose(actual, expected, equal_nan=True, atol=2e-8, rtol=2e-8, err_msg=record['feature_id'])
            count += 1
        self.assertGreater(count, 600)

    def test_rank_is_time_series_rank_and_std_is_sample_std(self):
        close = pd.DataFrame({'A': [3., 1., 1., 4.]})
        evaluator = PublicFactorEvaluator({'close': close})
        np.testing.assert_allclose(evaluator.evaluate('Rank($close,3)'), close.rolling(3, min_periods=1).rank(pct=True))
        np.testing.assert_allclose(evaluator.evaluate('Std($close,3)'), close.rolling(3, min_periods=1).std(ddof=1), equal_nan=True)

    def test_idx_extrema_include_ties_nan_and_partial_windows(self):
        frame = pd.DataFrame({'A': [2., 2., np.nan, 5., 1., 5., 0.], 'B': [np.nan]*7})
        for maximum in (True, False):
            expected = frame.rolling(3, min_periods=1).apply(lambda x: (np.argmax(x) if maximum else np.argmin(x))+1, raw=True)
            np.testing.assert_allclose(rolling_index(frame, 3, maximum), expected, equal_nan=True)

    def test_regression_matches_scalar_ols_with_missing_positions(self):
        frame = example()['close']
        for kind in ('Slope', 'Resi', 'Rsquare'):
            actual = rolling_regression(frame, 10, kind)
            for i in (1, 12, 15, 65, 84):
                for column in frame:
                    y = frame[column].iloc[max(0, i-9):i+1].to_numpy()
                    x = np.arange(len(y), dtype=float)
                    valid = np.isfinite(y)
                    if valid.sum() < 2:
                        continue
                    slope, intercept = np.polyfit(x[valid], y[valid], 1)
                    expected = slope if kind == 'Slope' else y[-1] - (intercept+slope*x[-1])
                    if kind == 'Rsquare':
                        expected = np.corrcoef(x[valid], y[valid])[0, 1]**2
                    np.testing.assert_allclose(actual[column].iloc[i], expected, atol=2e-8, rtol=2e-8, equal_nan=True)

    def test_missing_vwap_stays_blocked(self):
        with self.assertRaisesRegex(ValueError, 'missing fields: vwap'):
            PublicFactorEvaluator(example()).evaluate('$vwap/$close')

    def test_source_receipt_integrity(self):
        from certalpha.public_factor_catalog import file_sha
        receipt = json.loads((SOURCE/'receipt.json').read_text(encoding='utf-8'))
        for item in receipt['files']:
            self.assertEqual(file_sha(SOURCE/item['path']), item['sha256'])


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PublicFactorChecks))
    print(json.dumps({'passed': result.testsRun-len(result.failures)-len(result.errors), 'total': result.testsRun,
                      'skipped': len(result.skipped), 'status': 'pass' if result.wasSuccessful() else 'fail'}))
    raise SystemExit(0 if result.wasSuccessful() else 1)
