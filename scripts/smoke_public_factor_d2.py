"""Exercise the public-factor D2 adapter with a small chronological Ridge fit.

This is an engineering smoke run, not a D2 teacher freeze or independent evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from certalpha.public_factor_catalog import file_sha
from certalpha.public_factor_dataset import PublicFactorDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--feature-count', type=int, default=8)
    args = parser.parse_args()
    ds = PublicFactorDataset(args.inputs)
    if not 1 <= args.feature_count <= len(ds.entries):
        raise ValueError('invalid feature count')
    names = list(ds.entries)[:args.feature_count]  # fixed catalog order, never selected by labels
    train_range, valid_range = ('2019-01-02', '2019-01-31'), ('2019-03-01', '2019-03-15')
    calendar = ds._read(ds.manifest['eligibility']).index
    train_end = calendar.get_loc(pd.Timestamp(train_range[1]))
    valid_start = calendar.get_loc(pd.Timestamp(valid_range[0]))
    if train_end + 5 + 5 >= valid_start:
        raise ValueError('label horizon/embargo overlaps validation')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    binding = {'status': 'PRE_FIT_REGISTERED', 'input_manifest_sha256': ds.manifest['manifest_sha256'],
               'features': names, 'feature_selection': 'first N in fixed catalog order; no label selection',
               'train': train_range, 'validation': valid_range, 'label_horizon': 5, 'embargo_sessions': 5,
               'model': 'Ridge', 'alpha': 10.0, 'daily_equal_weight': True,
               'evidence_scope': 'ENGINEERING_SMOKE_ONLY', 'independent_evaluation': False}
    (out/'00_plan.json').write_text(json.dumps(binding, ensure_ascii=False, indent=2), encoding='utf-8')
    X, y = ds.rows(*train_range, names, training=True)
    test, _ = ds.rows(*valid_range, names, training=False)
    day = X.index.get_level_values('datetime')
    counts = pd.Series(1., index=X.index).groupby(level='datetime').transform('sum')
    weight = 1./counts.to_numpy()
    if X.empty or test.empty or not np.isfinite(X.to_numpy()).all():
        raise ValueError('invalid smoke training data')
    model = Ridge(alpha=10.).fit(X, y, sample_weight=weight)
    predictions = model.predict(test)
    if not np.isfinite(predictions).all():
        raise ValueError('nonfinite smoke predictions')
    pd.Series(predictions, index=test.index, name='prediction').to_frame().to_parquet(out/'predictions.parquet')
    (out/'model.json').write_text(json.dumps({'features': names, 'coefficients': model.coef_.tolist(),
        'intercept': float(model.intercept_), 'alpha': 10.}, indent=2), encoding='utf-8')
    report = {**binding, 'status': 'TRAINING_ADAPTER_SMOKE_PASSED', 'training_rows': len(X),
              'training_dates': len(day.unique()), 'prediction_rows': len(test), 'predictions_finite': True,
              'predictions_sha256': file_sha(out/'predictions.parquet'), 'model_sha256': file_sha(out/'model.json'),
              'claim_boundary': 'Successful loading, chronological fitting and prediction only; no economic score, model selection, formal freeze, cost-adjusted return or independent result is claimed.'}
    (out/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
