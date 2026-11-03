"""Replay the limit cross-constraints on the complete 2012-2016 stored A-share scope."""
import hashlib
import json
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.csmar_limit_guard import require_consistent_limits
from certalpha.production_anomalies import ProductionDataBlocked, policy_hash


def main():
    out = ROOT/'certalpha_runs/historical_pit_hardening_20261103_v1'
    bindings, results, anomalies = {}, [], []
    columns = ['Stkcd', 'Trddt', 'Markettype', 'Opnprc', 'Hiprc', 'Loprc', 'Clsprc', 'LimitUp', 'LimitDown', 'LimitStatus']
    for year in range(2012, 2017):
        parts = []
        for path in sorted((ROOT/'data_csmar/TRD_Dalyr').glob(f'{year}*.parquet')):
            with path.open('rb') as f:
                bindings[str(path)] = hashlib.file_digest(f, 'sha256').hexdigest()
            parts.append(pd.read_parquet(path, columns=columns))
        if not parts:
            raise ValueError('missing year partition: ' + str(year))
        frame = pd.concat(parts, ignore_index=True)
        frame = frame[pd.to_numeric(frame.Markettype).isin([1, 4, 16, 32, 64])].copy()
        frame['code'] = frame.Stkcd.astype(str).str.zfill(6)
        frame['dt'] = pd.to_datetime(frame.Trddt)
        try:
            require_consistent_limits(frame)
            bad = []
        except ProductionDataBlocked as ex:
            bad = ex.report['anomalies']
        anomalies.extend(bad)
        results.append({'year': year, 'rows': len(frame), 'blocked_stock_days': len(bad)})
        print(json.dumps(results[-1]), flush=True)
    result = {'schema': 'historical-limit-crosscheck/v1', 'years': results, 'anomalies': anomalies,
        'source_files_sha256': bindings, 'policy_sha256': policy_hash(),
        'boundary': 'Cross-constraint conflicts require source adjudication; no price/limit/status correction or coverage certification.',
        'tolerance_cny': '0.0051', 'formal_evaluation_authorized': False}
    (out/'market_limit_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    pd.DataFrame(anomalies).to_csv(out/'market_limit_quarantine.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
