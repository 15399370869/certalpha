"""Validate CSI 300 source data and replay HMM observations through 2024-2025.

This is an exposed historical walk-forward diagnostic, not a fresh holdout.
No stock-factor metric is recomputed by this runner.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from certalpha import hmm_label_protocol as labels
from certalpha import hmm_market_observer as hmm
from certalpha.public_factor_catalog import file_sha, json_sha

START, END = '2017-01-03', '2025-12-31'
VALIDATION_START = '2024-01-02'
PARAMS = dict(train_window=252, refit_every=20, seed=17, min_confidence=.55)


def validate_sources(root: Path):
    calendar_path = root/'certalpha_runs/d2_external_20261103/capture_v2/calendar.json'
    envelope = json.loads(calendar_path.read_text(encoding='utf-8'))
    payload = envelope['payload']
    if (json_sha(payload) != envelope['sha256'] or payload['provider'] != 'baostock'
            or payload['endpoint'] != 'query_trade_dates' or payload['error_code'] != '0'
            or payload['columns'] != ['calendar_date', 'is_trading_day']):
        raise ValueError('独立交易日历来源或哈希无效')
    calendar = pd.DataFrame(payload['rows'], columns=['date', 'open'])
    expected = pd.date_range(START, END).strftime('%Y-%m-%d').tolist()
    if (calendar.date.duplicated().any() or calendar.date.tolist() != sorted(calendar.date.tolist())
            or calendar.set_index('date').loc[START:END].index.tolist() != expected
            or not calendar.open.isin(['0', '1']).all()):
        raise ValueError('交易日历存在缺口、重复或无效标记')
    days = calendar.loc[calendar.date.between(START, END) & calendar.open.eq('1'), 'date'].tolist()
    paths = [root/f'data_csmar/IDX_Idxtrd/{year}_p000.parquet' for year in range(2017, 2026)]
    hashes = {str(path.relative_to(root)).replace('\\', '/'): file_sha(path)
              for path in [calendar_path, *paths]}
    frames = []
    for path in paths:
        frame = pd.read_parquet(path, columns=['Indexcd', 'Idxtrd01', 'Idxtrd05'])
        frame = frame.loc[frame.Indexcd.astype(str).str.zfill(6).eq('000300'), ['Idxtrd01', 'Idxtrd05']]
        frames.append(frame.set_axis(['date', 'close'], axis=1))
    closes = pd.concat(frames, ignore_index=True)
    closes['date'] = pd.to_datetime(closes.date, errors='raise').dt.strftime('%Y-%m-%d')
    closes = closes.loc[closes.date.between(START, END)].sort_values('date')
    if closes.date.tolist() != days:
        raise ValueError('沪深300收盘价与独立日历不一致（含缺失、重复或额外日期）')
    numeric = pd.to_numeric(closes.close, errors='coerce')
    if not np.isfinite(numeric).all() or (numeric <= 0).any():
        raise ValueError('沪深300收盘价无效')
    if any(file_sha(root/name) != digest for name, digest in hashes.items()):
        raise ValueError('市场输入在验证期间发生变化')
    return closes, days, hashes, envelope['sha256']


def run(root: Path, output: Path):
    closes, days, hashes, calendar_payload_hash = validate_sources(root)
    validation_days = [day for day in days if VALIDATION_START <= day <= END]
    if not validation_days or validation_days[0] != VALIDATION_START or validation_days[-1] != END:
        raise ValueError('历史验证区间端点不完整')
    output.mkdir(parents=True, exist_ok=False)
    market, calendar = output/'market.csv', output/'calendar.csv'
    closes.to_csv(market, index=False)
    pd.DataFrame({'date': days}).to_csv(calendar, index=False)
    windows = []
    observation = hmm.report(market, calendar, START, END, market_id='沪深300（000300）',
                             window_diagnostics=windows, **PARAMS)
    rows, funnel = labels.relabel(observation['rows'], windows)
    baseline_path = root/'certalpha_runs/d2_hmm_research/real_000300_mapping_v2/observations.json'
    baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
    previous = baseline['rows']
    replay = [row for row in rows if row['date'] <= '2023-08-31']
    if (baseline['schema'] != 'hmm-market-observation/v2' or len(previous) != len(replay)
            or any(a['date'] != b['date'] or a['state'] != b['state']
                   or not np.allclose(list(a['posterior_4'].values()), list(b['posterior_4'].values()),
                                      atol=1e-9, rtol=1e-7)
                   for a, b in zip(previous, replay))):
        raise ValueError('2017-2023 HMM 前缀未能复现已登记研究结果')
    historical = [row for row in rows if VALIDATION_START <= row['date'] <= END]
    if [row['date'] for row in historical] != validation_days:
        raise ValueError('历史验证观察序列与交易日历不一致')
    if any(row['training_end'] >= row['date'] for row in historical):
        raise ValueError('HMM 使用了同日或未来数据训练')
    observation['schema'] = 'hmm-historical-validation/v1'
    observation['scope']['validation_start'] = VALIDATION_START
    observation['scope']['evidence_scope'] = 'EXPOSED_HISTORICAL_WALK_FORWARD'
    observation['rows'] = historical
    observation['production_use_allowed'] = False
    (output/'observations.json').write_text(json.dumps(observation, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    selected_windows = [w for w in windows if w['training_end'] >= '2023-12-01']
    registry_path = root/'.holdout_seals/holdout_consumption_registry.json'
    registry = json.loads(registry_path.read_text(encoding='utf-8'))
    exposed = any(item.get('holdout_end', '') >= END and key.endswith('|2023-09-01')
                  for key, item in registry.items())
    if not exposed:
        raise ValueError('未能核实 2024-2025 历史区间的已使用状态')
    report = dict(
        schema='hmm-historical-validation/v1', status='HMM_SOURCE_VALIDATED',
        evidence_scope='EXPOSED_HISTORICAL_WALK_FORWARD', production_use_allowed=False,
        scope=dict(market_id='沪深300（000300）', training_start=START,
                   validation_start=VALIDATION_START, validation_end=END,
                   parameters=PARAMS, source_calendar_payload_sha256=calendar_payload_hash,
                   source_hashes=hashes, consumption_registry_sha256=file_sha(registry_path)),
        validation=dict(calendar_sessions=len(validation_days), index_rows=len(historical),
                        missing_dates=0, duplicate_dates=0, invalid_closes=0,
                        first_date=validation_days[0], last_date=validation_days[-1],
                        training_before_observation=True, prior_prefix_reproduced=True,
                        prior_observations_sha256=file_sha(baseline_path)),
        hmm=dict(fit_windows=len(selected_windows), confirmed_days=sum(r['state'] != labels.UNKNOWN for r in historical),
                 four_state_days=sum(r['label_level'] == 4 for r in historical),
                 state_days=dict(Counter(r['state'] for r in historical)),
                 latest=historical[-1], window_diagnostics=selected_windows),
        full_replay_funnel=funnel, observations_sha256=file_sha(output/'observations.json'),
        code_hashes=dict(observer=file_sha(hmm.__file__), labels=file_sha(labels.__file__), runner=file_sha(__file__)),
        d2_factor_metrics=dict(status='BLOCKED_PENDING_STOCK_DATA_VALIDATION', updated=False,
                               reason='股票级日期、生命周期、复权及历史时点门禁须独立通过'),
    )
    if any(file_sha(root/name) != digest for name, digest in hashes.items()):
        raise ValueError('市场输入在计算期间发生变化')
    (output/'report.json').write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root.resolve(), args.out.resolve())
    print(json.dumps({key: result[key] for key in ('status', 'validation', 'd2_factor_metrics')}, ensure_ascii=False))
