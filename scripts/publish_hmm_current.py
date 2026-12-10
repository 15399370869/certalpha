"""Publish the latest completed HMM close from verified market and calendar inputs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
from tempfile import NamedTemporaryFile

import numpy as np

from certalpha.close_market_inputs import expected_close
from certalpha.hmm_label_protocol import relabel, rank_window
from certalpha.hmm_market_observer import digest, observations, observe
from certalpha.public_factor_catalog import json_sha


def publish(root, market, calendar, *, source, now=None, expected_hashes=None):
    end = expected_close(root, now=now)
    market_hash, calendar_hash = digest(market), digest(calendar)
    if expected_hashes is not None and (market_hash != expected_hashes['market.csv']
                                        or calendar_hash != expected_hashes['calendar.csv']):
        raise ValueError('最新收盘行情或交易日历已变化，请刷新后重试')
    dates, features = observations(market, calendar, '2017-01-03', end)
    first = int(np.flatnonzero(np.isfinite(features).all(axis=1))[0])
    train, frequency = 252, 20
    if len(dates) - first <= train:
        raise ValueError('HMM 训练数据不足')
    # Preserve the original refit phase. Each fit initializes its own forward
    # filter and v2 confirmation streak; include enough preceding windows for the chart.
    last_fit = first + train + ((len(dates) - 1 - first - train) // frequency) * frequency
    start = max(first, last_fit - 260 - train)
    windows = []
    rows = observe(dates[start:], features[start:], window_diagnostics=windows,
                   train_window=train, refit_every=frequency, seed=17, min_confidence=.55)
    mapped, _ = relabel(rows, windows)
    if digest(market) != market_hash or digest(calendar) != calendar_hash:
        raise ValueError('HMM 计算期间输入发生变化')
    prices = pd.read_csv(market, dtype={'date': str}).set_index('date')['close']
    series = [{**row, 'close': float(prices.loc[row['date']])} for row in mapped[-252:]]
    order, labels, groups = rank_window(windows[-1])
    raw_next = np.asarray(rows[-1]['raw_probabilities']) @ np.asarray(rows[-1]['transition_matrix_raw'])
    ranked_next = raw_next[order]
    sessions = pd.read_csv(calendar, dtype={'date': str})['date'].tolist()
    target = next((day for day in sessions if day > end), None)
    forecast = {'as_of': end, 'target_session': target,
                'probabilities': {label: float(ranked_next[list(group)].sum()) for label, group in zip(labels, groups)},
                'kind': '下一交易日隐状态概率；不预测指数点位或收益'}
    payload = {
        'schema': 'hmm-current-close/v1', 'series': series, 'forecast': forecast,
        'generated_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'model_version': 'HMM4-window252-refit20-seed17-v2', 'latest': mapped[-1], 'source': source,
        'training_start': windows[-1]['training_start'],
        'market_sha256': market_hash, 'calendar_sha256': calendar_hash,
    }
    destination = Path(root) / 'certalpha_runs/market_current/hmm_latest.json'
    _write(destination, {'payload': payload, 'sha256': json_sha(payload)})
    return payload


def _write(destination, value, *, raw=False):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=destination.parent, delete=False) as stream:
            temp = Path(stream.name)
            if raw:
                stream.write(value)
            else:
                json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(temp, destination)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def stage(root, market, calendar, *, source):
    end = expected_close(root)
    original = {path.name: digest(path) for path in (market, calendar)}
    dates, features = observations(market, calendar, '2017-01-03', end)
    if int(np.isfinite(features).all(axis=1).sum()) <= 252 or str(dates[-1]) != end:
        raise ValueError('当前收盘日或 HMM 训练历史不完整')
    directory = Path(root) / 'certalpha_runs/market_current'
    for name, path in (('market.csv', market), ('calendar.csv', calendar)):
        _write(directory / name, path.read_text(encoding='utf-8'), raw=True)
    if any(digest(path) != original[path.name] for path in (market, calendar)):
        raise ValueError('准备 HMM 输入期间源文件发生变化')
    manifest = {'session': end, 'source': source,
                'sha256': {name: digest(directory / name) for name in ('market.csv', 'calendar.csv')}}
    _write(directory / 'inputs.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--market', type=Path, required=True)
    parser.add_argument('--calendar', type=Path, required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--stage-only', action='store_true', help='核验并登记输入，供工作台按钮计算')
    args = parser.parse_args()
    if not args.source.strip():
        parser.error('--source must identify the data source')
    if args.stage_only:
        result = stage(args.root, args.market, args.calendar, source=args.source)
    else:
        result = publish(args.root, args.market, args.calendar, source=args.source)['latest']
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
