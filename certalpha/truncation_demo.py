"""Fixed control experiment for the chat demo; no arbitrary code or market backtest."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .lookahead import detect_lookahead


def run_truncation_demo() -> str:
    seed = 42
    rng = np.random.default_rng(seed)
    panel = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (120, 8)), axis=0)),
        index=pd.bdate_range('2020-01-01', periods=120),
        columns=[f'SYN{i:02d}' for i in range(8)],
    )
    probes = [20, 40, 60, 80, 100, 118]
    causal = lambda p: p / p.shift(1) - 1
    cheating = lambda p: p.shift(-1) / p - 1
    normal = detect_lookahead(causal, panel, probe_dates=probes)
    future = detect_lookahead(cheating, panel, probe_dates=probes)
    date = panel.index[probes[0]]
    full = float(cheating(panel).loc[date].iloc[0])
    cut = cheating(panel.loc[:date]).loc[date].iloc[0]
    data_hash = hashlib.sha256(pd.util.hash_pandas_object(panel, index=True).values.tobytes()).hexdigest()[:16]
    detector_hash = hashlib.sha256(Path(__file__).with_name('lookahead.py').read_bytes()).hexdigest()[:16]
    demo_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    return '\n'.join([
        '## 截断探针：未来数据候选检查失败',
        '**真实工具计算 · 合成数据对照实验 · 非市场收益回测**',
        '',
        '| 对照候选 | Python 计算定义 | 检查点 | 不一致 | 判定 |',
        '|---|---|---:|---:|---|',
        f'| 正常对照 | `p / p.shift(1) - 1` | {normal["checked_points"]} | {len(normal["violations"])} | {"失败" if normal["lookahead"] else "通过"} |',
        f'| 故意前视 | `p.shift(-1) / p - 1` | {future["checked_points"]} | {len(future["violations"])} | {"失败：发现未来数据依赖" if future["lookahead"] else "通过"} |',
        '',
        f'**同一天重算证据：{date:%Y-%m-%d}，SYN00**',
        f'- 保留完整数据：因子值 = {full:.8f}',
        f'- 仅保留当日及以前数据：因子值 = {"NaN（明日价格不可得）" if pd.isna(cut) else str(cut)}',
        f'- 原因：{str(future["violations"][0]) if future["violations"] else "无违规"}（NaN 位置不一致）',
        '',
        f'**候选检查失败；探针对照测试{"通过" if future["lookahead"] and not normal["lookahead"] else "失败"}。**',
        '范围：只验证本次因子计算函数的抽样截断一致性，不代表全训练链无前视，也不证明因子能盈利。',
        f'复现：seed={seed} · 120 个工作日 × 8 个合成标的 · 探针位置={probes}',
        f'数据指纹 {data_hash} · 检测器 {detector_hash} · 演示代码 {demo_hash}',
    ])
