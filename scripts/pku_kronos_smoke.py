import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# -*- coding: utf-8 -*-
"""Kronos 冒烟 (工程试跑, 非正式产物): 真实权重 + 真实 panel K线, 验证管线可出非 Mock 预测."""
import os, sys, time, hashlib
os.environ.pop("PYTHONPATH", None)
os.environ.pop("PYTHONHOME", None)

import numpy as np
import pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from certalpha import pku_data

KRONOS_SRC = os.environ.get("PKU_KRONOS_SRC", _ca_path('CERTALPHA_WS_ROOT', r"\kronos_src"))
WEIGHTS = os.environ.get("PKU_KRONOS_WEIGHTS", _ca_path('CERTALPHA_WS_ROOT', r"\kronos_weights"))
sys.path.insert(0, KRONOS_SRC)

import torch
torch.set_num_threads(8)
from model import Kronos, KronosTokenizer, KronosPredictor

t0 = time.time()
tok_dir = os.path.join(WEIGHTS, "NeoQuasar--Kronos-Tokenizer-base")
mdl_dir = os.path.join(WEIGHTS, "NeoQuasar--Kronos-small")

tokenizer = KronosTokenizer.from_pretrained(tok_dir)
model = Kronos.from_pretrained(mdl_dir)
predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=512)
print(f"[smoke] loaded tokenizer+model on cpu ({time.time()-t0:.1f}s)", flush=True)

# ---- 真实 K 线: 选 2 只股票 x 1 个锚点, lookback=320, pred_len=5 ----
panel, _ = pku_data.load_development_kline("2023-08-07")
close, op, hi, lo, vo, am = (panel[k] for k in ("close", "open", "high", "low", "volume", "amount"))

anchor = pd.Timestamp("2022-06-30")
lookback, pred_len = 320, 5
cols = ["open", "high", "low", "close", "volume", "amount"]
res = {}
for code in [close.columns[0], close.columns[1]]:
    df = pd.DataFrame({"open": op[code], "high": hi[code], "low": lo[code],
                       "close": close[code], "volume": vo[code], "amount": am[code]})
    df = df.loc[:anchor].dropna().iloc[-lookback:]
    assert len(df) == lookback, f"{code} 历史窗口不足: {len(df)}"
    x_df = df[cols].reset_index(drop=True)
    x_ts = pd.Series(df.index)
    y_ts = pd.Series(pd.bdate_range(df.index[-1] + pd.Timedelta(days=1), periods=pred_len))
    torch.manual_seed(42)
    t1 = time.time()
    pred = predictor.predict(df=x_df, x_timestamp=x_ts, y_timestamp=y_ts,
                             pred_len=pred_len, T=1.0, top_p=0.9, sample_count=4)
    dt = time.time() - t1
    res[code] = (x_df, x_ts, y_ts, pred)
    print(f"[smoke] {code} anchor={df.index[-1].date()} lookback={len(df)} "
          f"pred {pred_len}d x4 paths in {dt:.1f}s", flush=True)
    print(pred[["close"]].head(), flush=True)

# ---- 必做测试1: 同输入同 seed 输出一致 ----
code = list(res)[0]
x_df, x_ts, y_ts, pred1 = res[code]
torch.manual_seed(42)
pred2 = predictor.predict(df=x_df, x_timestamp=x_ts, y_timestamp=y_ts,
                          pred_len=pred_len, T=1.0, top_p=0.9, sample_count=4)
same = np.allclose(pred1.to_numpy(np.float64), pred2.to_numpy(np.float64), equal_nan=True)
assert same, "同 seed 复现失败"
print("[smoke] TEST1 same-seed reproducibility: PASS", flush=True)

# ---- 必做测试2: 修改未来数据不影响该锚点预测 (管线切片无前视) ----
code0 = list(res)[0]
src = pd.DataFrame({"open": op[code0], "high": hi[code0], "low": lo[code0],
                    "close": close[code0], "volume": vo[code0], "amount": am[code0]})
src_mut = src.copy()
src_mut.loc[src_mut.index > anchor] = src_mut.loc[src_mut.index > anchor] * 1.3   # 篡改锚点之后全部数据
win_a = src.loc[:anchor].dropna().iloc[-lookback:]
win_b = src_mut.loc[:anchor].dropna().iloc[-lookback:]
assert win_a.equals(win_b), "切片受未来数据污染"
torch.manual_seed(42)
pred4 = predictor.predict(df=win_a[cols].reset_index(drop=True),
                          x_timestamp=pd.Series(win_a.index), y_timestamp=y_ts,
                          pred_len=pred_len, T=1.0, top_p=0.9, sample_count=4)
same4 = np.allclose(pred1.to_numpy(np.float64), pred4.to_numpy(np.float64), equal_nan=True)
assert same4, "同窗口重算结果不一致"
print("[smoke] TEST2 future-data mutation does not affect anchor window: PASS", flush=True)
print("[smoke] NOTE: y_timestamp 平移会改变输出 (Kronos 时间感知特性, 非泄漏); "
      "predict 输入仅含 <=anchor 行, 前视由切片断言保证", flush=True)
print(f"[smoke] ALL PASS elapsed={time.time()-t0:.1f}s", flush=True)
print(f"[smoke] torch={torch.__version__} threads={torch.get_num_threads()}", flush=True)
