# -*- coding: utf-8 -*-
"""第三轮审计复现脚本: G1 换切点绕过 / G2 registry 数据指纹错位 / G3 冲击σ前视."""
import os, sys, tempfile
os.environ["CERTALPHA_LOCKS"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from certalpha import holdout as H

tmp = tempfile.mkdtemp()
H.SEAL_DIR = tmp
H.REGISTRY_FP = os.path.join(tmp, "registry.json")

# ---- G1: 同数据同协议, 切点滑动一天(封存段 99% 重叠) → registry 拦不拦? ----
H._enforce_global_holdout_registry("2024-01-01", "hashA")
os.environ.pop("CERTALPHA_HOLDOUT_FIRST_USE", None)
H.register_holdout_consumption("2024-01-01", "hashA")
try:
    H._enforce_global_holdout_registry("2024-01-02", "hashA")
    print("G1 实锤: 切点滑一天 → registry 放行 (可反复看几乎同一封存段)")
except RuntimeError as e:
    print("G1 已拦截:", str(e)[:70])

# ---- G2: registry key 的 data_hash 来源 ----
from certalpha._paths import CACHE_DIR
from certalpha import manifests as mf
h_exp = mf.data_manifest_hash(CACHE_DIR)
import datetime
mt = datetime.datetime.fromtimestamp(os.path.getmtime(os.path.join(CACHE_DIR, "MANIFEST.json")))
print(f"G2: registry data_hash={h_exp[:12]}.. 来自 {CACHE_DIR} (MANIFEST 写于 {mt:%Y-%m-%d})")
print("    → zz1000/退市合并面板在 data/akshare_cache/, 不在该指纹域内")

# ---- G3: sig20 在信号日 i 含 r_oo[i]=open[i+2]/open[i+1]-1 → 未来开盘价污染 ----
n = 40
idx = pd.date_range("2024-01-01", periods=n)
open_ = pd.DataFrame({f"S{i}": 10.0 + 0.01 * i + np.sin(np.arange(n) / 3) for i in range(5)})
open_.iloc[32, 0] = open_.iloc[32, 0] * 1.5  # 未来第33天开盘暴涨(信号日30收盘不可知)
r_oo = open_.shift(-2) / open_.shift(-1) - 1.0
sig20_now = r_oo.rolling(20, min_periods=10).std()
sig20_fix = r_oo.shift(2).rolling(20, min_periods=10).std()  # 只用截至信号日已实现的 open→open
print(f"G3: 信号日30 σ现口径={sig20_now.iloc[30,0]:.6f} vs 无前视口径={sig20_fix.iloc[30,0]:.6f}"
      f" → 未来开盘价把冲击输入抬高 {sig20_now.iloc[30,0]/sig20_fix.iloc[30,0]:.2f}x")
