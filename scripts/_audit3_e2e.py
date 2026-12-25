# -*- coding: utf-8 -*-
"""第三轮修复端到端验证: G1 动态切点拒绝 / G2 面板hash区分 / G4 mask接线."""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

# ---- G2: 面板级 hash 能区分数据集 ----
from certalpha.panel_loader import panel_data_hash
from certalpha._paths import DATA_DIR
h_zz = panel_data_hash(f"{DATA_DIR}/akshare_cache/zz1000")
h_c = panel_data_hash(f"{DATA_DIR}/akshare_cache/zz1000_plus_delisted_2018")
print(f"G2: zz1000 hash={h_zz[:12]} | 合并面板 hash={h_c[:12]} | 可区分: {h_zz != h_c and h_zz != ''}")

# ---- G1: 模拟工作台动态切点(换区间→切点漂移)被重叠判定拦截 ----
from certalpha import holdout as H
tmp = tempfile.mkdtemp()
H.SEAL_DIR, H.REGISTRY_FP = tmp, os.path.join(tmp, "reg.json")
DH = "panelhash_e2e"
H.register_holdout_consumption("2024-01-01", "protoX", data_hash=DH,
                               holdout_end="2026-09-01")
# 用户换回测区间 → _dynamic_holdout 给 2024-08-15(与消耗段重叠~78%)
try:
    H._enforce_global_holdout_registry("2024-08-15", "protoX", data_hash=DH,
                                       holdout_end="2026-09-01")
    print("G1 e2e: 未拦截 ✗")
except RuntimeError as e:
    print(f"G1 e2e: 动态切点被拒 ✓ ({str(e)[20:60]}...)")

# ---- G4: build_panel 对合并面板应用存活 mask(池含退市股 → n_pool_hit>0) ----
from certalpha.panel_loader import build_panel
cache = f"{DATA_DIR}/akshare_cache/zz1000_plus_delisted_2018"
bundle = build_panel(cache, use_cache=True)
dm = (bundle.meta or {}).get("delisting_mask", {})
print(f"G4: mask applied={dm.get('applied')} 池内退市股命中={dm.get('n_pool_hit')}只 "
      f"死亡单元格={dm.get('n_dead_cells')}")
# 幸存池应为 no-op
bundle2 = build_panel(f"{DATA_DIR}/akshare_cache/zz1000", use_cache=True)
dm2 = (bundle2.meta or {}).get("delisting_mask", {})
print(f"G4: 幸存池 zz1000 命中={dm2.get('n_pool_hit')}只(应为0, no-op) "
      f"universe_mask 非空: {bundle2.universe_mask is not None}")
# mask 正确性抽查: 一只退市股在退市日后必须 False
if dm.get("applied") and bundle.universe_mask is not None:
    m = bundle.universe_mask
    from certalpha.listing_master import fetch_listing_master
    lm = fetch_listing_master()
    pool_hit = lm[lm["code"].isin(m.columns)]
    row = pool_hit.iloc[0]
    code, dl = row["code"], pd.Timestamp(row["delist_date"])
    col = m[code]
    after = col[col.index >= dl]
    before = col[(col.index >= dl - pd.Timedelta(days=10)) & (col.index < dl)]
    print(f"G4: 抽查 {code}(退市 {dl.date()}): 退市后全False={not after.any()} "
          f"退市前有值={bool(before.any())}")
