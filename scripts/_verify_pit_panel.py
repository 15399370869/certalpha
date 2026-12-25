import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# -*- coding: utf-8 -*-
"""PIT+退市合并面板(2015起) mask 生效性验证(一次性)."""
import sys
sys.path.insert(0, ".")
import pandas as pd
from pathlib import Path
from certalpha.panel_loader import build_panel

tgt = Path(_ca_path('CERTALPHA_WS_ROOT', r"/data/akshare_cache/zz1000_pit_plus_delisted_2015"))
b = build_panel(tgt)
m = b.universe_mask
print("universe_type:", b.universe_type, "| codes:", len(b.codes), "| days:", len(m))

for win in ("2015-06", "2018-06", "2020-06", "2023-08"):
    sl = m.loc[pd.Timestamp(win + "-01"):pd.Timestamp(win + "-28")]
    print(f"{win} 每日可入选 ≈ {sl.values.sum(axis=1).mean():.0f}")

# 退市股: mask 最后一个 True 日应≈退市日前(存活剔除生效)
lm = pd.read_csv(Path(_ca_path('CERTALPHA_WS_ROOT', r"/data/listing_master.csv")), dtype=str)
col_del = {r["code"]: r.get("delist_date") or r.get("list_date_2") or ""
           for _, r in lm.iterrows()}
in_panel = [c for c in lm["code"] if c in m.columns]
n_checked = n_late = 0
for code in in_panel[:40]:
    s = m[code]
    true_dates = s[s].index
    if len(true_dates) == 0:
        continue
    dd = col_del.get(code, "")
    if not dd:
        continue
    n_checked += 1
    if pd.Timestamp(str(true_dates.max())) > pd.Timestamp(dd):
        n_late += 1
print(f"退市股在面板 {len(in_panel)} 只; 检查 {n_checked} 只, "
      f"mask 晚于退市日 {n_late} 只 (应为0)")
