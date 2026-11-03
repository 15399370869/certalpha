"""P0 任务2: PIT universe (方案2: 本地缓存 + 接口预留).

U1 解析: load_csindex_membership 读多期 xls 拼 [date, code, weight]
U2 掩码: build_universe_mask 三规则(有行情 / 上市满N日 / snapshot 成分过滤)
U3 编排: OrchestratorConfig.use_universe_mask 开关(默认 False 保持 D3 不变;
         True + universe_mask 传入时剔除不可选股进 stages)
U4 upsert: append_membership 追加/覆盖不重复

诚实边界(写入证书):
  * membership 只有 2026-07-31 一期 → universe_type=snapshot_padded (非真 PIT)
  * 真 PIT 调仓日切换留 TODO: from_csmar_index_constituents / from_jqdata_index_members
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from certalpha.pit_cache import (load_csindex_membership, build_universe_mask,
                                  append_membership, CSINDEX_DIR)
from certalpha.panel_loader import build_panel
from certalpha.orchestrator import Orchestrator, OrchestratorConfig
from certalpha.spec import FactorSpec, LabelSpec
from certalpha._paths import CACHE_DIR

results = []
def check(name, ok):
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name)

# ---- U1 解析: 真实缓存目录(已有 HS300_20260731.xls) ----
mem = load_csindex_membership()
check(f"U1a 缓存成员表可读({len(mem)}行, 列={list(mem.columns) if not mem.empty else '空'})",
      not mem.empty and {"date", "code", "weight"}.issubset(mem.columns))
n_snap = mem["date"].nunique() if not mem.empty else 0
check(f"U1b 快照期数≥1(实际{n_snap}期)", n_snap >= 1)
check("U1c 成分 code 已 zfill(6) 数字型", not mem.empty and all(str(c).isdigit() for c in mem["code"]))

# ---- U2 掩码: 合成小面板 ----
dates = pd.date_range("2024-01-01", periods=30, freq="D")
rng = np.random.default_rng(7)
px = pd.DataFrame(rng.random((30, 4)), index=dates, columns=["000001", "600000", "300750", "688999"])
px.iloc[:20, 1] = np.nan   # 600000 晚上市(前20日停牌)
px.iloc[:25, 3] = np.nan   # 688999 更晚
panel_small = pd.concat({"close": px}, axis=1)

# listing-age=0: 只测"无行情过滤"与"成分过滤"
mask0 = build_universe_mask(panel_small, membership=None, min_listing_age=0)
check("U2a 无行情日不入选(600000 前20日 False, 第21日起 True)",
      not bool(mask0.loc[dates[5], "600000"]) and bool(mask0.loc[dates[25], "600000"]))
check("U2b 晚上市股前25日 False, 第26日起 True",
      not bool(mask0.loc[dates[20], "688999"]) and bool(mask0.loc[dates[26], "688999"]))
check("U2c 全程有行情股全 True",
      bool(mask0.loc[dates[0], "000001"]) and bool(mask0.loc[dates[29], "000001"]))

# listing-age=10: 上市满10日才入选(首日推断为面板首个有效日)
mask10 = build_universe_mask(panel_small, membership=None, min_listing_age=10)
check("U2c2 上市满10日才入选(000001 d0 False, d10 True)",
      not bool(mask10.loc[dates[0], "000001"]) and bool(mask10.loc[dates[10], "000001"]))
check("U2c3 600000 上市晚+10日 → 面板尾仍 False(保守)",
      not bool(mask10.loc[dates[29], "600000"]))

# snapshot 过滤: 只保留在成分名单中的
# 注意: 快照日须落在面板日期内(<= t 才生效), 故放在 dates[15] 而非面板外
mem_snap = pd.DataFrame({"date": [dates[15]] * 3,
                          "code": ["000001", "600000", "300750"],
                          "weight": [1.0, 2.0, 3.0]})
mask2 = build_universe_mask(panel_small, membership=mem_snap, min_listing_age=0)
check("U2d snapshot 名单外剔除(688999 False)",
      not bool(mask2.loc[dates[29], "688999"]) and bool(mask2.loc[dates[29], "000001"]))

# ---- U2e E-02 修正: 多快照逐步切换(不倒灌末期) ----
# 面板另加一只全程有行情的 000999, 用于干净验证切换(避开 listing 噪音)
px_full = px.copy()
px_full["000999"] = 1.0
panel_switch = pd.concat({"close": px_full}, axis=1)
# 两期快照: 一期(1/10)含 {000001,000999}; 二期(1/20)改含 {000001,300750}
# 预期: 1/10~1/19 选第一期(000999 True, 300750 False);
#       1/20~ 选第二期(000999 False, 300750 True); 1/10 前全 False
mem_multi = pd.DataFrame({
    "date": [pd.Timestamp("2024-01-10"), pd.Timestamp("2024-01-10"),
             pd.Timestamp("2024-01-20"), pd.Timestamp("2024-01-20")],
    "code": ["000001", "000999", "000001", "300750"],
    "weight": [1.0, 2.0, 1.0, 3.0],
})
mask_multi = build_universe_mask(panel_switch, membership=mem_multi, min_listing_age=0)
check("U2e1 首快照前(1/10前)全 False(早期无 PIT 依据)",
      not bool(mask_multi.loc[dates[0], "000001"])
      and not bool(mask_multi.loc[dates[0], "000999"]))
# dates[15]=2024-01-16 属第一期窗口(< 1/20), 000999 True, 300750 False
check("U2e2 第一期生效窗(dates[15]): 000999 True, 300750 False",
      bool(mask_multi.loc[dates[15], "000999"]) and not bool(mask_multi.loc[dates[15], "300750"]))
check("U2e3 第二期切换后(dates[25]): 000999 False, 300750 True",
      not bool(mask_multi.loc[dates[25], "000999"]) and bool(mask_multi.loc[dates[25], "300750"]))
check("U2e4 000001 两期都在 → 全程 True",
      bool(mask_multi.loc[dates[15], "000001"]) and bool(mask_multi.loc[dates[25], "000001"]))
# E-02 核心回归: 旧实现会把末期(1/20)快照倒灌到 1/10 → 1/10 时 000999 会被误剔除
# 正确行为: 第一期窗口内 000999 仍 True(用当时生效快照)
check("U2e5 无末期倒灌(dates[15] 用第一期, 000999 保留)",
      bool(mask_multi.loc[dates[15], "000999"]))

# ---- U3 编排: 开关默认关, 开时进 stages ----
with tempfile.TemporaryDirectory() as td:
    b = build_panel(CACHE_DIR, min_listing_age=60)   # 真实 297 股面板
    fwd = b.close.pct_change(5).shift(-5)            # 简化 forward(仅测掩码路径)
    spec = FactorSpec(factor_id="pit_t1", hypothesis="h", economic_rationale="r",
                      expression="rank(close / delay(close, 21) - 1)",
                      label=LabelSpec(horizon=5))
    o_off = Orchestrator(OrchestratorConfig(workdir=str(Path(td) / "off")))
    r_off = o_off.process(spec, b.panel, fwd, universe_mask=b.universe_mask)
    check("U3a 默认 use_universe_mask=False 不进 stages",
          "universe_mask" not in r_off["stages"])
    o_on = Orchestrator(OrchestratorConfig(workdir=str(Path(td) / "on"),
                                            use_universe_mask=True))
    r_on = o_on.process(spec, b.panel, fwd, universe_mask=b.universe_mask)
    check("U3b use_universe_mask=True 进 stages(masked_frac 落档)",
          "universe_mask" in r_on["stages"]
          and 0.0 <= r_on["stages"]["universe_mask"]["masked_frac"] <= 1.0
          and r_on["stages"]["universe_mask"]["type"] == "snapshot_padded")

# ---- U4 upsert: 追加不重复 ----
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "membership.parquet"
    # 用真实缓存目录读后覆盖测试临时目录(隔离)
    import certalpha.pit_cache as pc
    old_dir = pc.PIT_CACHE_DIR
    pc.PIT_CACHE_DIR = Path(td)
    try:
        df1 = append_membership(xls_path=None)   # 空追加
        df2 = append_membership(xls_path=None)
        check("U4a 空表追加不报错且不产生重复", len(df2) == len(df1))
    finally:
        pc.PIT_CACHE_DIR = old_dir

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
