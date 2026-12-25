"""D3 面板加载器测试: schema识别/宽表构造/停牌NaN约定/质检/标签/SLP因果性.

P1 schema: EM 与新浪降级格式双源识别, 元数据文件跳过
P2 面板: MultiIndex(field, code), 行对齐并集日历, 停牌 NaN 保留(禁止前向填充)
P3 质检: 缺口率/跳变计数/剔除名单与 data_quality_report.json 结构
P4 标签: fwd5 尾部不足与停牌日置 NaN, 无填充
P5 真实缓存: 297 文件→297 加载, 质检后 universe≥280, 覆盖率均值≥0.9
P6 SLP 因果性: 截断重算不变(前视检测依赖的性质)
"""
import sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha._paths import CACHE_DIR
import numpy as np
import pandas as pd

from certalpha.panel_loader import (build_panel, build_fwd_returns,
                                    stock_history_mask, MIN_TRADING_DAYS)
from certalpha.orchestrator import slp_panel, _slp_series

results = []
def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)

# ---- P1 schema 识别 ----
def make_cache(tmp: Path):
    """构造迷你缓存: 2 EM 格式 + 1 新浪格式 + 1 元数据文件。"""
    em_cols = ["日期", "股票代码", "开盘", "收盘", "最高", "最低", "成交量",
               "成交额", "振幅", "涨跌幅", "涨跌额", "换手率"]
    d1 = pd.DataFrame({
        "日期": ["2024-01-02", "2024-01-03", "2024-01-04"],
        "股票代码": ["000001"] * 3, "开盘": [10, 11, 12], "收盘": [10.5, 11.5, 12.5],
        "最高": [11, 12, 13], "最低": [9.5, 10.5, 11.5], "成交量": [1000, 1200, 900],
        "成交额": [1e7] * 3, "振幅": [5, 5, 5], "涨跌幅": [5, 5, 5],
        "涨跌额": [0.5] * 3, "换手率": [1, 1, 1],
    })
    d2 = d1.copy(); d2["日期"] = ["2024-01-02", "2024-01-03", "2024-01-05"]
    d2["股票代码"] = "000002"; d2["收盘"] = [20, 21, 22]
    sina = pd.DataFrame({
        "date": ["2024-01-02", "2024-01-03"], "open": [30, 31], "high": [32, 33],
        "low": [29, 30], "close": [31, 32], "volume": [500, 600],
        "amount": [1e8, 1e8], "outstanding_share": [1e9, 1e9], "turnover": [0.1, 0.1],
    })
    d1.to_csv(tmp / "000001.csv", index=False, encoding="utf-8-sig")
    d2.to_csv(tmp / "000002.csv", index=False, encoding="utf-8-sig")
    sina.to_csv(tmp / "600000.csv", index=False)
    pd.DataFrame({"000001": [1, 2]}).to_csv(tmp / "csi300_codes.csv", index=False)
    return (d1, d2, sina)

with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    make_cache(tmp)
    b = build_panel(tmp)
    check(f"P1a 元数据跳过, 3股加载(files_loaded={b.meta['files_loaded']})",
          b.meta["files_loaded"] == 3 and b.meta["files_skipped"] == 1)
    check(f"P1b MultiIndex(field,code) 结构({b.panel.columns.nlevels}层)",
          isinstance(b.panel.columns, pd.MultiIndex)
          and set(b.panel.columns.get_level_values(0)) == {"close", "open", "high", "low", "volume", "amount"})
    check(f"P1c 新浪源字段归一(close of 600000={b.close['600000'].dropna().iloc[-1]})",
          b.close["600000"].dropna().iloc[-1] == 32)

# ---- P2 停牌 NaN 约定 ----
with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    d1, d2, sina = make_cache(tmp)
    # 000002 在 01-04 停牌(缺该日行) → 并集日历上应为 NaN
    b = build_panel(tmp)
    idx = b.close.index
    susp_date = pd.Timestamp("2024-01-04")
    is_nan = pd.isna(b.close.loc[susp_date, "000002"]) if susp_date in b.close.index else True
    check(f"P2a 停牌日价格保留为NaN({susp_date.date()})", is_nan)
    # 禁止前向填充: 若 000002 05日有值, 04日仍须 NaN
    check("P2b 无前向填充(停牌日不被前日/后日填充)",
          pd.isna(b.close.loc[susp_date, "000002"]))
    check(f"P2c 并集日历行对齐({len(idx)}日, 含各股全部交易日)",
          len(idx) == 4 and idx.is_monotonic_increasing)

# ---- P3 质检 ----
with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    make_cache(tmp)
    b = build_panel(tmp)
    q = b.quality
    check("P3a 质检报告含阈值/剔除/覆盖率三块",
          "thresholds" in q and "excluded" in q and "coverage" in q
          and q["coverage"]["calendar_days"] == 4)
    # 迷你缓存每股历史<120交易日 → 全部按次新规则剔除(真实场景无此问题)
    check(f"P3b 次新规则剔除迷你缓存3只({q['universe']['excluded_count']})",
          q["universe"]["excluded_count"] == 3
          and all("次新" in e["reason"] for e in q["excluded"]))

# ---- P4 标签 ----
with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    make_cache(tmp)
    b = build_panel(tmp)
    # 正式运行强制 next_open 口径; NaN 语义测试用显式 close_to_close 不依赖默认
    fwd = build_fwd_returns(b.close, horizon=2, open_=b.open_, timing="close_to_close")
    # 最后2日标签应为 NaN(尾部不足)
    tail_nan = pd.isna(fwd.iloc[-1]).all() and pd.isna(fwd.iloc[-2]).all()
    check("P4a 尾部不足horizon的标签为NaN", tail_nan)
    # 停牌日(01-04 无 000002 数据)自身标签应为 NaN(无值可算, 无填充)
    check("P4b 停牌日标签置NaN(无填充)",
          pd.isna(fwd.loc[pd.Timestamp("2024-01-04"), "000002"]))
    mask = stock_history_mask(b.close, min_days=3)
    check("P4c 次新剔除掩码(3日样本中≥3日历史才保留)",
          mask.to_dict() == {"000001": True, "000002": True, "600000": False})
    # P4d next_open 成交标签: close(t+h)/open(t+1)-1, 与 tail_portfolio 同口径
    fwd_no = build_fwd_returns(b.close, horizon=2, open_=b.open_, timing="next_open")
    # 000001: close 10.5/11.5/12.5, open 10/11/12 → 01-02 标签=12.5/11-1
    exp_no = 12.5 / 11.0 - 1.0
    got_no = fwd_no.loc[pd.Timestamp("2024-01-02"), "000001"]
    check(f"P4d next_open 标签=close(t+h)/open(t+1)-1 (got={got_no:.5f}, exp={exp_no:.5f})",
          abs(got_no - exp_no) < 1e-9)
    # 默认即 next_open(正式运行强制): 不传 timing 与显式 next_open 结果一致
    fwd_def = build_fwd_returns(b.close, horizon=2, open_=b.open_)
    check(f"P4e 默认 timing=next_open 强制 (got={fwd_def.loc[pd.Timestamp('2024-01-02'),'000001']:.5f})",
          abs(fwd_def.loc[pd.Timestamp("2024-01-02"), "000001"] - exp_no) < 1e-9)
    # 默认(next_open)缺 open_ 必须报错(fail-closed, 禁止静默回退 close_to_close)
    try:
        build_fwd_returns(b.close, horizon=2)
        check("P4f 默认next_open缺open_抛错(fail-closed)", False)
    except ValueError:
        check("P4f 默认next_open缺open_抛错(fail-closed)", True)

# ---- P5 真实缓存 ----
b_real = build_panel(CACHE_DIR)
check(f"P5a 297文件→297加载, 2元数据跳过({b_real.meta['files_loaded']})",
      b_real.meta["files_loaded"] == 297 and b_real.meta["files_skipped"] == 2)
check(f"P5b 质检后 universe≥280({b_real.meta['universe_after']})",
      b_real.meta["universe_after"] >= 280)
cov = b_real.quality["coverage"]
dc = cov["daily_coverage"]
check(f"P5c 覆盖率均值≥0.9({dc['mean']})", dc["mean"] >= 0.9)
check(f"P5d 跳变指纹干净: 全样本>21%跳变总次数≤10",
      sum(s["n_jumps"] for s in b_real.quality["per_stock"]) <= 10)
check(f"P5e universe_mask 已构造({b_real.universe_type}, {None if b_real.universe_mask is None else b_real.universe_mask.shape})",
      b_real.universe_mask is not None
      and b_real.universe_mask.shape == b_real.close.shape
      and b_real.universe_type in ("point_in_time", "snapshot_padded", "none"))

# ---- P6 SLP 因果性(截断重算不变) ----
rng = np.random.default_rng(3)
px = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 1500)))
px[300:305] = np.nan
s_full = _slp_series(px.astype(float), 0.8)
s_cut = _slp_series(px[:900].astype(float), 0.8)
agree = np.nanmax(np.abs(s_full[:900] - s_cut))
check(f"P6a SLP截断重算不变(max|diff|={agree})", agree == 0.0)
f1 = pd.DataFrame({"a": px, "b": px * 1.3})
f2 = slp_panel(f1, 0.8)
check("P6b slp_panel 宽表算子输出 date×code",
      f2.shape == f1.shape and list(f2.columns) == ["a", "b"])
# 白名单表达式可直接使用 slp(与 make_operator_env 集成)
from certalpha.orchestrator import compile_expression
from certalpha.spec import FactorSpec, LabelSpec
spec = FactorSpec(factor_id="t_slp", hypothesis="h", economic_rationale="r",
                  expression="rank(slp(close, 0.8))", label=LabelSpec(horizon=5))
fn = compile_expression(spec, f1)
out = fn(f1)
check("P6c slp 算子可经白名单表达式调用(rank(slp(close,0.8)))",
      isinstance(out, pd.DataFrame) and out.shape == f1.shape
      and out.notna().any().any())

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
