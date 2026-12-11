# -*- coding: utf-8 -*-
"""test_csmar_loader — CSMAR 数据世界 (data_csmar/) 装载器回归 (2026-09-13 用户裁定: 禁 akshare)。

W1 可用性探测与数据锚 (anchor 缺失/目录空 → False / 稳定 hash)
W2 行情链: Dretwd cumprod 推导 close, 面板日收益率与 CSMAR 官方 Dretwd 逐日一致
W3 真 PIT 掩码: universe_mask_from_events 每变更日成分规模合理 + 退市票被剔除
W4 财务 as-of 快路径与 PIT 版本链参考实现逐位等价 (2026-10-07 口径换代)
W5 缺表诚实报错: csmar_available=False 环境给出可操作错误 (monkeypatch)

台账/生产零接触: 全程 CERTALPHA_LOCKS 由 run_all 统一指到临时目录。
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(f"  [{'OK' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail and not cond else ""))


import certalpha.csmar_loader as wl

# ---- W1 可用性与锚 ----
avail = wl.csmar_available()
check("W1a csmar_available 返回 bool", isinstance(avail, bool))
if not avail:
    check("完整数据集成要求 CSMAR 行情可用", False)
if avail:
    h1, h2 = wl.csmar_data_anchor(), wl.csmar_data_anchor()
    check("W1b 数据锚稳定(两次一致且64位hex)", h1 == h2 and len(h1) == 64
          and all(c in "0123456789abcdef" for c in h1), h1)

# ---- W2 行情链 (短窗口: 2023 单年分片, 秒级) ----
if avail:
    with tempfile.TemporaryDirectory() as td:
        os.environ["CERTALPHA_LOCKS"] = td
        bundle = wl.load_price_bundle("2023-01-01", "2023-03-31")
        check("W2a close 面板非空", bundle.close is not None and bundle.close.size > 0,
              str(bundle.meta))
        # 链自洽: 面板日收益率必须与 CSMAR Dretwd 逐日一致 (max abs 误差 < 1e-4)
        w = wl._load_table("TRD_Dalyr", year_lo=2023, year_hi=2023)
        w["code"] = w["Stkcd"].astype(str).str.slice(0, 6)
        w["dt"] = pd.to_datetime(w["Trddt"])
        w["r"] = pd.to_numeric(w["Dretwd"], errors="coerce")
        ref = w.pivot_table(index="dt", columns="code", values="r", aggfunc="last")
        ret = bundle.close.pct_change()
        common = ret.index.intersection(ref.index)[1:]
        cols = [c for c in ret.columns if c in ref.columns][:200]
        a = ret.loc[common, cols].values
        b = ref.loc[common, cols].values
        m = ~(np.isnan(a) | np.isnan(b))
        err = np.nanmax(np.abs(a[m] - b[m]))
        check("W2b 链收益率≡CSMAR Dretwd (|max err|<1e-4)", err < 1e-4,
              f"err={err:.2e}")
        q = bundle.quality
        check("W2c 质检报告为 dict", isinstance(q, dict))

# ---- W3 真 PIT 掩码 ----
check("W3-0 中证A500 映射为官方代码000510",
      wl._UNIVERSE_INDEX.get("a500") == "000510"
      and "zz500" not in wl._UNIVERSE_INDEX)
if avail:
    dates = pd.bdate_range("2015-01-01", "2015-03-31")
    codes = [f"{i:06d}" for i in range(1, 40)] + ["600000"]   # 000004 已在 range 内(2014退市)
    mask = wl.universe_mask_from_events(dates, codes)
    frac = mask.mean().mean()
    check("W3a 掩码形状与值域", mask.shape == (len(dates), len(codes))
          and bool(mask.values.dtype == bool) and 0.0 < frac < 1.0, f"frac={frac:.3f}")
    # 000004 (2014 年摘牌) 在 2015 窗口内不可能是中证1000成分 → 全窗不可选
    if "000004" in mask.columns:
        col = mask["000004"]
        check("W3b 退市票在全窗口内不可选", int(col.sum()) == 0,
              f"alive={int(col.sum())}d")
    # 本地事件表必须实际含 A500；UI 提供该股票池不能只改标签。
    idx_samples = wl._load_table("IDX_Samples")
    idx_codes = idx_samples["Indexcd"].astype(str).str.zfill(6)
    check("W3c 本地 IDX_Samples 含中证A500成分事件",
          bool((idx_codes == "000510").any()))
    a500_rows = idx_samples[idx_codes == "000510"]
    a500_codes = (a500_rows["Chgsmp02"].astype(str)
                  .str.extract(r"(\d{6})")[0].dropna().unique().tolist())
    a500_dates = pd.bdate_range("2024-09-23", "2024-10-31")
    a500_mask = wl.universe_mask_from_events(a500_dates, a500_codes,
                                             index_code="000510")
    check("W3d A500 发布后 PIT 掩码至少一天有成分",
          bool(a500_mask.to_numpy().any()))

# ---- W4 财务 as-of 快路径等价 (3票, 2015 单年) ----
if avail:
    codes3 = ["000001", "000002", "600000"]
    dates3 = pd.bdate_range("2015-01-01", "2015-12-31")
    new_panels, meta = wl.load_finance_panels_b(dates3, codes3)
    check("W4a 24 原生 + 4 派生字段齐返回",
          set(wl.FIN_CSMAR_FIELDS) <= set(new_panels)
          and {"roe", "debt_ratio", "gross_margin", "bps"} <= set(new_panels)
          and "net_profit" in new_panels,
          f"got={len(new_panels)} keys={sorted(new_panels)[:6]}...")
    # PIT 版本链参考实现独立复刻对 net_profit 逐位对照
    # (2026-10-07 口径换代: 旧 IfCorrect==0 参考与版本链在本窗口差 51 点, 全部=
    #  000001 更正行生效且公告日早于窗口, 无前视 — 归因 Temp/diag_w4b.py;
    #  参考实现按新口径重写, pandas 向量化独立路径, 不调用实现内 _normalize_rp)
    p = wl._load_table("FIN_PreDisclosure")
    p["rp"] = pd.to_datetime(p["Accper"], errors="coerce")
    p["eff"] = pd.to_datetime(p["Actudt"], errors="coerce")
    p["code"] = p["Stkcd"].astype(str).str.slice(0, 6)
    disc = p.dropna(subset=["rp", "eff"]).groupby(["code", "rp"])["eff"].min()
    t = wl._load_table("FS_Comins")
    t["code"] = t["Stkcd"].astype(str).str.slice(0, 6)
    t["rp"] = pd.to_datetime(t["Accper"], errors="coerce")
    t["DeclareDate"] = pd.to_datetime(t["DeclareDate"], errors="coerce")
    t["Typrep"] = t["Typrep"].astype(str)
    t["IfCorrect"] = pd.to_numeric(t["IfCorrect"], errors="coerce")
    # 独立 rp 规范化 (01-01 年报错位 → 上年 12-31)
    _md = t["rp"].dt.strftime("%m-%d")
    _j = _md == "01-01"
    t.loc[_j, "rp"] = pd.to_datetime(
        {"year": t.loc[_j, "rp"].dt.year - 1, "month": 12, "day": 31})
    t["origin"] = (_j == False).astype(int)
    # 同键原生优先
    _hn = t.groupby(["code", "rp"])["origin"].transform("max")
    base = t[(t["Typrep"] == "A") & ((t["origin"] == 1) | (_hn == 0))].copy()
    base["value"] = pd.to_numeric(base["B002000101"], errors="coerce")
    base = base.dropna(subset=["value", "rp"])
    # 版本链 eff: 更正行=自身 DeclareDate; 首披=min(Actudt, Declare)
    d2 = disc.reindex(pd.MultiIndex.from_frame(base[["code", "rp"]]))
    dd = d2.values.astype("datetime64[ns]")
    de = base["DeclareDate"].values.astype("datetime64[ns]")
    nat = np.timedelta64("NaT")
    _corr = base["IfCorrect"].fillna(0).to_numpy() > 0
    base["eff"] = [
        (b if b != nat else np.timedelta64("NaT")) if c else
        (min(a, b) if (a != nat and b != nat) else (a if a != nat else b))
        for a, b, c in zip(dd, de, _corr)]
    base = base.dropna(subset=["eff"])
    # 同 (code,eff) → IfCorrect 大者 (稳定排序后 keep last)
    base = base.sort_values(["eff", "IfCorrect"], kind="mergesort")
    base = base.drop_duplicates(["code", "eff"], keep="last")
    # TTM 事件链独立复刻 (冻结公式 ttm_from_ytd 调 field_semantics,
    # 事件调度在此独立实现): 按 eff 推进 state, 窗口内重算, TTM(latest) 挂 eff
    from certalpha.field_semantics import ttm_from_ytd as _ttm_ref
    _rows = []
    for _c, _g in base.groupby("code"):
        _g = _g.sort_values("eff", kind="mergesort")
        _st, _tl = {}, float("nan")
        for _e, _r, _v in zip(_g["eff"], _g["rp"], _g["value"]):
            _r = pd.Timestamp(_r)
            _st[_r] = float(_v)
            _lt = max(_st)
            if _r >= _lt - pd.DateOffset(years=1):
                _tl = float(_ttm_ref(pd.Series(_st, dtype="float64")
                                     .sort_index()).get(_lt, float("nan")))
            _rows.append((_c, _e, _tl))
    old_panel = wl._asof_ffill(
        pd.DataFrame(_rows, columns=["code", "eff", "value"]), dates3, codes3)
    eq = np.array_equal(np.nan_to_num(new_panels["net_profit"].values, nan=-9e9),
                        np.nan_to_num(old_panel.values, nan=-9e9))
    check("W4b 快路径与版本链参考实现逐位等价", eq)

# ---- W5 缺数据诚实报错 ----
_orig_dir = wl.CSMAR_DIR
try:
    wl.CSMAR_DIR = Path(tempfile.mkdtemp()) / "nope"
    check("W5a 缺目录 csmar_available=False", not wl.csmar_available())
    try:
        wl.load_price_bundle("2023-01-01", "2023-01-31")
        raised = False
    except FileNotFoundError:
        raised = True
    check("W5b 缺数据装载抛 FileNotFoundError(不静默造假)", raised)
finally:
    wl.CSMAR_DIR = _orig_dir

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
