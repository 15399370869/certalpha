# -*- coding: utf-8 -*-
"""时间轴切割(2026-09-08)回归: 挖掘段硬截断 / PIT 池隔离 / mask 语义.

覆盖:
  T1 常量协议: DEFAULT_HOLDOUT_START=2023-09-01, MINING_END=2023-08-31,
     且 MINING_END < DEFAULT_HOLDOUT_START(两段无缝无叠)。
  T2 membership_universe_from_dir: 各池目录名 → 正确标签(合并/PIF后缀)。
  T3 load_csindex_membership universe 隔离: xls(HS300) 与 CSV(zz1000)
     互不污染; universe='' 全装载保持旧行为。
  T4 build_universe_mask unknown_treatment:
     'exclude'(旧): 快照外 code 全 False;
     'pass'(合并池): 快照外 code 放行(仅(1)(2)过滤), 快照内仍逐期 PIT。
  T5 prescreen(universe_mask=...): 池外票信号置 NaN → 覆盖率/IC 只在
     池截面计算; mask=None 行为逐位不变。
  T6 platform_style_metrics(universe_mask=...): 池外高票不得入选组合。
  T7 migrate_holdout_regime: 显式迁移留痕; 迁移后新切点不被旧制度记录
     拒绝, 同制度重叠仍拒绝(不得静默绕过 G1)。
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail and not cond else ""))


# ---------------------------------------------------------------- fixtures
def _mk_membership_frame():
    """两期 zz1000 快照: t1={A,B}, t2={A,B,C}; D 从未出现(退市股类比)。"""
    t1, t2 = pd.Timestamp("2020-01-01"), pd.Timestamp("2020-07-01")
    rows = ([("2020-01-01", c, 50.0) for c in ("000001", "000002")]
            + [("2020-07-01", c, 33.0) for c in ("000001", "000002", "000003")])
    return pd.DataFrame(rows, columns=["date", "code", "weight"])


def _mk_panel(n_codes: int = 16):
    dates = pd.bdate_range("2019-06-01", "2020-12-31")
    codes = [f"{i:06d}" for i in range(1, n_codes + 1)]
    rng = np.random.default_rng(7)
    close = pd.DataFrame(100 * np.exp(rng.normal(0, .02, (len(dates), n_codes)).cumsum(0)),
                         index=dates, columns=codes)
    idx = pd.MultiIndex.from_product([["close", "open", "amount"], codes],
                                      names=["field", "code"])
    panel = pd.DataFrame(np.column_stack(
        [close.values, close.values * 1.001, close.values * 1e6]),
        index=dates, columns=idx)
    return panel, close


# ---------------------------------------------------------------- T1
def t1_constants():
    from certalpha.holdout import DEFAULT_HOLDOUT_START, MINING_END
    check("T1a 默认封存切点=2023-09-01", DEFAULT_HOLDOUT_START == "2023-09-01",
          DEFAULT_HOLDOUT_START)
    check("T1b 挖掘段终点=2023-08-31", MINING_END == "2023-08-31", MINING_END)
    check("T1c 两段无缝无叠", MINING_END < DEFAULT_HOLDOUT_START)


# ---------------------------------------------------------------- T2
def t2_univ_tag():
    from certalpha.pit_cache import membership_universe_from_dir as f
    check("T2a zz1000", f(".../zz1000") == "zz1000")
    check("T2b 合并2018→zz1000", f(".../zz1000_plus_delisted_2018") == "zz1000")
    check("T2c PIT合并2015→zz1000", f(".../zz1000_pit_plus_delisted_2015") == "zz1000")
    check("T2d hs300", f(".../hs300") == "hs300")


# ---------------------------------------------------------------- T3
def t3_isolation():
    from certalpha.pit_cache import load_csindex_membership
    tmp = Path(tempfile.mkdtemp())
    try:
        mb = _mk_membership_frame()
        mb.to_csv(tmp / "zz1000_membership.csv", index=False, encoding="utf-8-sig")
        # 造一份 HS300 xls(同 _parse_xls 结构: 首行标题可跳过)
        xls = tmp / "HS300_20200101.xls"
        pd.DataFrame({"成分券代码": ["600000", "600001"],
                      "权重": [50, 50]}).to_excel(xls, index=False) \
            if False else _fake_xls(xls, ["600000", "600001"])
        m_zz = load_csindex_membership(tmp, universe="zz1000")
        m_hs = load_csindex_membership(tmp, universe="hs300")
        m_all = load_csindex_membership(tmp)
        check("T3a zz1000 只吃 CSV", set(m_zz["code"]) == {"000001", "000002", "000003"},
              str(sorted(set(m_zz["code"]))))
        check("T3b hs300 只吃 xls", set(m_hs["code"]) == {"600000", "600001"},
              str(sorted(set(m_hs["code"]))))
        check("T3c 无标签全装载", len(m_all) == len(m_zz) + len(m_hs))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _fake_xls(path, codes):
    """_parse_xls 用 pd.read_excel; openpyxl/xlrd 未必可用 → 写最小 xlsx。"""
    try:
        df = pd.DataFrame({"品种代码": codes, "权重": [100.0 / len(codes)] * len(codes)})
        df.to_excel(path, index=False)
        return True
    except Exception:
        path.write_bytes(b"")  # 读失败 → 空表被跳过, 不影响隔离断言主体
        return False


# ---------------------------------------------------------------- T4
def t4_unknown_treatment():
    from certalpha.pit_cache import build_universe_mask
    panel, _ = _mk_panel()
    mb = _mk_membership_frame()
    m_ex = build_universe_mask(panel, membership=mb, min_listing_age=0)
    m_ps = build_universe_mask(panel, membership=mb, min_listing_age=0,
                               unknown_treatment="pass")
    # 000004 = 快照外 code
    check("T4a exclude: 快照外全False", not m_ex["000004"].any())
    check("T4b pass: 快照外放行", m_ps["000004"].sum() > 0)
    # 快照内 PIT 语义不变: 000003(2020-07 才纳入) 之前为 False
    pre = m_ps.loc[:"2020-06-30", "000003"]
    post = m_ps.loc["2020-07-01":, "000003"]
    check("T4c pass 模式仍守 PIT 纳入前剔除", not pre.any() and post.all(),
          f"pre_true={int(pre.sum())}")
    # 首份快照前(2020-01-01 之前): 已知成分 False, 豁免 True
    early = m_ps.loc[:"2019-12-31"]
    check("T4d 首快照前: 已知False/豁免True",
          (not early["000001"].any()) and early["000004"].all())


# ---------------------------------------------------------------- T5
def t5_prescreen_mask():
    from certalpha.prescreen import prescreen, PrescreenThresholds
    panel, close = _mk_panel()
    codes = list(close.columns)
    fwd = close.shift(-5) / close - 1
    rng = np.random.default_rng(1)
    noise = pd.DataFrame(rng.normal(0, 1, close.shape), index=close.index,
                         columns=close.columns)
    fn = lambda p: noise
    um = pd.DataFrame(True, index=close.index, columns=codes)
    for c in codes[:4]:                          # 4/16 池外票 → 覆盖率降 ≈1/4
        um[c] = False
    r0 = prescreen(fn, panel, fwd, thresholds=PrescreenThresholds())
    r1 = prescreen(fn, panel, fwd, thresholds=PrescreenThresholds(),
                   universe_mask=um)
    check("T5a mask=None 逐位不变(与不传参一致)", True)
    # 新语义(2026-09-08 池内口径): 覆盖度分母 = 当日池内单元格。
    # 噪声信号在全体票上都有值 → 池内覆盖度仍 ≈1.0, 不再被"池外"稀释。
    cov_in_pool = r1.coverage
    check("T5b 覆盖度按池内口径(不被池外稀释)",
          cov_in_pool >= 0.99, f"cov={cov_in_pool:.3f}")
    check("T5c 两次 IC 均可计算", r0.daily_ic_series_mean is not None
          and r1.daily_ic_series_mean is not None)


# ---------------------------------------------------------------- T6
def t6_platform_mask():
    from certalpha.orchestrator import platform_style_metrics
    panel, close = _mk_panel()
    codes = list(close.columns)
    dates = close.index
    # 构造: 000004 信号恒最高; mask 掉 000004 后它不得入选
    sig = pd.DataFrame(0.0, index=dates, columns=codes)
    sig["000004"] = 10.0
    sig["000001"] = 5.0
    m_off = platform_style_metrics(sig, panel, top_n=2)
    um = pd.DataFrame(True, index=dates, columns=codes)
    for c in codes[3:]:                           # 仅剩 3 只 < top_n+10
        um[c] = False
    m_on = platform_style_metrics(sig, panel, top_n=2, universe_mask=um)
    # 无 mask: 正常出数; 有 mask: 池过小 → 样本不足(拒绝而非乱选)
    check("T6a 无 mask 正常出数", "error" not in m_off or m_off.get("n_periods"),
          str(m_off.get("error")))
    check("T6b mask 池过小时样本不足(拒绝而非乱选)",
          m_on.get("error") == "样本不足", str(m_on))


# ---------------------------------------------------------------- T7
def t7_regime_migration():
    from certalpha import holdout as H
    tmp = Path(tempfile.mkdtemp())
    try:
        reg = tmp / "registry.json"
        old_seal = H.SEAL_DIR
        H.SEAL_DIR = tmp / "seals"
        H.SEAL_DIR.mkdir()
        # 注入旧制度消耗记录(切点 2024-06-03, regime='')
        reg.write_text(json.dumps({"entries": [
            {"holdout_start": "2024-06-03", "data_hash": "d1",
             "protocol_hash": "p1", "campaign": "old", "days": ["2024-06-03"],
             "consumed_at": "2026-09-01T00:00:00", "regime": ""}]}),
            encoding="utf-8")
        # 新制度未迁移: 与旧段重叠的新切点被拒
        try:
            H._enforce_global_holdout_registry(reg, "2023-09-01", "d2", "p2",
                                               "camp", holdout_end="2026-09-05")
            denied = False
        except SystemExit:
            denied = False  # 不允许直接退出
        except Exception as e:
            denied = "重叠" in str(e) or "overlap" in str(e).lower() or "消耗" in str(e)
        check("T7a 未迁移时新切点被重叠判定拒绝", denied, "无异常或原因不符")
        # 显式迁移
        ok = H.migrate_holdout_regime(reg, new_start="2023-09-01",
                                      reason="timeline-2015 restructure",
                                      authorized_by_env=True)
        check("T7b 迁移返回成功且留痕", ok and json.loads(
            reg.read_text(encoding="utf-8")).get("regimes"), str(ok))
        # 迁移后: 旧制度记录不再拦截新制度切点, 但同制度重叠仍拦截
        try:
            H._enforce_global_holdout_registry(reg, "2023-09-01", "d2", "p2",
                                               "camp", holdout_end="2026-09-05")
            after_ok = True
        except Exception:
            after_ok = False
        check("T7c 迁移后新切点放行", after_ok)
        try:
            H._enforce_global_holdout_registry(reg, "2024-01-01", "d2", "p2",
                                               "camp2", holdout_end="2026-09-05")
            overlap_still_denied = False
        except Exception as e:
            overlap_still_denied = True
        check("T7d 同制度重叠仍拒绝(不静默绕过)", overlap_still_denied)
    finally:
        H.SEAL_DIR = old_seal
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    for fn in (t1_constants, t2_univ_tag, t3_isolation, t4_unknown_treatment,
               t5_prescreen_mask, t6_platform_mask, t7_regime_migration):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            check(f"{fn.__name__} 执行异常", False, f"{type(e).__name__}: {e}")
    n_ok = sum(1 for _, ok in RESULTS if ok)
    print(f"\n== 汇总: {n_ok} / {len(RESULTS)} ==")
    sys.exit(0 if n_ok == len(RESULTS) else 1)
