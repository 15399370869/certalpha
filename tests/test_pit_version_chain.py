# -*- coding: utf-8 -*-
"""PIT 版本链 + TTM 事件链专项 — 字段语义 v1 用例1-7 (合成数据, mock _load_table).

版本链用例 (stock 字段 equity_parent 承载; net_profit 口径换代后为 TTM):
用例1 前视检查: 更正公告日之前读首披值, 公告日起读修订值 (前视=违规)
用例2 更正行 eff = 自身 DeclareDate (更正公告日)
用例3 同日多版本 (首披与更正同日) → 取更正值
用例6 rp 01-01 年报错位规范化: 原生期末行缺失时规范化行生效
用例7 版本切换日边界: eff 当日生效, 前一日仍旧值; 披露日前 NaN
tie  原生期末行 vs 规范化行同键 → 原生优先 (值取原生)
TTM 用例4/5 (2026-10-07 换代): 手算窗口 ≡ 冻结公式; 更正挂公告日可复现
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import certalpha.csmar_loader as wl  # noqa: E402

# ---------------------------------------------------------------- 合成数据世界

DATES = pd.bdate_range("2013-04-01", "2014-11-30")
CODES = ["000001", "000002", "000003", "000004"]

_PRE = pd.DataFrame([
    # code, rp, Actudt  (FIN_PreDisclosure: 每 (code,rp) 恰一条首披事件)
    ("000001", "2012-12-31", "2013-04-15"),
    ("000001", "2013-03-31", "2013-04-30"),
    ("000002", "2012-12-31", "2013-04-10"),
    ("000003", "2012-12-31", "2013-04-20"),
    ("000004", "2012-12-31", "2013-04-25"),
], columns=["Stkcd", "Accper", "Actudt"])

_INS = pd.DataFrame([
    # 000001: 首披100 → 2014-10-24 更正120 (用例1/2/7)
    ("000001", "2012-12-31", 0, "2013-04-15", 100.0),
    ("000001", "2012-12-31", 1, "2014-10-24", 120.0),
    ("000001", "2013-03-31", 0, "2013-04-30", 30.0),
    # 000002: rp=2013-01-01 (=2012年报错位), 原生期末行缺失, Declare 缺
    #          → 规范化到 2012-12-31, eff=Actudt 2013-04-10 (用例6)
    ("000002", "2013-01-01", 0, None, 55.0),
    # 000003: 规范化行 77 与原生期末行 70 同键 → 原生优先 (tie)
    ("000003", "2013-01-01", 0, None, 77.0),
    ("000003", "2012-12-31", 0, "2013-04-20", 70.0),
    # 000004: 首披与更正同日 Declare → 取更正值 (用例3)
    ("000004", "2012-12-31", 0, "2013-04-25", 90.0),
    ("000004", "2012-12-31", 1, "2013-04-25", 95.0),
], columns=["Stkcd", "Accper", "IfCorrect", "DeclareDate", "B002000101"])
_INS["Typrep"] = "A"

_BASE = pd.DataFrame([
    # 000001: 首披 500 → 2013Q1 披露 510 → 2014-10-24 更正 550 (用例1/2/7)
    ("000001", "2012-12-31", 0, "2013-04-15", 500.0),
    ("000001", "2013-03-31", 0, "2013-04-30", 510.0),
    ("000001", "2012-12-31", 1, "2014-10-24", 550.0),
    # 000002: rp=2013-01-01 (01-01 年报错位), 无期末原生行, Declare 缺
    #         → 规范化到 2012-12-31, eff=Actudt=2013-04-10 (用例6)
    ("000002", "2013-01-01", 0, None, 400.0),
    # 000003: 规范化行 470 与期末原生行 450 同键 → 原生优先 (tie)
    ("000003", "2013-01-01", 0, None, 470.0),
    ("000003", "2012-12-31", 0, "2013-04-20", 450.0),
    # 000004: 首披与更正同日 (2013-04-25) → 取更正值 (用例3)
    ("000004", "2012-12-31", 0, "2013-04-25", 460.0),
    ("000004", "2012-12-31", 1, "2013-04-25", 465.0),
], columns=["Stkcd", "Accper", "IfCorrect", "DeclareDate", "A003100000"])
_BASE["Typrep"] = "A"

_CFD = pd.DataFrame(columns=["Stkcd", "Accper", "IfCorrect", "DeclareDate",
                             "C001000000", "C002006000"])
_CFD["Typrep"] = pd.Series(dtype=str)

_TABLES = {"FIN_PreDisclosure": _PRE, "FS_Comins": _INS,
           "FS_Combas": _BASE, "FS_Comscfd": _CFD}


@pytest.fixture(autouse=True)
def _mock_tables(monkeypatch):
    def fake(name):
        return _TABLES[name].copy()
    monkeypatch.setattr(wl, "_load_table", fake)


def _run():
    out, meta = wl.load_finance_panels_b(DATES, CODES)
    return out, meta


# ---------------------------------------------------------------- 断言

@pytest.mark.parametrize("version,expected", [("legacy_v1",550.), ("periods_roster_v2",510.)])
def test_case1_7_correction_not_visible_before_announcement(version,expected):
    """更正只能自公告日可见，当前口径中旧年报更正不应覆盖更新的季末余额。"""
    out, _ = wl.load_finance_panels_b(DATES, CODES, pit_version=version)
    p = out["equity_parent"]["000001"]
    assert p.loc[pd.Timestamp("2013-04-16")] == 500.0, "首披值须可见"
    assert p.loc[pd.Timestamp("2014-10-23")] == 510.0, "更正公告前读最新披露值"
    assert p.loc[pd.Timestamp("2014-10-23")] != 550.0, "更正公告前绝不前视 (用例1)"
    assert p.loc[pd.Timestamp("2014-10-24")] == expected, "旧版读取更正值，新版保留最新报告期"


def test_case7_disclosure_boundary():
    """披露日 2013-04-15 前 NaN, 当日起有值, 次期披露后读新值 (eff 含当日)。"""
    out, _ = _run()
    p = out["equity_parent"]["000001"]
    assert np.isnan(p.loc[pd.Timestamp("2013-04-12")]), "披露前必须 NaN"
    assert p.loc[pd.Timestamp("2013-04-15")] == 500.0, "披露当日生效"
    assert p.loc[pd.Timestamp("2013-05-02")] == 510.0, "次期披露后读新值"


def test_case6_jan1_rp_normalized_lands_on_disclosure():
    """01-01 年报行规范化到上年 12-31, eff=Actudt=2013-04-10。"""
    out, _ = _run()
    p = out["equity_parent"]["000002"]
    assert np.isnan(p.loc[pd.Timestamp("2013-04-09")]), "规范化后仍须披露日生效"
    assert p.loc[pd.Timestamp("2013-04-10")] == 400.0, "Actudt 当日读值 (用例6)"
    assert p.loc[pd.Timestamp("2013-06-28")] == 400.0, "前向填充保持"


def test_tie_native_period_end_beats_normalized_jan1():
    """000003 同键双行 (规范化 470 vs 原生 450) → 原生优先取 450。"""
    out, _ = _run()
    p = out["equity_parent"]["000003"]
    v = p.loc[pd.Timestamp("2013-04-22")]
    assert v == 450.0, f"同键必须原生期末行优先, 得到 {v}"
    assert (p.dropna() != 470.0).all(), "规范化行不得在原生存在时泄漏"


def test_case3_same_day_versions_take_correction():
    """000004 首披与更正同日 (2013-04-25) → asof 取更正值 465。"""
    out, _ = _run()
    p = out["equity_parent"]["000004"]
    assert p.loc[pd.Timestamp("2013-04-25")] == 465.0, "同日多版本取更正值 (用例3)"


def test_meta_pit_rule_versioned():
    _, meta = _run()
    assert "版本链" in meta["pit_rule"] and "更正行" in meta["pit_rule"]
    # restate_rows = 版本链纳入的更正行数 (Comins 000001+000004; Combas 同)
    assert meta["restate_rows_by_table"]["FS_Comins"] == 2
    assert meta["restate_rows_by_table"]["FS_Combas"] == 2
    assert "TTM" in meta.get("derived_fields", {}).get("roe", "")


@pytest.mark.parametrize("reverse", [False, True])
def test_migration_date_collision_uses_latest_report_only_for_supplements(monkeypatch, reverse):
    import certalpha.financial_date_supplements as supplements
    table = pd.DataFrame([
        ("000099", "2012-12-31", 0, None, 400.0),
        ("000099", "2013-03-31", 0, None, 450.0),
    ], columns=["Stkcd", "Accper", "IfCorrect", "DeclareDate", "A003100000"])
    table['Typrep'] = 'A'
    if reverse:
        table = table.iloc[::-1].copy()

    def fake_table(name):
        return table.copy() if name == 'FS_Combas' else _TABLES[name].copy()

    def fake_supplement(name, frame, disclosures):
        frame = frame.copy()
        frame['_first_disclosure_supplement'] = pd.NaT
        if name == 'FS_Combas':
            frame['_first_disclosure_supplement'] = pd.Timestamp('2013-06-03')
        return frame

    monkeypatch.setattr(wl, '_load_table', fake_table)
    monkeypatch.setattr(supplements, 'apply_date_supplements', fake_supplement)
    panels, _ = wl.load_finance_panels_b(pd.to_datetime(['2013-05-31', '2013-06-03']), ['000099'])
    values = panels['equity_parent']['000099']
    assert np.isnan(values.iloc[0])
    assert values.iloc[1] == 450.0


def test_no_lookahead_in_stock_field():
    """资产字段 (stock): 2013-04-15 前 NaN — 首披 Actudt 前不可见。"""
    out, _ = _run()
    p = out["equity_parent"]["000001"]
    assert np.isnan(p.loc[pd.Timestamp("2013-04-12")])
    assert p.loc[pd.Timestamp("2013-04-15")] == 500.0


# ---------------------------------------------------------------- TTM 事件链


def _mk_ytd_events(rows):
    """rows: [(eff, rp, ytd)] → long 表 [code, eff, rp, value]。"""
    df = pd.DataFrame(rows, columns=["eff", "rp", "value"])
    df["code"] = "000001"
    df["eff"] = pd.to_datetime(df["eff"])
    df["rp"] = pd.to_datetime(df["rp"])
    return df


def _reference_ttm_at_events(long):
    """独立参照: 每事件时点用冻结公式 ttm_from_ytd(state) 全量算 TTM(latest)。"""
    from certalpha.field_semantics import ttm_from_ytd
    g = long.sort_values("eff", kind="mergesort")
    state, out = {}, []
    for _, row in g.iterrows():
        state[pd.Timestamp(row["rp"])] = float(row["value"])
        latest = max(state)
        v = float(ttm_from_ytd(pd.Series(state, dtype="float64")
                               .sort_index()).get(latest, np.nan))
        out.append(v)
    return np.array(out)


def test_case4_5_event_ttm_matches_frozen_formula():
    """用例4/5 装载层: 手算窗口 TTM ≡ 冻结公式 ttm_from_ytd (正常+断季+更正)。"""
    rows = []
    # 2020Q1..2023Q4 完整 16 季, YTD 新财年重置; 每季 eff=披露日 (次季+45d)
    rps = pd.DatetimeIndex([
        pd.Timestamp(f"{y}-{'03-31' if q == 1 else '06-30' if q == 2 else '09-30' if q == 3 else '12-31'}")
        for y in range(2020, 2024) for q in (1, 2, 3, 4)])
    ytd = 0.0
    for i, rp in enumerate(rps):
        if rp.month == 3:
            ytd = 0.0                       # 新财年 Q1: YTD 重置
        ytd += 25.0 + (i % 5) * 3
        rows.append((rp + pd.Timedelta(days=45), rp, ytd))
    # 断季: 删掉 2022Q2 (单季不可差分 → TTM NaN 段)
    rows = [r for r in rows if not (r[1] == pd.Timestamp("2022-06-30"))]
    # 更正: 2023-06-15 更正 2021Q4 YTD (窗口外更正, 读数不应变)
    rows.append((pd.Timestamp("2023-06-15"), pd.Timestamp("2021-12-31"), 999.0))
    long = _mk_ytd_events(rows)

    # 最终态对拍: 面板日 ≥ 最后事件 eff (2023Q4 披露 2024-02-14)
    got = wl._asof_flow_ttm(long, pd.DatetimeIndex([pd.Timestamp("2024-03-04")]),
                            ["000001"]).iloc[0, 0]
    from certalpha.field_semantics import ttm_from_ytd
    st = {pd.Timestamp(r["rp"]): float(r["value"])
          for _, r in long.sort_values("eff").iterrows()}
    latest = max(st)
    ref = float(ttm_from_ytd(pd.Series(st, dtype="float64").sort_index())
                .get(latest, np.nan))
    _e0 = 0.0 if (np.isnan(got) and np.isnan(ref)) else abs(got - ref)
    assert _e0 <= 1e-6 * max(1.0, abs(ref)), f"最终 TTM 手算={got} 冻结公式={ref}"

    # 全事件逐步对拍 (更正点前后均覆盖); dates 须按 eff 递增 (asof 前提)
    got_ev = wl._asof_flow_ttm(long, pd.DatetimeIndex(sorted(long["eff"])),
                               ["000001"])
    # 逐事件参照: 面板按 eff 日期取值 ≡ 事件时点值 (eff 各不相同)
    ref_ev = _reference_ttm_at_events(long)
    panel_vals = got_ev["000001"].to_numpy(dtype="float64")
    for i, (gv, rv) in enumerate(zip(panel_vals, ref_ev)):
        if np.isnan(gv) and np.isnan(rv):
            continue
        assert abs(gv - rv) < 1e-6 * max(1.0, abs(rv)), (
            f"事件{i} 手算={gv} 全量参照={rv}")


def test_case5_correction_moves_ttm_at_announcement():
    """用例5: 更正公告日前 TTM 读旧值, 公告日起读修订后 TTM (可复现)。"""
    rows = []
    rps = pd.DatetimeIndex([pd.Timestamp(s) for s in
                            ["2022-03-31", "2022-06-30", "2022-09-30", "2022-12-31",
                             "2023-03-31"]])
    ytd = 0.0
    for rp in rps:
        if rp.year == 2023:
            ytd = 0.0                       # 新财年 Q1 重置
        ytd += 100.0
        rows.append((rp + pd.Timedelta(days=45), rp, ytd))
    # 单季: 22Q1..Q4 各 100, 23Q1=100 → 更正前 TTM(23Q1)=100*4=400
    # 更正 23Q1 YTD 100→150 (端点更正): single(23Q1)=150 → TTM=450
    rows.append((pd.Timestamp("2023-07-01"), pd.Timestamp("2023-03-31"), 150.0))
    long = _mk_ytd_events(rows)
    dates = pd.DatetimeIndex([pd.Timestamp("2023-06-30"), pd.Timestamp("2023-07-01")])
    p = wl._asof_flow_ttm(long, dates, ["000001"])["000001"].to_numpy(dtype="float64")
    assert abs(p[0] - 400.0) < 1e-6, f"更正前 TTM 应=400, 得 {p[0]}"
    assert abs(p[1] - 450.0) < 1e-6, f"更正后 TTM 应=450, 得 {p[1]}"
    ref_from = _reference_ttm_at_events(long)
    _err = abs(p[1] - ref_from[-1]) - 1e-6 * max(1.0, abs(ref_from[-1]))
    assert _err <= 0, f"更正后 TTM 手算={p[1]} 冻结参照={ref_from[-1]}"


if __name__ == "__main__":
    class _Counter:
        def __init__(self):
            self.passed = self.total = 0

        def pytest_runtest_logreport(self, report):
            if report.when == "call":
                self.total += 1
                self.passed += int(report.passed)

    _c = _Counter()
    _r = pytest.main([__file__, "-q", "--no-header", "-p", "no:cacheprovider"],
                     plugins=[_c])
    print('{"passed": %d, "total": %d, "status": "%s"}'
          % (_c.passed, _c.total, "pass" if _r == 0 else "fail"))
    sys.exit(_r)


def test_roa_matches_reports_and_uses_disclosed_versions(monkeypatch):
    from certalpha.factor_contract import CSMAR_DERIVED_FIELDS, CSMAR_FINANCE_FIELDS
    from certalpha.orchestrator import compile_expression
    from certalpha.pit_data import field_contracts
    from certalpha.spec import FactorSpec

    stock = "000001"
    dates = pd.date_range("2024-10-30", "2025-04-30")
    columns = ["Accper", "IfCorrect", "DeclareDate"]
    profits = pd.DataFrame([
        ("2023-09-30", 0, "2023-10-30", 45.0),
        ("2023-12-31", 0, "2024-04-29", 75.0),
        ("2024-03-31", 0, "2024-04-29", 10.0),
        ("2024-06-30", 0, "2024-08-30", 30.0),
        ("2024-09-30", 0, "2024-10-31", 60.0),
        ("2024-12-31", 0, "2025-03-28", 100.0),
        ("2024-12-31", 1, "2025-04-04", 125.0),
        ("2025-03-31", 0, "2025-04-29", 25.0),
    ], columns=columns + ["B002000000"])
    profits["B002000101"] = profits["B002000000"] / 10
    assets = pd.DataFrame([
        ("2023-09-30", 0, "2023-10-30", 150.0),
        ("2023-12-31", 0, "2024-04-29", 100.0),
        ("2024-09-30", 0, "2024-10-31", 210.0),
        ("2024-12-31", 0, "2025-04-01", 300.0),
        ("2023-12-31", 1, "2025-04-03", 200.0),
        ("2025-03-31", 0, "2025-04-28", 400.0),
        ("2024-03-31", 0, "2025-04-30", 0.0),
    ], columns=columns + ["A001000000"])
    assets["A003100000"] = assets["A001000000"] * 0.6
    for frame in (profits, assets):
        frame["Stkcd"] = stock
        frame["Typrep"] = "A"
    tables = dict(_TABLES, FIN_PreDisclosure=_PRE.iloc[:0], FS_Comins=profits, FS_Combas=assets)
    monkeypatch.setattr(wl, "_load_table", lambda name: tables[name].copy())

    out, meta = wl.load_finance_panels_b(dates, [stock])
    assert set(out) == CSMAR_FINANCE_FIELDS | CSMAR_DERIVED_FIELDS
    assert set(meta["fields"]) == set(out)
    assert "B002000000" in meta["derived_fields"]["roa"]
    contract = field_contracts()["roa"]
    assert contract["available_at"] == "announcement_date_end"
    roa = out["roa"][stock]
    assert np.isnan(roa.loc["2024-10-30"])
    assert roa.loc["2024-10-31"] == pytest.approx(90 / 180)
    assert roa.loc["2025-03-27"] == pytest.approx(90 / 180)
    assert roa.loc["2025-03-28":"2025-03-31"].isna().all()
    assert roa.loc["2025-04-01"] == pytest.approx(100 / 200)
    assert roa.loc["2025-04-02"] == pytest.approx(100 / 200)
    assert roa.loc["2025-04-03"] == pytest.approx(100 / 250)
    assert roa.loc["2025-04-04"] == pytest.approx(125 / 250)
    assert roa.loc["2025-04-28"] == pytest.approx(125 / 250)
    assert roa.loc["2025-04-29":"2025-04-30"].isna().all()
    assert out["net_profit"].at[pd.Timestamp("2025-04-04"), stock] == pytest.approx(12.5)

    prices = {f: pd.DataFrame(1.0, index=dates, columns=[stock])
              for f in ("open", "high", "low", "close", "volume", "amount")}
    panel = pd.concat({**prices, **out}, axis=1)
    spec = FactorSpec(factor_id="roa", hypothesis="h", economic_rationale="r",
                      expression="rank(roa)")
    ranked = compile_expression(spec, panel)(panel)[stock]
    assert ranked.notna().equals(roa.notna())

    prefix = dates[dates <= "2025-04-02"]
    shortened, _ = wl.load_finance_panels_b(prefix, [stock])
    pd.testing.assert_frame_equal(shortened["roa"], out["roa"].loc[prefix])

    tables["FS_Comins"] = profits.drop(columns="B002000000")
    missing, _ = wl.load_finance_panels_b(prefix, [stock])
    assert missing["roa"][stock].isna().all()
