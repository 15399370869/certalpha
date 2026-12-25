# -*- coding: utf-8 -*-
"""C1 执行核心验收 — 纯合成数据 (协议 §10 闸门: G1/G2/G4/G6/G7).

G1 纯度/字节节: 同输入两次+两个独立进程 → to_bytes 逐字节一致
G2 fail-closed: 重复键/缺列/NaN/单位/日期乱序/费率空洞/缺状态缺流动性/负量/枚举外 → 稳定错误码
G4 方向费用: 买=卖镜像佣金; 印花税仅卖; 断日 2023-08-27→10bps / 08-28→5bps 无 off-by-one; 最低佣金边界; P0金标(10/5bps手算表+佣金不被min掩盖)
G6 状态机: 停牌/一字涨停/一字跌停/次新/ST/参与率部分成交/horizon 遗留到期 + 守恒
G7 账务: 手算小样本逐分对账; 现金恒等 rounding=0; 分红/拆股; 无负现金/无负持仓/权重≤100%

纪律: 零生产数据、零文件写、禁 star-import、禁 monkeypatch (M5b)。
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from certalpha import execution_schema as s                      # noqa: E402
from certalpha.execution_core import build_targets, run_day      # noqa: E402
from certalpha.execution_rates import (                          # noqa: E402
    RateCalendar, RateInterval, commission_cents, default_stamp_calendar,
)

CAL = default_stamp_calendar()


def _rec(cls, **kw):
    return cls.from_record(kw)


def _policy(**over):
    return _rec(s.ExecutionPolicy, **{**s.DEFAULT_POLICY_VALUES, **over})


P_FULL = _policy(top_percentile=1.0)
P_FEE = _policy(top_percentile=1.0, slippage_bps=0.0, impact_k=0.0)   # 零滑点零冲击=费用口径


def _bar(d, inst, o, h, l, c, vol, limit_up=None, limit_down=None):
    return _rec(s.MarketBar, date=d, instrument=inst, open=o, high=h, low=l, close=c,
                volume=vol, amount=round(c * vol, 2),
                **({"limit_up": limit_up} if limit_up else {}),
                **({"limit_down": limit_down} if limit_down else {}))


def _state(d, inst, listing=date(2020, 1, 1), st=False, suspended=False):
    return _rec(s.InstrumentState, date=d, instrument=inst, listed=True, st=st,
                suspended=suspended, board="MAIN", lot_size=100, currency="CNY",
                listing_date=listing)


def _liq(sd, inst, adv=1e8, sigma=0.02, hist=100):
    return s.LiquiditySnapshot(instrument=inst, asof_date=sd, adv20_cny=adv,
                               sigma20=sigma, history_days=hist)


def _sig(sd, inst, score):
    return _rec(s.SignalRow, date=sd, instrument=inst, score=score,
                model_id="m", fold_id="f1", prediction_hash=f"ph-{inst}")


def scenario_smoke():
    """G7 手算样本: 10万元, 两票等权, 现金封顶 → 逐分预期 (独立手算见断言)。"""
    d1, d2 = date(2023, 8, 4), date(2023, 8, 7)
    return dict(
        signal_date=d1, exec_date=d2,
        signals=[_sig(d1, "A", 0.9), _sig(d1, "B", 0.1)],
        prior=_rec(s.PortfolioState, asof_date=d1, cash_cents=10_000_000,
                   positions={}, cost_basis_cents={}),
        bars_signal={"A": _bar(d1, "A", 10.0, 10.2, 9.9, 10.0, 1000),
                     "B": _bar(d1, "B", 20.0, 20.2, 19.9, 20.0, 1000)},
        bars_exec={"A": _bar(d2, "A", 10.0, 10.1, 9.9, 10.05, 1_000_000),
                   "B": _bar(d2, "B", 20.0, 20.1, 19.9, 20.05, 1_000_000)},
        states_exec={"A": _state(d2, "A"), "B": _state(d2, "B")},
        liquidity={"A": _liq(d1, "A"), "B": _liq(d1, "B")},
        prior_orders=(), actions=(), policy=P_FULL, calendar=CAL,
    )


def _run(kw):
    return run_day(**kw)


# --------------------------------------------------------------------------- #
# G1 纯度
# --------------------------------------------------------------------------- #
def test_g1_bytes_repeat():
    kw = scenario_smoke()
    b1 = _run(kw).to_bytes()
    b2 = _run(scenario_smoke()).to_bytes()
    assert b1 == b2, "G1: 同输入两次 to_bytes 不一致"
    return "G1-1 in-process bytes equal"


def test_g1_multiprocess():
    me = str(Path(__file__).resolve())
    outs = []
    for _ in range(2):
        p = subprocess.run([sys.executable, me, "--g1-child"],
                           capture_output=True, timeout=120)
        assert p.returncode == 0, f"G1 child rc={p.returncode}: {p.stderr[-400:]}"
        outs.append(p.stdout.strip())
    local = _run(scenario_smoke()).to_bytes().hex().encode()
    assert outs[0] == outs[1] == local, "G1: 多进程/本地字节节不一致"
    return "G1-2 two processes == local"


# --------------------------------------------------------------------------- #
# G2 fail-closed
# --------------------------------------------------------------------------- #
def _expect(fn, code):
    try:
        fn()
    except s.ExecutionInputError as e:
        assert e.code == code, f"期望 {code}, 得 {e.code}: {e}"
        return
    raise AssertionError(f"未抛 {code}")


def test_g2_dup_key():
    d1 = date(2023, 8, 4)
    _expect(lambda: build_targets([_sig(d1, "A", 1.0), _sig(d1, "A", 0.5)], P_FULL),
            s.ErrorCode.E001_DUP_KEY)
    return "G2-1 dup signal key E001"


def test_g2_missing_column():
    _expect(lambda: _rec(s.MarketBar, date=date(2023, 8, 4), instrument="A",
                         open=10.0, high=10.1, low=9.9, volume=100, amount=990.0),
            s.ErrorCode.E002_MISSING_FIELD)
    return "G2-2 missing close column E002"


def test_g2_nan_score():
    _expect(lambda: _rec(s.SignalRow, date=date(2023, 8, 4), instrument="A",
                         score=float("nan"), model_id="m", fold_id="f",
                         prediction_hash="h"),
            s.ErrorCode.E003_NON_FINITE)
    return "G2-3 NaN score E003"


def test_g2_amount_unit():
    # amount 未乘价格 (≈volume 数量级) → 单位错
    try:
        _rec(s.MarketBar, date=date(2023, 8, 4), instrument="A", open=10.0,
             high=10.1, low=9.9, close=10.0, volume=1000, amount=1000.0)
        raise AssertionError("未抛 E004 (amount 漏乘价格)")
    except s.ExecutionInputError as e:
        assert e.code == s.ErrorCode.E004_UNIT, e.code
    return "G2-4 amount unit E004"


def test_g2_research_vwap_inside_range_only():
    bar = dict(date=date(2020, 9, 10), instrument="X", open=14.0, high=14.9, low=10.86,
               close=10.93, volume=90714044, amount=1194498998.1)
    checks = {}
    for amount, collector in [(bar["amount"], None), (1000, checks), (1500000000, checks)]:
        try:
            s.MarketBar.from_record(dict(bar, amount=amount), research_amount_checks=collector)
        except s.ExecutionInputError as e:
            assert e.code == s.ErrorCode.E004_UNIT
        else:
            raise AssertionError("unexpected amount acceptance")
    assert checks == {}
    for _ in range(2):
        s.MarketBar.from_record(bar, research_amount_checks=checks)
    assert len(checks) == 1
    checked = checks[bar["date"], "X"]
    assert checked["amount_cents"] == 119449899810
    assert 13.16 < checked["vwap"] < 13.17


def test_g2_date_order():
    d1, d2 = date(2023, 8, 4), date(2023, 8, 7)
    kw = scenario_smoke()
    kw["exec_date"] = kw["signal_date"]          # sd >= ed
    _expect(lambda: _run(kw), s.ErrorCode.E005_DATE_ORDER)
    kw2 = scenario_smoke()
    kw2["signals"] = [_sig(date(2023, 8, 3), "A", 0.9)]   # 信号日 != signal_date
    _expect(lambda: _run(kw2), s.ErrorCode.E005_DATE_ORDER)
    return "G2-5 date order E005 x2"


def test_g2_rate_gap():
    try:
        CAL.rate_bps("1989-12-31", "sell")
        raise AssertionError("未抛 E009")
    except s.ExecutionInputError as e:
        assert e.code == s.ErrorCode.E009_RATE_GAP, e.code
    return "G2-6 rate gap E009"


def test_g2_missing_state_and_liquidity():
    kw = scenario_smoke()
    kw["states_exec"] = {"A": kw["states_exec"]["A"]}     # B 状态缺失
    _expect(lambda: _run(kw), s.ErrorCode.E016_MISSING_KEY)
    kw2 = scenario_smoke()
    kw2["liquidity"] = {"A": kw2["liquidity"]["A"]}       # B 流动性缺失 (可成交)
    _expect(lambda: _run(kw2), s.ErrorCode.E016_MISSING_KEY)
    return "G2-7 missing state/liquidity E016 x2"


def test_g2_negative_volume_and_bad_enum():
    try:
        _bar(date(2023, 8, 4), "A", 10.0, 10.1, 9.9, 10.0, -100)
        raise AssertionError("未抛 E007")
    except s.ExecutionInputError as e:
        assert e.code == s.ErrorCode.E007_NEG_VOLUME, e.code
    try:
        _state(date(2023, 8, 4), "A")
        _rec(s.InstrumentState, date=date(2023, 8, 4), instrument="A", listed=True,
             st=False, suspended=False, board="BOND", lot_size=100, currency="CNY",
             listing_date=date(2020, 1, 1))
        raise AssertionError("未抛 E008")
    except s.ExecutionInputError as e:
        assert e.code == s.ErrorCode.E008_UNKNOWN_STATE, e.code
    return "G2-8 negative volume E007 + bad enum E008"


def test_g2_order_conservation():
    try:
        s.Order(order_id="x", signal_date=date(2023, 8, 4), exec_date=date(2023, 8, 5),
                instrument="A", side=s.Side.BUY, delta_w=0.1, ref_price_cents=1000,
                intent_qty=100, fill_qty=30, cancelled_qty=0, outstanding_qty=0,
                status=s.OrderStatus.PARTIAL, reason=s.LedgerReason.NONE)
        raise AssertionError("未抛 E011")
    except s.ExecutionInputError as e:
        assert e.code == s.ErrorCode.E011_CONSERVATION, e.code
    return "G2-9 conservation E011 at construction"


# --------------------------------------------------------------------------- #
# G4 方向费用
# --------------------------------------------------------------------------- #
def test_g4_mirror_buy_sell_commission():
    """同名义买/卖: 佣金相等; 印花税仅卖。买侧: 现金1010元 → 100股@10元; 卖侧: 持100股清仓。"""
    d1, d2 = date(2023, 8, 4), date(2023, 8, 7)
    buy_kw = dict(
        signal_date=d1, exec_date=d2, signals=[_sig(d1, "X", 1.0)],
        prior=_rec(s.PortfolioState, asof_date=d1, cash_cents=101_000,
                   positions={}, cost_basis_cents={}),
        bars_signal={"X": _bar(d1, "X", 10.0, 10.1, 9.9, 10.0, 1000)},
        bars_exec={"X": _bar(d2, "X", 10.0, 10.1, 9.9, 10.0, 1_000_000)},
        states_exec={"X": _state(d2, "X")}, liquidity={"X": _liq(d1, "X")},
        prior_orders=(), actions=(), policy=P_FEE, calendar=CAL,
    )
    rb = _run(buy_kw)
    # 手算: equity=101000c, w=1 → intent_value=101000 → qty=floor(101000/1000)=101 → 地板100股
    # cost=100*1000 + max(round(100000*2.5bp)=250, min500)=100500 <=101000 ✓ 全成
    assert rb.orders[0].intent_qty == 100 and rb.orders[0].status is s.OrderStatus.FILLED
    buy_fee = rb.fees[0]
    assert buy_fee.notional_cents == 100_000
    assert buy_fee.commission_cents == 500, buy_fee.commission_cents   # min 5元
    assert buy_fee.stamp_tax_cents == 0

    sell_kw = dict(buy_kw)
    sell_kw["signals"] = [_sig(d1, "X", 0.0)] if False else [_sig(d1, "X", 1.0)]
    sell_kw["prior"] = _rec(s.PortfolioState, asof_date=d1, cash_cents=0,
                            positions={"X": 100}, cost_basis_cents={"X": 90_000})
    # 权益 = 0 + 100*1000 = 100000; 目标=0 需 target weight 0 → N=1 pct=1 → w=1.0 非0!
    # 改走 full_exit 路径不可行 → 用两票宇宙使 X 不入目标: 加一票更高分
    sell_kw["signals"] = [_sig(d1, "Y", 1.0), _sig(d1, "X", 0.5)]     # pct=1.0 → k=2, w=0.5 each
    # w_X=0.5 > pos_w(100000/100000=1.0)?? equity=100000 全在X → pre_w=1.0, d_w=-0.5 → 非清仓减仓
    # 非清仓卖: qty=min(floor(50000/1000)=50→0手, floor(100)=100)=0 → 无单。换: 持100股+现金使 pre_w<1
    sell_kw["prior"] = _rec(s.PortfolioState, asof_date=d1, cash_cents=100_000,
                            positions={"X": 100}, cost_basis_cents={"X": 90_000})
    sell_kw["bars_signal"] = {"X": _bar(d1, "X", 10.0, 10.1, 9.9, 10.0, 1000),
                              "Y": _bar(d1, "Y", 5.0, 5.1, 4.9, 5.0, 1000)}
    sell_kw["bars_exec"] = {"X": _bar(d2, "X", 10.0, 10.1, 9.9, 10.0, 1_000_000),
                            "Y": _bar(d2, "Y", 5.0, 5.1, 4.9, 5.0, 1_000_000)}
    sell_kw["states_exec"] = {"X": _state(d2, "X"), "Y": _state(d2, "Y")}
    sell_kw["liquidity"] = {"X": _liq(d1, "X"), "Y": _liq(d1, "Y")}
    rs = _run(sell_kw)
    # equity = 100000 + 100*1000 = 200000; w=0.5 each; X pre_w=0.5 → d_w=0 → 无卖!
    # → 需要 d_w<0: 让 w=0.4 不可能(1/k)。改用 pct 1票宇宙+清仓: w=1.0 → d_w=1-pos_w
    # 简化: 两票宇宙 X pre=0.5/w=0.5 → 0; 只卖路径改为 w_X=0 (X 不入目标) → pct 需 k=1 且 Y 胜出
    sell_kw["policy"] = _policy(top_percentile=0.4, slippage_bps=0.0, impact_k=0.0)   # N=2 → k=1 → 只 Y (零滑点零冲击=费用口径)
    sell_kw["signals"] = [_sig(d1, "Y", 1.0), _sig(d1, "X", 0.5)]
    rs = _run(sell_kw)
    sell_orders = [o for o in rs.orders if o.instrument == "X"]
    assert sell_orders, "X 应生成清仓卖单 (target 不含 X, w=0 → full_exit)"
    so = sell_orders[0]
    assert so.intent_qty == 100 and so.status is s.OrderStatus.FILLED, so
    sf = [f for f in rs.fills if f.instrument == "X"][0]
    assert sf.fill_price_cents == 1000
    sell_fee = [f for f in rs.fees if f.instrument == "X"][0]
    assert sell_fee.notional_cents == 100_000
    assert sell_fee.commission_cents == buy_fee.commission_cents == 500, "镜像佣金不等"
    assert sell_fee.stamp_tax_cents == 100, sell_fee.stamp_tax_cents  # 2023-08-27 前 10bps (P0修正)
    return "G4-1 mirror commission 500==500, stamp sell-only 100 (10bps)"


def test_g4_stamp_boundary_day():
    """断日无 off-by-one: 08-27 卖=10bps, 08-28 卖=5bps, 买两侧均 0。"""
    assert CAL.stamp_tax_cents(100_000, "2023-08-27") == 100
    assert CAL.stamp_tax_cents(100_000, "2023-08-28") == 50
    # 集成: 两日各跑一笔清仓卖
    for day, expect_stamp in ((date(2023, 8, 27), 100), (date(2023, 8, 28), 50)):
        sd = day - timedelta(days=1)
        kw = dict(
            signal_date=sd, exec_date=day,
            signals=[_sig(sd, "Y", 1.0), _sig(sd, "X", 0.5)],
            prior=_rec(s.PortfolioState, asof_date=sd, cash_cents=100_000,
                       positions={"X": 100}, cost_basis_cents={"X": 90_000}),
            bars_signal={"X": _bar(sd, "X", 10.0, 10.1, 9.9, 10.0, 1000),
                         "Y": _bar(sd, "Y", 5.0, 5.1, 4.9, 5.0, 1000)},
            bars_exec={"X": _bar(day, "X", 10.0, 10.1, 9.9, 10.0, 1_000_000),
                       "Y": _bar(day, "Y", 5.0, 5.1, 4.9, 5.0, 1_000_000)},
            states_exec={"X": _state(day, "X"), "Y": _state(day, "Y")},
            liquidity={"X": _liq(sd, "X"), "Y": _liq(sd, "Y")},
            prior_orders=(), actions=(),
            policy=_policy(top_percentile=0.4, slippage_bps=0.0, impact_k=0.0),
            calendar=CAL,
        )
        r = _run(kw)
        sf = [f for f in r.fees if f.instrument == "X"][0]
        assert sf.stamp_tax_cents == expect_stamp, (day, sf.stamp_tax_cents)
        # 同日买侧 (Y 入目标买入) 印花税=0
        yf = [f for f in r.fees if f.instrument == "Y"]
        if yf:
            assert yf[0].stamp_tax_cents == 0
    return "G4-2 stamp boundary 08-27=100 / 08-28=50 (buy=0)"


def test_g4_min_commission_boundary():
    """最低佣金: 名义15000元 → 算得375 < 500 → 收500; 名义21000元 → 525 > 500 → 收525。"""
    assert commission_cents(1_500_000, 2.5, 500) == 500
    assert commission_cents(2_100_000, 2.5, 500) == 525
    assert commission_cents(0, 2.5, 500) == 0          # 零成交不计提
    # 集成: 清仓卖 2100 股@10 → 名义 2_100_000 → 525
    sd, day = date(2023, 8, 4), date(2023, 8, 7)
    kw = dict(
        signal_date=sd, exec_date=day,
        signals=[_sig(sd, "Y", 1.0), _sig(sd, "X", 0.5)],
        prior=_rec(s.PortfolioState, asof_date=sd, cash_cents=0,
                   positions={"X": 2100}, cost_basis_cents={"X": 1_800_000}),
        bars_signal={"X": _bar(sd, "X", 10.0, 10.1, 9.9, 10.0, 1000),
                     "Y": _bar(sd, "Y", 5.0, 5.1, 4.9, 5.0, 1000)},
        bars_exec={"X": _bar(day, "X", 10.0, 10.1, 9.9, 10.0, 1_000_000),
                   "Y": _bar(day, "Y", 5.0, 5.1, 4.9, 5.0, 1_000_000)},
        states_exec={"X": _state(day, "X"), "Y": _state(day, "Y")},
        liquidity={"X": _liq(sd, "X"), "Y": _liq(sd, "Y")},
        prior_orders=(), actions=(),
        policy=_policy(top_percentile=0.4, slippage_bps=0.0, impact_k=0.0),
        calendar=CAL,
    )
    r = _run(kw)
    xf = [f for f in r.fees if f.instrument == "X"][0]
    assert xf.commission_cents == 525, xf.commission_cents
    return "G4-3 min commission boundary 500/525 (zero-fill=0)"


def test_g4_fee_golden_units():
    """P0 单位金标: 印花税 10/5bps 手算表逐分一致; 佣金纯 bps 不被最低佣金掩盖; half-up; 负税率 fail-closed。

    换算锚点: 1 bps = 0.01%; 千分之一 = 0.1% = 10bps; 万分之五 = 0.05% = 5bps (规格§7.2)。
    未覆盖日期拒绝由 G2-6 (E009) 覆盖; 买=0 由 G4-1 覆盖。
    """
    # 印花税手算表 (卖出名义 分 → 期望印花税 分)
    for notional, before, after in (
        (100_000, 100, 50),           # 1,000 CNY   → 1.00 / 0.50 CNY
        (1_000_000, 1_000, 500),      # 10,000 CNY  → 10.00 / 5.00 CNY
        (10_000_000, 10_000, 5_000),  # 100,000 CNY → 100.00 / 50.00 CNY
    ):
        assert CAL.stamp_tax_cents(notional, "2023-08-27") == before, (notional, "before")
        assert CAL.stamp_tax_cents(notional, "2023-08-28") == after, (notional, "after")
    # bps ↔ decimal 换算锚点 + 买入恒 0
    assert CAL.rate_bps("2023-08-27", "sell") == 10.0 and 10.0 / 1e4 == 0.001
    assert CAL.rate_bps("2023-08-28", "sell") == 5.0 and 5.0 / 1e4 == 0.0005
    assert CAL.rate_bps("2023-08-27", "buy") == 0.0
    # half-up 到分: 10bps × 1,500 分 = 1.5 → 2
    assert CAL.stamp_tax_cents(1_500, "2023-08-27") == 2
    # 佣金: 100,000 CNY × 2.5bps = 25.00 CNY (远高于 min 5 CNY, 公式不被掩盖)
    assert commission_cents(10_000_000, 2.5, 500) == 2_500
    # 佣金 half-up: 6,000 分 × 2.5bps = 1.5 → 2 (min=0 使公式可见)
    assert commission_cents(6_000, 2.5, 0) == 2
    # 负费率/负名义 fail-closed (E010)
    try:
        commission_cents(100_000, -2.5, 500)
        raise AssertionError("负佣金率未拒绝")
    except s.ExecutionInputError as e:
        assert e.code == s.ErrorCode.E010_NEG_FEE, e.code
    try:
        CAL.stamp_tax_cents(-1, "2023-08-27")
        raise AssertionError("负印花税名义未拒绝")
    except s.ExecutionInputError as e:
        assert e.code == s.ErrorCode.E010_NEG_FEE, e.code
    try:
        RateCalendar((RateInterval(start=date(2023, 1, 1), end=None,
                                   rate_bps=-1.0, src="neg"),))
        raise AssertionError("负税率区间未拒绝")
    except s.ExecutionInputError as e:
        assert e.code == s.ErrorCode.E010_NEG_FEE, e.code
    return "G4-4 fee golden 10/5bps table + commission 2500 above min + half-up + E010"


# --------------------------------------------------------------------------- #
# G6 状态机
# --------------------------------------------------------------------------- #
def _base_day(policy=None, suspended=False, listing=date(2020, 1, 1), st=False,
              bar=True, vol=1_000_000, exec_bar=None):
    sd, day = date(2023, 8, 4), date(2023, 8, 7)
    bars_exec = {}
    if bar:
        bars_exec["A"] = exec_bar if exec_bar else _bar(day, "A", 10.0, 10.1, 9.9, 10.0, vol)
    return dict(
        signal_date=sd, exec_date=day, signals=[_sig(sd, "A", 1.0)],
        prior=_rec(s.PortfolioState, asof_date=sd, cash_cents=10_000_000,
                   positions={"A": 300}, cost_basis_cents={"A": 270_000}),
        bars_signal={"A": _bar(sd, "A", 10.0, 10.1, 9.9, 10.0, 1000)},
        bars_exec=bars_exec,
        states_exec={"A": _state(day, "A", listing=listing, st=st, suspended=suspended)},
        liquidity={"A": _liq(sd, "A")},
        prior_orders=(), actions=(),
        policy=policy or P_FEE, calendar=CAL,
    )


def test_g6_suspended():
    """停牌: 买+卖均阻塞, 持仓原样, 零成交结转; 无 bar 行同口径。"""
    kw = _base_day(suspended=True)
    kw["signals"] = [_sig(date(2023, 8, 4), "Y", 1.0)] if False else kw["signals"]
    r = _run(kw)
    # A: pre_w = 300*1000/(10_000_000+300_000)=0.0291, w=1.0 → d_w>0 → 买
    o = [x for x in r.orders if x.instrument == "A"][0]
    assert o.status is s.OrderStatus.OUTSTANDING
    assert o.reason is s.LedgerReason.SUSPENDED
    assert o.fill_qty == 0 and o.outstanding_qty == o.intent_qty
    assert r.positions_end.get("A") == 300, "停牌持仓须原样"
    assert r.fills == () and r.fees == ()
    assert r.cash_row.end_cents == 10_000_000
    # 无 bar 行 (bar=False) → 同为 SUSPENDED 阻塞
    kw2 = _base_day(bar=False)
    r2 = _run(kw2)
    o2 = [x for x in r2.orders if x.instrument == "A"][0]
    assert o2.reason is s.LedgerReason.SUSPENDED and o2.fill_qty == 0
    return "G6-1 suspended + missing-bar row → SUSPENDED carry"


def test_g6_one_word_boards():
    """一字涨停: 买拒卖放行; 一字跌停: 卖拒买放行。"""
    up = _bar(date(2023, 8, 7), "A", 10.0, 10.0, 10.0, 10.0, 1_000_000, limit_up=10.0)
    kw = _base_day(exec_bar=up)
    r = _run(kw)   # 买方向 (w=1 > pre_w) → 拒
    ob = [x for x in r.orders if x.side is s.Side.BUY][0]
    assert ob.reason is s.LedgerReason.LIMIT_UP and ob.fill_qty == 0
    assert ob.status is s.OrderStatus.OUTSTANDING
    # 卖方向 (w=0 → full_exit): target 不含 A
    kw_s = _base_day(exec_bar=up)
    kw_s["signals"] = [_sig(date(2023, 8, 4), "B", 1.0)]
    kw_s["bars_signal"]["B"] = _bar(date(2023, 8, 4), "B", 5.0, 5.1, 4.9, 5.0, 1000)
    kw_s["bars_exec"]["B"] = _bar(date(2023, 8, 7), "B", 5.0, 5.1, 4.9, 5.0, 1_000_000)
    kw_s["states_exec"]["B"] = _state(date(2023, 8, 7), "B")
    kw_s["liquidity"]["B"] = _liq(date(2023, 8, 4), "B")
    rs = _run(kw_s)
    sa = [x for x in rs.orders if x.instrument == "A" and x.side is s.Side.SELL]
    assert sa and sa[0].status is s.OrderStatus.FILLED, "涨停卖须放行"
    # 跌停: bar 全等 limit_down
    dn = _bar(date(2023, 8, 7), "A", 10.0, 10.0, 10.0, 10.0, 1_000_000, limit_down=10.0)
    kw_d = _base_day(exec_bar=dn)
    kw_d["signals"] = [_sig(date(2023, 8, 4), "B", 1.0)]
    kw_d["bars_signal"]["B"] = _bar(date(2023, 8, 4), "B", 5.0, 5.1, 4.9, 5.0, 1000)
    kw_d["bars_exec"]["B"] = _bar(date(2023, 8, 7), "B", 5.0, 5.1, 4.9, 5.0, 1_000_000)
    kw_d["states_exec"]["B"] = _state(date(2023, 8, 7), "B")
    kw_d["liquidity"]["B"] = _liq(date(2023, 8, 4), "B")
    rd = _run(kw_d)
    sd_ = [x for x in rd.orders if x.instrument == "A" and x.side is s.Side.SELL][0]
    assert sd_.reason is s.LedgerReason.LIMIT_DOWN and sd_.fill_qty == 0
    assert sd_.status is s.OrderStatus.OUTSTANDING, "跌停卖拒须结转非取消"
    # 跌停买方向放行
    kw_b = _base_day(exec_bar=dn)
    rb = _run(kw_b)
    bb = [x for x in rb.orders if x.side is s.Side.BUY][0]
    # w=1.0 → intent=现金, 佣金使其结构性 CASH_CAPPED 部分成交; 要点=跌停不禁买 (有成交且非板拒标签)
    assert bb.fill_qty > 0 and bb.reason not in (s.LedgerReason.LIMIT_DOWN,
                                                 s.LedgerReason.LIMIT_UP,
                                                 s.LedgerReason.SUSPENDED), \
        f"跌停买须放行: fill={bb.fill_qty} reason={bb.reason}"
    return "G6-2 limit-up buy-reject/sell-ok; limit-down sell-reject/buy-ok"


def test_g6_new_listing_and_st():
    """次新 (<20日) 买拒卖放; ST 买拒卖放。"""
    sd = date(2023, 8, 4)
    kw = _base_day(listing=date(2023, 7, 25))     # exec 08-07 - 07-25 = 13 天 <20
    r = _run(kw)
    ob = [x for x in r.orders if x.side is s.Side.BUY][0]
    assert ob.reason is s.LedgerReason.NEW_LISTING and ob.fill_qty == 0
    kw2 = _base_day(st=True)
    r2 = _run(kw2)
    ob2 = [x for x in r2.orders if x.side is s.Side.BUY][0]
    assert ob2.reason is s.LedgerReason.ST and ob2.fill_qty == 0
    # 卖放行 (target 不含 A → full_exit)
    for kw_s in (_base_day(listing=date(2023, 7, 25)), _base_day(st=True)):
        kw_s["signals"] = [_sig(sd, "B", 1.0)]
        kw_s["bars_signal"]["B"] = _bar(sd, "B", 5.0, 5.1, 4.9, 5.0, 1000)
        kw_s["bars_exec"]["B"] = _bar(date(2023, 8, 7), "B", 5.0, 5.1, 4.9, 5.0, 1_000_000)
        kw_s["states_exec"]["B"] = _state(date(2023, 8, 7), "B")
        kw_s["liquidity"]["B"] = _liq(sd, "B")
        rs = _run(kw_s)
        sa = [x for x in rs.orders if x.instrument == "A" and x.side is s.Side.SELL][0]
        assert sa.status is s.OrderStatus.FILLED, "风险退出卖须放行"
    return "G6-3 new-listing/ST: buy-reject, sell risk-exit ok"


def test_g6_participation_partial_and_conservation():
    """参与率封顶: volume4000×5%=200 → intent1000 部分200; 全场景订单守恒。"""
    kw = _base_day(vol=4000)
    r = _run(kw)
    o = [x for x in r.orders if x.instrument == "A"][0]
    # 买: equity=10_000_000+300_000=10_300_000, w=1, pre≈0.0291 → d_w≈0.9709
    # intent_value = round((1-pre_w)*equity) = equity - pos_value = 10_000_000 → qty=10_000股
    assert o.intent_qty == 10000, o.intent_qty
    f = r.fills[0]
    assert f.fill_qty == 200, f.fill_qty                    # floor(4000*5%)=200
    assert o.status is s.OrderStatus.PARTIAL
    assert o.reason is s.LedgerReason.PARTICIPATION_CAPPED
    assert o.intent_qty == o.fill_qty + o.cancelled_qty + o.outstanding_qty, "守恒破"
    assert f.unfilled_reason is s.LedgerReason.PARTICIPATION_CAPPED
    # 参与率再核: 现金封顶场景同样守恒 (smoke)
    r2 = _run(scenario_smoke())
    for o2 in r2.orders:
        assert o2.intent_qty == o2.fill_qty + o2.cancelled_qty + o2.outstanding_qty
    return "G6-4 participation partial 1000→200 + conservation identity"


def test_g6_horizon_expiry():
    """停牌跨日遗留: 尝试达 horizon=5 → 第6次 HORIZON_EXPIRED 结清 (仅 A 单串扰)。"""
    # 日0: 持A=100股+现金100_000 → equity=200_000; 目标 A w=1 → d_w=0.5 → 买A intent=100_000→100股
    #      停牌 → 阻塞结转 attempts=1
    # 日1..5: 无信号无新单, 仅结转 A (停牌) → attempts 递增到 5
    # 日6: prior attempts=5 >= horizon → HORIZON_EXPIRED 结清
    days = [(date(2023, 8, 1), date(2023, 8, 2)),
            (date(2023, 8, 2), date(2023, 8, 3)),
            (date(2023, 8, 3), date(2023, 8, 4)),
            (date(2023, 8, 4), date(2023, 8, 7)),
            (date(2023, 8, 7), date(2023, 8, 8)),
            (date(2023, 8, 8), date(2023, 8, 9))]
    prior = _rec(s.PortfolioState, asof_date=date(2023, 8, 1), cash_cents=100_000,
                 positions={"A": 100}, cost_basis_cents={"A": 90_000})
    orders: tuple = ()
    for i, (sd, ed) in enumerate(days):
        kw = dict(
            signal_date=sd, exec_date=ed, signals=(), prior=prior,
            bars_signal={}, bars_exec={},
            states_exec={"A": _state(ed, "A", suspended=True)},
            liquidity={}, prior_orders=orders, actions=(),
            policy=P_FEE, calendar=CAL,
        )
        if i == 0:
            kw["signals"] = [_sig(sd, "A", 1.0)]
            kw["bars_signal"] = {"A": _bar(sd, "A", 10.0, 10.1, 9.9, 10.0, 1000)}
        r = _run(kw)
        ao = [o for o in r.orders if o.instrument == "A"]
        assert ao, f"day{i} A 单丢失"
        ao = ao[0]
        if i < 5:
            assert ao.status in (s.OrderStatus.OUTSTANDING, s.OrderStatus.PARTIAL), (i, ao)
            assert ao.reason is s.LedgerReason.SUSPENDED, (i, ao.reason)
            assert ao.attempts == i + 1, (i, ao.attempts)
            assert ao.outstanding_qty == ao.intent_qty and ao.fill_qty == 0
        else:
            assert ao.status is s.OrderStatus.CANCELLED, ao
            assert ao.reason is s.LedgerReason.HORIZON_EXPIRED, ao.reason
            assert ao.outstanding_qty == 0 and ao.cancelled_qty == ao.intent_qty
        orders = tuple(o for o in r.orders
                       if o.status is s.OrderStatus.OUTSTANDING
                       or (o.status is s.OrderStatus.PARTIAL and o.outstanding_qty > 0))
        prior = _rec(s.PortfolioState, asof_date=ed, cash_cents=r.cash_row.end_cents,
                     positions=dict(r.positions_end),
                     cost_basis_cents=dict(r.cost_basis_end))
    return "G6-5 horizon: attempts 1..5 then HORIZON_EXPIRED"


# --------------------------------------------------------------------------- #
# G7 账务
# --------------------------------------------------------------------------- #
def test_g7_hand_computed_sample():
    """手算小样本: 10万元两票等权, 现金封顶 → 逐分对账 (数字独立手算, 非回读)。"""
    r = _run(scenario_smoke())
    # equity=10_000_000; k=2 w=0.5; A intent=5_000_000/1000=5000股
    # impact: k=0.5*σ=0.02*sqrt(50000/1e8)*1e4=2.236bp + slip 5bp → 1000*1.0007236→1001
    assert r.equity_signal_cents == 10_000_000
    a = [o for o in r.orders if o.instrument == "A"][0]
    assert (a.intent_qty, a.fill_qty, a.status) == (5000, 5000, s.OrderStatus.FILLED)
    af = [f for f in r.fills if f.instrument == "A"][0]
    assert af.fill_price_cents == 1001
    assert af.slippage_cents + af.impact_cents == (1001 - 1000) * 5000, "归因和须=价格效应"
    # B: cost(2500)=2500*2001+round(5_002_500*2.5bp)=5_002_500+1251=5_003_751 > 余 4_993_749
    #    cost(2400)=4_802_400+1201=4_803_601 ≤ 4_993_749 → 2400 股
    b = [o for o in r.orders if o.instrument == "B"][0]
    assert (b.intent_qty, b.fill_qty, b.status) == (2500, 2400, s.OrderStatus.PARTIAL)
    assert b.reason is s.LedgerReason.CASH_CAPPED
    bf = [f for f in r.fills if f.instrument == "B"][0]
    assert bf.fill_price_cents == 2001
    fees = {f.instrument: f for f in r.fees}
    assert fees["A"].commission_cents == 1251 and fees["B"].commission_cents == 1201
    assert fees["A"].stamp_tax_cents == fees["B"].stamp_tax_cents == 0
    # 现金: 10_000_000 - (5_005_000+1251) - (4_802_400+1201) = 190_148
    c = r.cash_row
    assert c.begin_cents == 10_000_000
    assert c.buy_cost_cents == 5_005_000 + 4_802_400
    assert c.commission_cents == 1251 + 1201
    assert c.end_cents == 190_148, c.end_cents
    assert c.rounding_diff_cents == 0
    assert c.end_cents == (c.begin_cents + c.sell_proceeds_cents - c.buy_cost_cents
                           - c.commission_cents - c.stamp_tax_cents + c.corp_actions_cents)
    assert r.positions_end == {"A": 5000, "B": 2400}
    assert r.cost_basis_end == {"A": 5_005_000, "B": 4_802_400}
    assert r.cash_row.end_cents >= 0
    return "G7-1 hand-computed: cash 190148 exact, identity 0"


def test_g7_dividend_and_split():
    """分红: 现金 +qty×每股, 基数不变; 拆股: qty×比例, **总成本基数不变**(每股成本随之下降);
    现金不变; 恒等式 0。未持仓票的公司行动为零数量 no-op(审计 P0-05/P0-06)。"""
    sd, day = date(2023, 8, 4), date(2023, 8, 7)
    base = dict(
        signal_date=sd, exec_date=day, signals=(),
        prior=_rec(s.PortfolioState, asof_date=sd, cash_cents=1_000_000,
                   positions={"X": 1000}, cost_basis_cents={"X": 800_000}),
        bars_signal={"X": _bar(sd, "X", 10.0, 10.1, 9.9, 10.0, 1000)},
        bars_exec={}, states_exec={}, liquidity={},
        prior_orders=(), actions=(), policy=P_FEE, calendar=CAL,
    )
    div = dict(base)
    div["actions"] = [_rec(s.CorporateAction, ex_date=day, instrument="X",
                           kind="CASH_DIVIDEND", per_share_cents=50)]
    r = _run(div)
    assert r.cash_row.corp_actions_cents == 50_000
    assert r.cash_row.end_cents == 1_050_000
    assert r.cash_row.rounding_diff_cents == 0
    assert r.positions_end == {"X": 1000}
    assert r.cost_basis_end == {"X": 800_000}, "分红不改成本基数"
    sp = dict(base)
    sp["actions"] = [_rec(s.CorporateAction, ex_date=day, instrument="X",
                          kind="SPLIT", split_num=2, split_den=1)]
    r2 = _run(sp)
    assert r2.positions_end == {"X": 2000}
    assert r2.cost_basis_end == {"X": 800_000}, "拆股只改股数与每股成本, 总成本基数不变"
    assert r2.cash_row.end_cents == 1_000_000 and r2.cash_row.corp_actions_cents == 0
    assert r2.cash_row.rounding_diff_cents == 0
    # 拆股审计记录(供账本重放): 记下应用后的股数与不变的基数
    _ap = [a for a in r2.corp_actions_applied if a["kind"] == "SPLIT"]
    assert _ap and _ap[0]["qty"] == 2000 and _ap[0]["basis_cents"] == 800_000
    # 未持仓股票的公司行动 ⇒ 零数量 no-op (不崩, 现金/持仓不变)
    nz = dict(base)
    nz["actions"] = [_rec(s.CorporateAction, ex_date=day, instrument="Z",
                          kind="CASH_DIVIDEND", per_share_cents=50),
                     _rec(s.CorporateAction, ex_date=day, instrument="Z",
                          kind="SPLIT", split_num=2, split_den=1)]
    r3 = _run(nz)
    assert r3.cash_row.end_cents == 1_000_000 and r3.cash_row.corp_actions_cents == 0
    assert r3.positions_end == {"X": 1000} and r3.cost_basis_end == {"X": 800_000}
    assert len([a for a in r3.corp_actions_applied if a["instrument"] == "Z"]) == 2
    # 非整股拆股 → E004
    sp2 = dict(base)
    sp2["actions"] = [_rec(s.CorporateAction, ex_date=day, instrument="X",
                           kind="SPLIT", split_num=1, split_den=3)]   # 1000/3 非整股
    try:
        _run(sp2)
        raise AssertionError("非整股拆股未抛")
    except s.ExecutionInputError as e:
        assert e.code == s.ErrorCode.E004_UNIT, e.code
    # 事件公告证明采用尾数排序，但没有账户级排序结果：按持股下界入账，
    # 同时保留 333..334 股区间，不能冒充实际账户结果。
    lower = dict(base)
    lower["actions"] = [_rec(
        s.CorporateAction, ex_date=day, instrument="X", kind="SPLIT",
        split_num=1, split_den=3,
        fractional_policy="market_tail_floor_lower_bound",
        source_ref="official-event-rule")]
    r4 = _run(lower)
    assert r4.positions_end == {"X": 333}
    a4 = r4.corp_actions_applied[0]
    assert a4["fractional_numerator"] == 1
    assert a4["quantity_lower_bound"] == 333 and a4["quantity_upper_bound"] == 334
    assert a4["account_level_certified"] is False and a4["cash_cents"] == 0
    # 只有明确选择零碎股转现金并绑定计价时才计现金；不足一分向下取整。
    cil = dict(base)
    cil["actions"] = [_rec(
        s.CorporateAction, ex_date=day, instrument="X", kind="SPLIT",
        split_num=1, split_den=3, fractional_policy="cash_in_lieu",
        cash_in_lieu_price_cents=1000, source_ref="official-cash-in-lieu-rule")]
    r5 = _run(cil)
    assert r5.positions_end == {"X": 333}
    assert r5.cash_row.corp_actions_cents == 333
    assert r5.cash_row.end_cents == 1_000_333
    return "G7-2 dividend/split + sourced fractional lower bound/cash-in-lieu"


def test_g7_no_short_and_weight_cap():
    """无负持仓: 非清仓卖被持仓与手数地板封顶; 权重和≤100%。"""
    sd, day = date(2023, 8, 4), date(2023, 8, 7)
    # 持 150 股 (含尾仓), 现金 0 → pre_w = 150000/(150000)=1.0 ... 需要减仓且非 full_exit
    # 构造: 持150, 现金150_000 → equity=300_000, pre_w=0.5; 目标 w=0.5 → d_w=0 → 无单。
    # w 需<0.5: pct=0.4, N=2 → k=1 → 若 A 落选则 w_A=0 → full_exit (清仓允许尾仓)
    # 非清仓路径: w=0.5, pre_w>0.5 → 持股价值>现金: 现金 100_000, 150股*1000=150_000 → pre=0.6
    #   d_w=-0.1 → intent_value=-30_000 → qty=floor(30000/1000)=30 → floor_lot(30)=0 → 无单 (手数地板)
    #   intent 更大: 现金 100_000, 持 1500 股 → equity=1_600_000, pre=0.9375, d=-0.4375
    #   intent=700_000 → qty=700 → floor 700 ≤ floor(1500)=1500 → 卖700 → 余800 ≥0
    kw = dict(
        signal_date=sd, exec_date=day,
        signals=[_sig(sd, "X", 1.0), _sig(sd, "Y", 0.9)],
        prior=_rec(s.PortfolioState, asof_date=sd, cash_cents=100_000,
                   positions={"X": 1500}, cost_basis_cents={"X": 1_350_000}),
        bars_signal={"X": _bar(sd, "X", 10.0, 10.1, 9.9, 10.0, 1000),
                     "Y": _bar(sd, "Y", 5.0, 5.1, 4.9, 5.0, 1000)},
        bars_exec={"X": _bar(day, "X", 10.0, 10.1, 9.9, 10.0, 1_000_000),
                   "Y": _bar(day, "Y", 5.0, 5.1, 4.9, 5.0, 1_000_000)},
        states_exec={"X": _state(day, "X"), "Y": _state(day, "Y")},
        liquidity={"X": _liq(sd, "X"), "Y": _liq(sd, "Y")},
        prior_orders=(), actions=(),
        policy=_policy(top_percentile=1.0, slippage_bps=0.0, impact_k=0.0),
        calendar=CAL,
    )
    r = _run(kw)
    # targets: N=2 pct=1 → k=2 w=0.5; equity=100_000+1_500_000=1_600_000
    # X pre=0.9375 → d=-0.4375 → intent=-700_000 → qty=700 → 卖700 余800 (floor_lot(1500)=1500≥700)
    x = [o for o in r.orders if o.instrument == "X" and o.side is s.Side.SELL]
    assert x, "X 应有减仓卖"
    xo = x[0]
    assert xo.intent_qty == 700 and xo.fill_qty == 700, (xo.intent_qty, xo.fill_qty)
    assert r.positions_end["X"] == 800, "卖后持仓须≥0"
    assert all(q >= 0 for q in r.positions_end.values())
    assert r.cash_row.end_cents >= 0
    # 权重和 ≤ 100%
    tg = build_targets([_sig(sd, "X", 1.0), _sig(sd, "Y", 0.9), _sig(sd, "Z", 0.8),
                        _sig(sd, "W", 0.7), _sig(sd, "V", 0.6), _sig(sd, "U", 0.5),
                        _sig(sd, "T", 0.4)], _policy(top_percentile=0.5))
    total = sum(t.weight for t in tg)
    assert total <= 1.0 + 1e-9, total
    assert len(tg) == 3                                              # floor(0.5*7)=3
    return "G7-3 no-short 800>=0, weight sum<=100% (k=3 of 7)"


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
ALL = [
    test_g1_bytes_repeat, test_g1_multiprocess,
    test_g2_dup_key, test_g2_missing_column, test_g2_nan_score,
    test_g2_amount_unit, test_g2_date_order, test_g2_rate_gap,
    test_g2_missing_state_and_liquidity, test_g2_negative_volume_and_bad_enum,
    test_g2_order_conservation,
    test_g4_mirror_buy_sell_commission, test_g4_stamp_boundary_day,
    test_g4_min_commission_boundary, test_g4_fee_golden_units,
    test_g6_suspended, test_g6_one_word_boards, test_g6_new_listing_and_st,
    test_g6_participation_partial_and_conservation, test_g6_horizon_expiry,
    test_g7_hand_computed_sample, test_g7_dividend_and_split,
    test_g7_no_short_and_weight_cap,
]


def _g1_child() -> None:
    """G1 多进程子模式: 打印场景字节节 (父进程比对)。"""
    sys.stdout.write(_run(scenario_smoke()).to_bytes().hex())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--g1-child":
        _g1_child()
        raise SystemExit(0)
    passed = 0
    details = []
    for fn in ALL:
        try:
            msg = fn()
            passed += 1
            details.append({"name": fn.__name__, "status": "pass", "msg": msg})
            print(f"[ OK ] {fn.__name__}: {msg}")
        except Exception as e:  # noqa: BLE001
            details.append({"name": fn.__name__, "status": "fail", "msg": repr(e)})
            print(f"[FAIL] {fn.__name__}: {e!r}")
    total = len(ALL)
    status = "pass" if passed == total else "fail"
    print(json.dumps({"passed": passed, "total": total, "status": status,
                      "details": details}, ensure_ascii=False))
    raise SystemExit(0 if status == "pass" else 1)
