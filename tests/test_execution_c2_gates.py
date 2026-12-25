# -*- coding: utf-8 -*-
"""C2 发布闸门 — 纯合成数据 (规格 §10: G3/G5/G9/G10/G11).

G3  PIT 前缀: 全量三日运行 vs 截断至 T 的前缀 → T 以前逐字节一致;
    错期/未来 bar → E005 fail-closed (PIT 严格化)
G5  滑点/冲击: 买卖价格效应对称且非负; 零订单零成本; ADV↑影响非增;
    资本放大影响非降; 参与率提高总成本非减 (全为 0→0)
G9  容量单调: 资本放大 → 成交率不虚增、未成交不减、冲击不反向改善;
    参与率收紧 → 成交不增、未成交不减
G10 故障原子: 同内容重跑幂等; 异内容拒覆盖(零变更); 暂存残件重跑自愈; 中断不半包发布
G11 证据绑定: 产物/policy/代码/输入 任一篡改 → verify 返回非空 issues

纪律: 零生产数据; 唯一文件写 = tempfile 目录 (不碰仓内); 禁 star-import/monkeypatch (M5b)。
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from certalpha import execution_schema as s                       # noqa: E402
from certalpha.execution_core import (                            # noqa: E402
    DayResult, _impact_bps, _fill_price, run_day,
)
from certalpha.execution_evidence import (                        # noqa: E402
    publish_evidence, sha256_hex, verify_evidence,
)
from certalpha.execution_rates import default_stamp_calendar      # noqa: E402

CAL = default_stamp_calendar()


def _rec(cls, **kw):
    return cls.from_record(kw)


def _policy(**over):
    return _rec(s.ExecutionPolicy, **{**s.DEFAULT_POLICY_VALUES, **over})


def _bar(d, inst, o, h, l, c, vol, limit_up=None, limit_down=None):
    return _rec(s.MarketBar, date=d, instrument=inst, open=o, high=h, low=l, close=c,
                volume=vol, amount=round(c * vol, 2),
                **({"limit_up": limit_up} if limit_up else {}),
                **({"limit_down": limit_down} if limit_down else {}))


def _state(d, inst):
    return _rec(s.InstrumentState, date=d, instrument=inst, listed=True, st=False,
                suspended=False, board="MAIN", lot_size=100, currency="CNY",
                listing_date=date(2020, 1, 1))


def _liq(sd, inst, adv=1e8, sigma=0.02, hist=100):
    return s.LiquiditySnapshot(instrument=inst, asof_date=sd, adv20_cny=adv,
                               sigma20=sigma, history_days=hist)


def _sig(sd, inst, score):
    return _rec(s.SignalRow, date=sd, instrument=inst, score=score,
                model_id="m", fold_id="f1", prediction_hash=f"ph-{inst}")


# --------------------------------------------------------------------------- #
# 三日世界 (两票, 手工可算现金账口径; 信号: 日1 A高分, 日3 B高分 → 翻转)
# --------------------------------------------------------------------------- #
D1, D2, D3 = date(2023, 8, 4), date(2023, 8, 7), date(2023, 8, 8)
E1, E2, E3 = date(2023, 8, 7), date(2023, 8, 8), date(2023, 8, 9)


def _build_days(policy, cap_cents=10_000_000, participation=None, include_signals=None):
    """返回 run_day kwargs 序列 (prior/prior_orders 由 _chain 填充)。"""
    if participation is not None:
        policy = _rec(s.ExecutionPolicy,
                      **{**asdict(policy), "participation_rate": participation})
    days = [
        dict(signal_date=D1, exec_date=E1,
             signals=[_sig(D1, "A", 0.9), _sig(D1, "B", 0.1)],
             bars_signal={"A": _bar(D1, "A", 10.0, 10.2, 9.9, 10.0, 5000),
                          "B": _bar(D1, "B", 20.0, 20.2, 19.9, 20.0, 5000)},
             bars_exec={"A": _bar(E1, "A", 10.0, 10.1, 9.9, 10.05, 4000),
                        "B": _bar(E1, "B", 20.0, 20.1, 19.9, 20.05, 4000)},
             ),
        dict(signal_date=D2, exec_date=E2,
             signals=[],
             bars_signal={"A": _bar(D2, "A", 10.05, 10.2, 10.0, 10.1, 5000),
                          "B": _bar(D2, "B", 20.05, 20.2, 20.0, 20.1, 5000)},
             bars_exec={"A": _bar(E2, "A", 10.1, 10.2, 10.0, 10.1, 4000),
                        "B": _bar(E2, "B", 20.1, 20.2, 20.0, 20.1, 4000)},
             ),
        dict(signal_date=D3, exec_date=E3,
             signals=[_sig(D3, "B", 0.95), _sig(D3, "A", 0.2)],
             bars_signal={"A": _bar(D3, "A", 10.1, 10.2, 10.0, 10.08, 5000),
                          "B": _bar(D3, "B", 20.1, 20.3, 20.0, 20.2, 5000)},
             bars_exec={"A": _bar(E3, "A", 10.1, 10.2, 10.0, 10.1, 4000),
                        "B": _bar(E3, "B", 20.2, 20.3, 20.1, 20.2, 4000)},
             ),
    ]
    common = dict(
        prior=_rec(s.PortfolioState, asof_date=D1, cash_cents=cap_cents,
                   positions={}, cost_basis_cents={}),
        states_exec={}, liquidity={}, prior_orders=(), actions=(),
        policy=policy, calendar=CAL,
    )
    for d in days:
        d["states_exec"] = {"A": _state(d["exec_date"], "A"),
                            "B": _state(d["exec_date"], "B")}
        d["liquidity"] = {"A": _liq(d["signal_date"], "A"),
                          "B": _liq(d["signal_date"], "B")}
        for k, v in common.items():
            d.setdefault(k, v)
    if include_signals is not None:
        for d, keep in zip(days, include_signals):
            if not keep:
                d["signals"] = []
    return days


def _chain(kws_list) -> list[DayResult]:
    prior = kws_list[0]["prior"]
    orders: tuple = ()
    out = []
    for kw in kws_list:
        kw = dict(kw)
        kw["prior"] = prior
        kw["prior_orders"] = orders
        r = run_day(**kw)
        out.append(r)
        prior = _rec(s.PortfolioState, asof_date=kw["exec_date"],
                     cash_cents=r.cash_row.end_cents,
                     positions=dict(r.positions_end),
                     cost_basis_cents=dict(r.cost_basis_end))
        orders = tuple(o for o in r.orders
                       if o.status in (s.OrderStatus.OUTSTANDING,
                                       s.OrderStatus.PARTIAL))
    return out


def _cost_of(r: DayResult) -> int:
    """总执行成本 = 佣金 + 印花税 + 滑点归因 + 冲击归因 (价格效应在成交价内, 归因不重复计现金)。"""
    fees = sum(f.commission_cents + f.stamp_tax_cents for f in r.fees)
    attrib = sum(f.slippage_cents + f.impact_cents for f in r.fills)
    return fees + attrib


# --------------------------------------------------------------------------- #
# G3 PIT 前缀
# --------------------------------------------------------------------------- #
def test_g3_prefix_invariance():
    full = _chain(_build_days(_policy(top_percentile=0.5)))
    # 截断至 T=E2: 只跑前两日; 未来(日3)信号不存在 → 前缀逐字节一致
    trunc = _chain(_build_days(_policy(top_percentile=0.5),
                               include_signals=[True, True, False])[:2])
    assert len(trunc) == 2
    for i in range(2):
        assert full[i].to_bytes() == trunc[i].to_bytes(), f"G3: 第{i+1}日前缀不一致"
    # PIT 严格化: 日1 喂进错期(未来)bar → E005 fail-closed
    kw = dict(_build_days(_policy(top_percentile=0.5))[0])
    kw["bars_exec"] = dict(kw["bars_exec"])
    kw["bars_exec"]["A"] = _bar(E3, "A", 10.1, 10.2, 10.0, 10.1, 4000)  # 未来日期
    try:
        _chain([kw])
        raise AssertionError("错期 bar 未抛 E005")
    except s.ExecutionInputError as e:
        assert e.code == s.ErrorCode.E005_DATE_ORDER, e.code
    return "G3-1 prefix bytes equal x2 + wrong-date bar E005"


def test_g3_future_signal_not_leak():
    """日3 高分翻转信号存在与否, 不得改变日1/日2 输出 (未来信息隔离)。"""
    with_future = _chain(_build_days(_policy(top_percentile=0.5)))
    without_future = _chain(_build_days(_policy(top_percentile=0.5),
                                        include_signals=[True, True, False]))
    for i in range(2):
        assert with_future[i].to_bytes() == without_future[i].to_bytes()
    return "G3-2 day3 signals invisible to day1/2"


# --------------------------------------------------------------------------- #
# G5 滑点/冲击
# --------------------------------------------------------------------------- #
def test_g5_buy_sell_symmetry_nonnegative():
    ref, slip, impact = 1000, 5.0, 2.236
    fb = _fill_price(ref, s.Side.BUY, slip, impact)
    fs = _fill_price(ref, s.Side.SELL, slip, impact)
    assert fb - ref >= 0 and ref - fs >= 0, "价格效应须非负"
    assert fb - ref == ref - fs, f"买卖须对称: {fb - ref} vs {ref - fs}"
    # 归因分摊恒等: 比例分摊和 = 价格效应
    from certalpha.execution_core import _attribution
    total = (fb - ref) * 100
    a1, a2 = _attribution(total, slip, impact)
    assert a1 + a2 == total and a1 >= 0 and a2 >= 0
    return "G5-1 buy/sell symmetric + attribution non-negative & exact"


def test_g5_zero_order_zero_cost():
    r = _chain(_build_days(_policy(top_percentile=0.5),
                           include_signals=[False, False, False]))[0]
    assert r.fills == () and r.fees == ()
    assert r.orders == ()
    assert _cost_of(r) == 0
    assert r.cash_row.end_cents == r.cash_row.begin_cents
    return "G5-2 zero orders → zero cost, cash unchanged"


def test_g5_impact_adv_monotone():
    pol = _policy(top_percentile=1.0)
    v0 = 5_000_000
    impacts = [_impact_bps(pol, _liq(D1, "A", adv=adv), v0)
               for adv in (1e6, 1e7, 1e8, 1e9)]
    assert all(x >= y for x, y in zip(impacts, impacts[1:])), impacts
    assert impacts[0] <= pol.impact_cap_bps
    # history<5 → cap (最保守)
    liq_old = s.LiquiditySnapshot(instrument="A", asof_date=D1, adv20_cny=1e9,
                                  sigma20=0.02, history_days=4)
    assert _impact_bps(pol, liq_old, v0) == pol.impact_cap_bps
    return "G5-3 impact non-increasing in ADV; hist<5 → cap"


def test_g5_capital_scale_impact_monotone():
    """资本放大 → V0↑ → 冲击 bps 非降 (per-share 冲击归因不反向改善)。"""
    res = {}
    for tag, cap in (("small", 10_000_000), ("big", 100_000_000)):
        rs = _chain(_build_days(_policy(top_percentile=0.5), cap_cents=cap,
                                include_signals=[True, False, False]))
        f = [x for x in rs[0].fills if x.side is s.Side.BUY][0]
        res[tag] = (f.impact_cents / f.fill_qty, f.fill_price_cents)
    assert res["big"][0] >= res["small"][0], res
    return f"G5-4 capital x10: impact/share {res['small'][0]:.4f} ≤ {res['big'][0]:.4f}"


def test_g5_participation_cost_monotone():
    """参与率提高 → 成交量增 → 总执行成本非减; 各分项恒非负。"""
    costs = {}
    for rate in (0.01, 0.05):
        rs = _chain(_build_days(_policy(top_percentile=0.5),
                                cap_cents=100_000_000, participation=rate,
                                include_signals=[True, False, False]))
        r = rs[0]
        assert all(f.commission_cents >= 0 and f.stamp_tax_cents >= 0 for f in r.fees)
        assert all(f.slippage_cents >= 0 and f.impact_cents >= 0 for f in r.fills)
        costs[rate] = _cost_of(r)
    assert costs[0.05] >= costs[0.01], costs
    assert all(v >= 0 for v in costs.values())
    return f"G5-5 cost/participation {costs} non-decreasing, all >=0"


# --------------------------------------------------------------------------- #
# G9 容量单调
# --------------------------------------------------------------------------- #
def _capacity_run(cap, participation=None):
    rs = _chain(_build_days(_policy(top_percentile=0.5), cap_cents=cap,
                            participation=participation,
                            include_signals=[True, False, False]))
    r = rs[0]
    intent = sum(o.intent_qty for o in r.orders)
    fill = sum(o.fill_qty for o in r.orders)
    unfilled = sum(o.intent_qty - o.fill_qty for o in r.orders)
    impact_ps = 0.0
    for f in r.fills:
        impact_ps = max(impact_ps, f.impact_cents / f.fill_qty)
    return dict(intent=intent, fill=fill, unfilled=unfilled,
                ratio=(fill / intent if intent else 1.0), impact_ps=impact_ps)


def test_g9_capital_monotone():
    small = _capacity_run(10_000_000)
    big = _capacity_run(100_000_000)
    assert small["intent"] > 0 and big["intent"] > 0
    assert big["fill"] >= small["fill"], "放大资本成交不得反而变少"
    assert big["ratio"] <= small["ratio"] + 1e-9, "成交率不得虚增"
    assert big["unfilled"] >= small["unfilled"], "未成交不得反向改善"
    assert big["impact_ps"] >= small["impact_ps"], "冲击不得反向改善"
    return (f"G9-1 capital x10: ratio {small['ratio']:.3f}≥{big['ratio']:.3f}, "
            f"unfilled {small['unfilled']}≤{big['unfilled']}")


def test_g9_participation_tighten():
    loose = _capacity_run(100_000_000, participation=0.05)
    tight = _capacity_run(100_000_000, participation=0.01)
    assert tight["fill"] <= loose["fill"], "收紧参与率成交不得反而变多"
    assert tight["unfilled"] >= loose["unfilled"]
    assert tight["ratio"] <= loose["ratio"] + 1e-9
    return (f"G9-2 participation 0.05→0.01: fill {loose['fill']}≥{tight['fill']}, "
            f"unfilled {loose['unfilled']}≤{tight['unfilled']}")


# --------------------------------------------------------------------------- #
# G10 故障原子性
# --------------------------------------------------------------------------- #
def _pkg_files(tag="v1"):
    return {"ledger.json": json.dumps({"tag": tag, "rows": [1, 2, 3]},
                                      sort_keys=True).encode(),
            "inputs.json": json.dumps({"synthetic": True}, sort_keys=True).encode()}


def test_g10_publish_idempotent():
    root = Path(tempfile.mkdtemp(prefix="evi-idem-"))
    try:
        b1 = {"policy": sha256_hex(b"p"), "inputs": sha256_hex(b"i")}
        assert publish_evidence(root, "pkg", _pkg_files(), b1) == "published"
        assert publish_evidence(root, "pkg", _pkg_files(), b1) == "unchanged"
        # 重跑后目录逐字节一致 (幂等)
        before = {p.name: sha256_hex(p.read_bytes())
                  for p in sorted((root / "pkg").rglob("*")) if p.is_file()}
        assert publish_evidence(root, "pkg", _pkg_files(), b1) == "unchanged"
        after = {p.name: sha256_hex(p.read_bytes())
                 for p in sorted((root / "pkg").rglob("*")) if p.is_file()}
        assert before == after and not list(root.glob(".stage-*"))
        assert verify_evidence(root, "pkg", bindings=b1) == []
        return "G10-1 publish → re-run unchanged → byte-identical"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_g10_interrupt_and_no_partial():
    root = Path(tempfile.mkdtemp(prefix="evi-int-"))
    try:
        b1 = {"policy": sha256_hex(b"p")}
        # 模拟上次中断: 暂存目录残留半包
        stage = root / ".stage-pkg"
        stage.mkdir(parents=True)
        (stage / "half.json").write_bytes(b"{\"half\":")
        assert not (root / "pkg").exists(), "中断不得有已发布视图 (零变更)"
        # 重跑: 自愈残件 → 整包发布
        assert publish_evidence(root, "pkg", _pkg_files(), b1) == "published"
        assert not stage.exists()
        assert verify_evidence(root, "pkg", bindings=b1) == []
        # 异内容拒覆盖: 已发布视图零变更
        before = {p.name: p.read_bytes() for p in (root / "pkg").rglob("*") if p.is_file()}
        try:
            publish_evidence(root, "pkg", _pkg_files(tag="TAMPERED"), b1)
            raise AssertionError("异内容未被拒绝")
        except FileExistsError:
            pass
        after = {p.name: p.read_bytes() for p in (root / "pkg").rglob("*") if p.is_file()}
        assert before == after, "拒绝覆盖后必须零变更"
        return "G10-2 staged-remainder self-heal + mismatch refused (zero-change)"
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------- #
# G11 证据绑定
# --------------------------------------------------------------------------- #
def _live_bindings(policy, inputs_bytes):
    code = b"".join((REPO / "certalpha" / n).read_bytes()
                    for n in ("execution_schema.py", "execution_rates.py",
                              "execution_core.py", "execution_evidence.py"))
    pol_bytes = json.dumps(asdict(policy), sort_keys=True,
                           ensure_ascii=True, default=str).encode()
    return {"policy": sha256_hex(pol_bytes),
            "code": sha256_hex(code),
            "inputs": sha256_hex(inputs_bytes)}


def test_g11_tamper_detected():
    root = Path(tempfile.mkdtemp(prefix="evi-bind-"))
    try:
        pol = _policy(top_percentile=0.5)
        inputs_bytes = json.dumps({"synthetic": True}, sort_keys=True).encode()
        b = _live_bindings(pol, inputs_bytes)
        files = {"ledger.json": json.dumps({"rows": [1]}, sort_keys=True).encode(),
                 "inputs.json": inputs_bytes}
        assert publish_evidence(root, "pkg", files, b) == "published"
        assert verify_evidence(root, "pkg", bindings=b) == [], "初始须通过"

        # 1) 篡改输出
        (root / "pkg" / "ledger.json").write_bytes(b'{"rows":[999]}')
        assert verify_evidence(root, "pkg", bindings=b), "输出篡改须检出"
        (root / "pkg" / "ledger.json").write_bytes(files["ledger.json"])   # 还原

        # 2) 篡改 policy (现场绑定值变)
        b_pol = dict(b, policy=sha256_hex(json.dumps(
            {**asdict(pol), "top_percentile": 0.9}, sort_keys=True,
            ensure_ascii=True, default=str).encode()))
        assert verify_evidence(root, "pkg", bindings=b_pol), "policy 篡改须检出"

        # 3) 篡改代码 (现场绑定值变)
        b_code = dict(b, code=sha256_hex(b"tampered-code"))
        assert verify_evidence(root, "pkg", bindings=b_code), "代码篡改须检出"

        # 4) 篡改输入
        b_in = dict(b, inputs=sha256_hex(b'{"synthetic":false}'))
        assert verify_evidence(root, "pkg", bindings=b_in), "输入篡改须检出"

        # 5) 篡改 manifest 内哈希 (产物侧) → 与现场产物比对失配
        man = json.loads((root / "pkg" / "manifest.json").read_text(encoding="utf-8"))
        man["files"]["ledger.json"] = "0" * 64
        (root / "pkg" / "manifest.json").write_bytes(json.dumps(
            man, sort_keys=True, ensure_ascii=True).encode())
        assert verify_evidence(root, "pkg", bindings=b), "manifest 哈希篡改须检出"
        return "G11-1 output/policy/code/input/manifest tamper all detected"
    finally:
        shutil.rmtree(root, ignore_errors=True)


ALL = [
    test_g3_prefix_invariance, test_g3_future_signal_not_leak,
    test_g5_buy_sell_symmetry_nonnegative, test_g5_zero_order_zero_cost,
    test_g5_impact_adv_monotone, test_g5_capital_scale_impact_monotone,
    test_g5_participation_cost_monotone,
    test_g9_capital_monotone, test_g9_participation_tighten,
    test_g10_publish_idempotent, test_g10_interrupt_and_no_partial,
    test_g11_tamper_detected,
]


if __name__ == "__main__":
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
