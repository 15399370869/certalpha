#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P9-7 合成证据包 → docs/evidence/execution-synthetic-v1.1/ (原子发布, G10/G11 同款).

包内产物 (P9-3/4/5 工件全部现场生成, 非手写):
  protocol.json / protocol.md / protocol_sha256.txt   协议副本+钉
  execution_preflight.json                             P9-6 preflight 副本
  test_count.json / run_all.log                        绑定 run 的清单与日志
  pit_probe.json                 P9-4 六探针 (未来行情/时点close/成交额/未来停牌/
                                 ST按日生效/次新按日生效) — 字节级前后比对+SHA256
  fee_golden_cases.json          P9-3 费用金标 (断日×档位手算+half-up+E010+bps换算锚,
                                 期望值用有理数独立重算, 不复用实现路径)
  accounting_golden_cases.json   P9-5 逐日现金恒等+分红/拆股 (残差须0)
  capacity_monotonicity.json     P9-3 资本放大/参与率收紧单调
  atomic_publish_test.json       G10 幂等/自愈/异内容拒改 (现场跑)
  evidence_manifest.json         自述索引 (哈希信封由模块 manifest.json 提供)

绑定 (manifest.json bindings, 全字符串): HEAD/分支/树净、绑定 run、协议哈希、
inventory/requirements 锁、源码与测试文件哈希、生成命令与 UTC、
outer/holdout/final loader 调用恒 0、batch5/g16/c5/real_results 状态位。

纪律: 只合成数据; 只读协议/preflight/测试清单; 三类真实 loader 未导入。
用法: python scripts/build_execution_evidence.py [--probes-only] [--out-root DIR]
退出码: 0=全部通过且已发布; 1=任一探针/金标失败 (fail-closed 零发布)。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import certalpha.execution_evidence as ee                   # noqa: E402
import certalpha.execution_schema as s                      # noqa: E402
from certalpha.execution_rates import (                     # noqa: E402
    commission_cents, default_stamp_calendar,
)
import test_execution_core as t1                            # noqa: E402
import test_execution_c2_gates as t2                        # noqa: E402

PROTO_JSON = REPO / "docs" / "execution_protocol_v1.1.json"
PROTO_MD = REPO / "docs" / "execution_protocol_v1.1.md"
PREFLIGHT = REPO / "docs" / "execution_preflight_v1.1.json"
EVIDENCE_ROOT = REPO / "docs" / "evidence"
PACK_NAME = "execution-synthetic-v1.1"
NOW = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(p: Path) -> str:
    return _sha(p.read_bytes())


def _git(*args: str) -> str:
    out = subprocess.run(["git", *args], cwd=str(REPO), capture_output=True,
                         text=True, timeout=60)
    if out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {out.stderr.strip()}")
    return out.stdout.strip()


def _proj(r) -> bytes:
    """DayResult 决策投影 (订单/成交/费用/现金/持仓), 与 bar 原文解耦。"""
    import dataclasses
    payload = {
        "orders": [dataclasses.asdict(o) for o in r.orders],
        "fills": [dataclasses.asdict(f) for f in r.fills],
        "fees": [dataclasses.asdict(f) for f in r.fees],
        "cash": dataclasses.asdict(r.cash_row),
        "positions_end": dict(r.positions_end),
        "cost_basis_end": dict(r.cost_basis_end),
    }
    return json.dumps(payload, sort_keys=True, default=str,
                      ensure_ascii=True).encode()


def _order_reason(r, inst: str) -> str:
    for o in r.orders:
        if o.instrument == inst:
            return str(o.reason)
    return "<no-order>"


def _round_half_up_rational(notional: int, rate_bps) -> int:
    """期望值: 有理数精确算 x=notional*bps/1e4, floor(x+1/2) — 独立于实现。"""
    x = Fraction(notional, 10_000) * Fraction(str(rate_bps))
    return (x + Fraction(1, 2)).__floor__()


# --------------------------------------------------------------------------- #
# P9-3 费用金标
# --------------------------------------------------------------------------- #
def gen_fee_golden() -> dict:
    cal = default_stamp_calendar()
    cases: list[dict] = []

    def _add(name, actual, expected, extra=None):
        row = {"name": name, "expected": expected, "actual": actual,
               "pass": bool(actual == expected)}
        if extra:
            row.update(extra)
        cases.append(row)
        return row

    # 1) 印花税断日金标: 三档名义 × 两断日 (10bps ≤2023-08-27 / 5bps ≥08-28)
    for notional in (100_000, 10_000_000, 12_345_678):
        for d, bps in (("2023-08-27", 10), ("2023-08-28", 5)):
            exp = _round_half_up_rational(notional, bps)
            _add(f"stamp {notional} @ {d} ({bps}bps)",
                 cal.stamp_tax_cents(notional, d), exp,
                 {"notional_cents": notional, "date": d, "rate_bps": bps})
    # 2) half-up 锚: 500分×10bps=0.5分 → 1 (银行家舍入会得 0)
    _add("stamp half-up 500@10bps 0.5→1", cal.stamp_tax_cents(500, "2023-08-27"), 1)
    # 3) 佣金: bps 不被 min 掩盖 + min 覆盖区 + 零成交不计提
    _add("comm 2_100_000@2.5bps=525>min500", commission_cents(2_100_000, 2.5, 500), 525)
    _add("comm 10_000_000@2.5bps=2500", commission_cents(10_000_000, 2.5, 500), 2500)
    _add("comm 1_500_000@2.5bps=375<min→500", commission_cents(1_500_000, 2.5, 500), 500)
    _add("comm 0 → 0 (零成交不计提)", commission_cents(0, 2.5, 500), 0)
    _add("comm half-up 100@50bps 0.5→1", commission_cents(100, 50.0, 0), 1)
    # 4) E010 fail-closed
    for name, fn in (
        ("stamp 负名义", lambda: cal.stamp_tax_cents(-1, "2023-08-27")),
        ("commission 负名义", lambda: commission_cents(-100, 2.5, 500)),
        ("commission 负费率", lambda: commission_cents(100, -1.0, 500)),
    ):
        try:
            fn()
            _add(name, "NO-RAISE", "E010_NEG_FEE")
        except Exception as exc:  # noqa: BLE001 — 记录实际码
            code = getattr(getattr(exc, "code", None), "name", str(exc))
            _add(name, code, "E010_NEG_FEE")
    # 5) bps 换算锚 (P0 教训: 千分之一=10bps, 万分之五=5bps)
    anchors = [
        {"claim": "1/1000 → bps", "value": float(Fraction(1, 1000) * 10_000),
         "expect": 10.0},
        {"claim": "5/10000 → bps", "value": float(Fraction(5, 10_000) * 10_000),
         "expect": 5.0},
        {"claim": "stamp bps→rate 10→0.001", "value": 10 / 1e4, "expect": 0.001},
        {"claim": "stamp bps→rate 5→0.0005", "value": 5 / 1e4, "expect": 0.0005},
    ]
    for a in anchors:
        _add(a["claim"], a["value"], a["expect"])

    passed = sum(1 for c in cases if c["pass"])
    return {"schema": "fee-golden-v1", "generated_at": NOW,
            "expected_convention": "bps=x/1e4; round_half_up (期望值=有理数 floor(x+1/2)); "
                                   "commission=max(base, min); 零成交=0",
            "cases": cases, "passed": passed, "total": len(cases),
            "pass": passed == len(cases)}


# --------------------------------------------------------------------------- #
# P9-5 账务金标
# --------------------------------------------------------------------------- #
def gen_accounting() -> dict:
    pol = t1._policy(top_percentile=1.0)
    rs = t2._chain(t2._build_days(pol))
    days: list[dict] = []
    for i, r in enumerate(rs, 1):
        c = r.cash_row
        resid = c.end_cents - (c.begin_cents + c.sell_proceeds_cents
                               - c.buy_cost_cents - c.commission_cents
                               - c.stamp_tax_cents + c.corp_actions_cents)
        row = {"day": i, "exec_date": str(r.exec_date),
               "begin_cents": c.begin_cents, "end_cents": c.end_cents,
               "sell_proceeds_cents": c.sell_proceeds_cents,
               "buy_cost_cents": c.buy_cost_cents,
               "commission_cents": c.commission_cents,
               "stamp_tax_cents": c.stamp_tax_cents,
               "corp_actions_cents": c.corp_actions_cents,
               "identity_residual_cents": resid,
               "rounding_diff_cents": c.rounding_diff_cents,
               "cash_nonneg": c.end_cents >= 0,
               "positions_nonneg": all(v >= 0 for v in r.positions_end.values()),
               "positions_end": dict(r.positions_end),
               "cost_basis_end": dict(r.cost_basis_end),
               "orders": len(r.orders), "fills": len(r.fills),
               "fees": len(r.fees)}
        row["pass"] = (resid == 0 and c.rounding_diff_cents == 0
                       and row["cash_nonneg"] and row["positions_nonneg"])
        days.append(row)

    # 分红/拆股 (G7-2 世界)
    sd, day = date(2023, 8, 4), date(2023, 8, 7)
    base = dict(
        signal_date=sd, exec_date=day, signals=(),
        prior=t1._rec(s.PortfolioState, asof_date=sd, cash_cents=1_000_000,
                      positions={"X": 1000}, cost_basis_cents={"X": 800_000}),
        bars_signal={"X": t1._bar(sd, "X", 10.0, 10.1, 9.9, 10.0, 1000)},
        bars_exec={}, states_exec={}, liquidity={}, prior_orders=(),
        actions=(), policy=t1.P_FEE, calendar=t1.CAL)
    actions: list[dict] = []

    div = dict(base)
    div["actions"] = [t1._rec(s.CorporateAction, ex_date=day, instrument="X",
                              kind="CASH_DIVIDEND", per_share_cents=50)]
    rd = t1._run(div)
    actions.append({
        "kind": "CASH_DIVIDEND", "expected_corp_cents": 50_000,
        "actual_corp_cents": rd.cash_row.corp_actions_cents,
        "expected_end_cents": 1_050_000, "actual_end_cents": rd.cash_row.end_cents,
        "basis_unchanged": rd.cost_basis_end == {"X": 800_000},
        "rounding_diff_cents": rd.cash_row.rounding_diff_cents,
        "pass": (rd.cash_row.corp_actions_cents == 50_000
                 and rd.cash_row.end_cents == 1_050_000
                 and rd.cost_basis_end == {"X": 800_000}
                 and rd.cash_row.rounding_diff_cents == 0)})

    sp = dict(base)
    sp["actions"] = [t1._rec(s.CorporateAction, ex_date=day, instrument="X",
                             kind="SPLIT", split_num=2, split_den=1)]
    rs2 = t1._run(sp)
    actions.append({
        "kind": "SPLIT_x2", "expected_positions": {"X": 2000},
        "actual_positions": dict(rs2.positions_end),
        "expected_basis": 1_600_000,
        "actual_basis": rs2.cost_basis_end.get("X"),
        "cash_unchanged": rs2.cash_row.end_cents == 1_000_000,
        "rounding_diff_cents": rs2.cash_row.rounding_diff_cents,
        "pass": (rs2.positions_end == {"X": 2000}
                 and rs2.cost_basis_end == {"X": 1_600_000}
                 and rs2.cash_row.end_cents == 1_000_000
                 and rs2.cash_row.rounding_diff_cents == 0)})

    all_pass = all(d["pass"] for d in days) and all(a["pass"] for a in actions)
    return {"schema": "accounting-golden-v1", "generated_at": NOW,
            "identity": "end = begin + sell - buy - commission - stamp + corp "
                        "(残差须0, 逐分)",
            "chain_days": days, "corporate_actions": actions,
            "pass": all_pass}


# --------------------------------------------------------------------------- #
# P9-3 容量单调
# --------------------------------------------------------------------------- #
def gen_capacity() -> dict:
    small = t2._capacity_run(10_000_000)
    big = t2._capacity_run(100_000_000)
    loose = t2._capacity_run(100_000_000, participation=0.05)
    tight = t2._capacity_run(100_000_000, participation=0.01)
    checks = [
        {"name": "capital_x10_fill_not_less",
         "expect": f"{big['fill']} >= {small['fill']}",
         "pass": big["fill"] >= small["fill"]},
        {"name": "capital_x10_ratio_not_inflated",
         "expect": f"{big['ratio']:.6f} <= {small['ratio']:.6f}+eps",
         "pass": big["ratio"] <= small["ratio"] + 1e-9},
        {"name": "capital_x10_unfilled_not_better",
         "expect": f"{big['unfilled']} >= {small['unfilled']}",
         "pass": big["unfilled"] >= small["unfilled"]},
        {"name": "capital_x10_impact_not_better",
         "expect": "impact_ps non-decreasing",
         "pass": big["impact_ps"] >= small["impact_ps"]},
        {"name": "participation_0.05→0.01_fill_not_more",
         "expect": f"{tight['fill']} <= {loose['fill']}",
         "pass": tight["fill"] <= loose["fill"]},
        {"name": "participation_tight_unfilled_not_less",
         "expect": f"{tight['unfilled']} >= {loose['unfilled']}",
         "pass": tight["unfilled"] >= loose["unfilled"]},
        {"name": "participation_tight_ratio_not_higher",
         "expect": "ratio non-increasing",
         "pass": tight["ratio"] <= loose["ratio"] + 1e-9},
    ]
    return {"schema": "capacity-monotonicity-v1", "generated_at": NOW,
            "rows": {"cap_1e7": small, "cap_1e8": big,
                     "part_0.05": loose, "part_0.01": tight},
            "checks": checks,
            "pass": all(c["pass"] for c in checks)}


# --------------------------------------------------------------------------- #
# G10 原子发布 (现场)
# --------------------------------------------------------------------------- #
def gen_atomic() -> dict:
    root = Path(tempfile.mkdtemp(prefix="evi-gen-"))
    checks: list[dict] = []

    def _files(tag="v1"):
        return {"ledger.json": json.dumps({"tag": tag, "rows": [1, 2, 3]},
                                          sort_keys=True).encode(),
                "inputs.json": json.dumps({"synthetic": True},
                                          sort_keys=True).encode()}

    def _snap(d: Path):
        return {str(p.relative_to(d)): _sha_file(p)
                for p in sorted(d.rglob("*")) if p.is_file()}

    try:
        b1 = {"policy": _sha(b"p"), "inputs": _sha(b"i")}
        s1 = ee.publish_evidence(root, "pkg", _files(), b1)
        s2 = ee.publish_evidence(root, "pkg", _files(), b1)
        before = _snap(root / "pkg")
        ee.publish_evidence(root, "pkg", _files(), b1)
        after = _snap(root / "pkg")
        checks.append({"name": "publish_idempotent",
                       "states": [s1, s2, "unchanged"], "pass":
                       s1 == "published" and s2 == "unchanged"
                       and before == after
                       and not list(root.glob(".stage-*"))})
        checks.append({"name": "verify_clean", "issues":
                       ee.verify_evidence(root, "pkg", bindings=b1),
                       "pass": ee.verify_evidence(root, "pkg",
                                                  bindings=b1) == []})
        # 中断残件自愈
        stage = root / ".stage-pkg2"
        stage.mkdir(parents=True)
        (stage / "half.json").write_bytes(b'{"half":')
        s3 = ee.publish_evidence(root, "pkg2", _files(), b1)
        checks.append({"name": "interrupt_self_heal",
                       "state": s3, "stage_gone": not stage.exists(),
                       "pass": s3 == "published" and not stage.exists()})
        # 异内容拒改 (零变更)
        pub = root / "pkg"
        b_before = _snap(pub)
        refused = False
        try:
            ee.publish_evidence(root, "pkg", _files(tag="TAMPERED"), b1)
        except FileExistsError:
            refused = True
        b_after = _snap(pub)
        checks.append({"name": "tamper_refused_zero_change",
                       "refused": refused,
                       "pass": refused and b_before == b_after})
        # 篡改检出
        victim = root / "pkg2" / "ledger.json"
        victim.write_bytes(b"evil")
        issues = ee.verify_evidence(root, "pkg2", bindings=b1)
        checks.append({"name": "tamper_detected",
                       "issues": issues, "pass": bool(issues)})
        return {"schema": "atomic-publish-test-v1", "generated_at": NOW,
                "checks": checks,
                "pass": all(c["pass"] for c in checks)}
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------- #
# P9-4 PIT 六探针
# --------------------------------------------------------------------------- #
def gen_pit_probe() -> dict:
    pol = t1._policy(top_percentile=0.5)
    probes: list[dict] = []

    def _record(name, modified_field, modified_dates, relation, got,
                expected_equal, extra=None):
        row = {"probe": name, "modified_field": modified_field,
               "modified_dates": modified_dates,
               "expected_relation": "bytewise-equal" if expected_equal
               else "bytewise-different",
               "actual_relation": "bytewise-equal" if got[0]
               else "bytewise-different",
               "sha256_before": got[1], "sha256_after": got[2],
               "pass": (got[0] == expected_equal)}
        if relation == "detail":
            row["detail"] = extra
        probes.append(row)
        return row

    def _cmp(b1: bytes, b2: bytes):
        return (b1 == b2, _sha(b1), _sha(b2))

    # P1: 未来行情突变 (day3 信号翻转+价格改写) → day1/2 前缀逐字节不变
    full = t2._chain([dict(k) for k in t2._build_days(pol)])
    mut = t2._build_days(pol)
    k3 = mut[2]
    k3["signals"] = [t1._sig(t2.D3, "A", 0.03), t1._sig(t2.D3, "B", 0.97)]
    k3["bars_signal"]["A"] = t1._bar(t2.D3, "A", 12.0, 12.2, 11.9, 12.1, 9000)
    k3["bars_signal"]["B"] = t1._bar(t2.D3, "B", 22.0, 22.2, 21.9, 22.1, 9000)
    k3["bars_exec"]["A"] = t1._bar(t2.E3, "A", 12.0, 12.2, 11.9, 12.1, 9000)
    k3["bars_exec"]["B"] = t1._bar(t2.E3, "B", 22.0, 22.2, 21.9, 22.1, 9000)
    trunc = t2._chain([dict(k) for k in mut[:2]])
    _record("P1_future_market_mutation",
            "day3.signals/bars_signal/bars_exec (行情与信号全改)",
            [str(t2.D3), str(t2.E3)], "cmp",
            _cmp(b"".join(_proj(r) for r in full[:2]),
                 b"".join(_proj(r) for r in trunc)), True)

    # P2: t+1 收盘价改写 → day1 决策投影不变 (成交只依赖 open/volume)
    b2 = t2._chain([dict(t2._build_days(pol)[0])])
    m2 = t2._build_days(pol)
    m2[0]["bars_exec"]["A"] = t1._bar(t2.E1, "A", 10.0, 10.1, 9.9, 9.95, 4000)
    m2[0]["bars_exec"]["B"] = t1._bar(t2.E1, "B", 20.0, 20.1, 19.9, 19.98, 4000)
    a2 = t2._chain([dict(m2[0])])
    _record("P2_exec_close_mutation", "t+1 bars_exec.close (A/B)",
            [str(t2.E1)], "cmp", _cmp(_proj(b2[0]), _proj(a2[0])), True)

    # P3: t+1 成交额 ±10% (E004 容差内) → 决策投影不变
    b3 = t2._chain([dict(t2._build_days(pol)[0])])
    m3 = t2._build_days(pol)
    m3[0]["bars_exec"]["A"] = t1._rec(
        s.MarketBar, date=t2.E1, instrument="A", open=10.0, high=10.1,
        low=9.9, close=10.05, volume=4000,
        amount=round(10.05 * 4000 * 1.1, 2))
    a3 = t2._chain([dict(m3[0])])
    _record("P3_exec_amount_mutation", "t+1 bars_exec.amount ×1.1 (ratio 1.1<1.2)",
            [str(t2.E1)], "cmp", _cmp(_proj(b3[0]), _proj(a3[0])), True)

    # P4: 未来停牌记录 → day1/2 前缀不变
    b4 = t2._chain([dict(k) for k in t2._build_days(pol)])
    m4 = t2._build_days(pol)
    m4[2]["states_exec"]["A"] = t1._state(t2.E3, "A", suspended=True)
    a4 = t2._chain([dict(k) for k in m4[:2]])
    _record("P4_future_suspension", "day3.states_exec.A.suspended=True",
            [str(t2.E3)], "cmp",
            _cmp(b"".join(_proj(r) for r in b4[:2]),
                 b"".join(_proj(r) for r in a4)), True)

    # P5: ST 按 exec 日期生效: day2 置 ST → day1 不变 (未来状态不回看),
    #      day2 必须改变 (B 买被 ST 拦截)
    k5a = t2._build_days(pol)
    k5a[1]["signals"] = [t1._sig(t2.D2, "B", 0.9)]
    w5a = t2._chain([dict(k) for k in k5a])
    k5b = t2._build_days(pol)
    k5b[1]["signals"] = [t1._sig(t2.D2, "B", 0.9)]
    k5b[1]["states_exec"]["B"] = t1._state(t2.E2, "B", st=True)
    w5b = t2._chain([dict(k) for k in k5b])
    _record("P5_st_asof_date", "day2.states_exec.B.st=True (仅当日)",
            [str(t2.E2)], "cmp", _cmp(_proj(w5a[0]), _proj(w5b[0])), True)
    p5b_reason = _order_reason(w5b[1], "B")
    p5a_fill = [f.fill_qty for f in w5a[1].fills if f.instrument == "B"]
    p5b_fill = [f.fill_qty for f in w5b[1].fills if f.instrument == "B"]
    probes.append({
        "probe": "P5b_st_blocks_buy_only_that_day",
        "modified_field": "day2.states_exec.B.st=True",
        "modified_dates": [str(t2.E2)],
        "expected_relation": "day2 orders differ; B buy reason=ST, fill=0",
        "detail": {"day1": "bytewise-equal",
                   "day2_reason_st": p5b_reason,
                   "day2_fill_b_st": p5b_fill,
                   "baseline_day2_fill_b": p5a_fill},
        "pass": (str(t1.s.LedgerReason.ST) in p5b_reason
                 and sum(p5b_fill) == 0 and sum(p5a_fill) > 0),
    })

    # P6: 次新上市按 exec 日期判定 (listing 生效日, 不是"今天名单")
    b6 = t2._chain([dict(k) for k in t2._build_days(pol)])
    m6 = t2._build_days(pol)
    recent = t2.E1 - timedelta(days=13)   # 13 < 20 → NEW_LISTING
    m6[0]["states_exec"]["A"] = t1._state(t2.E1, "A", listing=recent)
    a6 = t2._chain([dict(m6[0])])
    _record("P6_listing_asof_date",
            "day1.states_exec.A.listing_date = exec-13d (次新)",
            [str(t2.E1), str(recent)], "cmp",
            _cmp(_proj(b6[0]), _proj(a6[0])), False)
    p6_reason = _order_reason(a6[0], "A")
    p6_base_reason = _order_reason(b6[0], "A")
    probes.append({
        "probe": "P6b_new_listing_blocks_buy",
        "modified_field": "day1.states_exec.A.listing_date",
        "modified_dates": [str(t2.E1)],
        "expected_relation": "baseline normal vs NEW_LISTING reason, fill=0",
        "detail": {"baseline_reason": p6_base_reason,
                   "new_listing_reason": p6_reason,
                   "new_listing_fill_a": sum(f.fill_qty for f in a6[0].fills
                                             if f.instrument == "A")},
        "pass": (str(t1.s.LedgerReason.NEW_LISTING) in p6_reason
                 and p6_reason != p6_base_reason),
    })

    return {"schema": "execution-pit-probe-v1", "generated_at": NOW,
            "probes": probes,
            "passed": sum(1 for p in probes if p["pass"]),
            "total": len(probes),
            "pass": all(p["pass"] for p in probes)}


# --------------------------------------------------------------------------- #
# 组包
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes-only", action="store_true",
                    help="只跑五个生成器打印摘要 (冒烟), 不组包")
    ap.add_argument("--out-root", type=Path, default=EVIDENCE_ROOT)
    args = ap.parse_args()

    # preflight 必须存在且 PASS (除 probes-only 冒烟)
    pre_status = None
    if not args.probes_only:
        if not PREFLIGHT.is_file():
            print(json.dumps({"status": "FAIL",
                              "error": "缺 docs/execution_preflight_v1.1.json "
                                       "(先跑 build_execution_preflight.py)"},
                             ensure_ascii=False))
            return 1
        pre = json.loads(PREFLIGHT.read_text(encoding="utf-8"))
        pre_status = pre.get("status")
        if pre_status != "EXECUTION-SYNTHETIC-PIT-PASS":
            print(json.dumps({"status": "FAIL",
                              "error": f"preflight={pre_status}"},
                             ensure_ascii=False))
            return 1

    results = {
        "pit_probe": gen_pit_probe(),
        "fee_golden": gen_fee_golden(),
        "accounting": gen_accounting(),
        "capacity": gen_capacity(),
        "atomic": gen_atomic(),
    }
    bad = [k for k, v in results.items() if not v.get("pass")]
    if bad:
        print(json.dumps({"status": "FAIL", "failed_sections": bad,
                          "detail": {k: v for k, v in results.items()
                                     if k in bad}},
                         ensure_ascii=False, indent=1, default=str))
        return 1
    if args.probes_only:
        print(json.dumps({"status": "PROBES-OK",
                          "sections": {k: {"pass": v["pass"]}
                                       for k, v in results.items()},
                          "pit": f"{results['pit_probe']['passed']}/"
                                 f"{results['pit_probe']['total']}",
                          "fee": f"{results['fee_golden']['passed']}/"
                                 f"{results['fee_golden']['total']}"},
                         ensure_ascii=False, indent=1))
        return 0

    # ---- 绑定与文件 ------------------------------------------------------ #
    man_path = REPO / pre["tests"]["manifest_path"]
    man = json.loads(man_path.read_text(encoding="utf-8"))
    run_log = man_path.parent / man["log_path"]
    proto_sha = _sha_file(PROTO_JSON)
    head = _git("rev-parse", "HEAD")

    src_files = ["execution_schema.py", "execution_rates.py",
                 "execution_core.py", "execution_evidence.py",
                 "execution_metrics.py", "execution_authorization.py"]
    test_files = ["test_execution_core.py", "test_execution_c2_gates.py",
                  "test_execution_c3_gates.py", "test_execution_p1_gates.py"]
    bindings: dict[str, str] = {
        "protocol_id": "certalpha_execution_cost_v1_1",
        "protocol_sha256": proto_sha,
        "git_head": head,
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty_at_build": "false" if _git("status", "--porcelain") == ""
        else "true",
        "test_manifest_head": man["head_sha"],
        "test_manifest_sha256": _sha_file(man_path),
        "test_run_files": str(man["files"]),
        "test_run_passed": str(man["passed"]),
        "test_run_total": str(man["total"]),
        "test_run_dirty": str(man["dirty"]).lower(),
        "inventory_sha256": man["inventory_sha256"],
        "requirements_lock_sha256": man["requirements_lock_sha256"],
        "python_version": platform.python_version(),
        "preflight_sha256": _sha_file(PREFLIGHT),
        "runbook_sha256": _sha_file(REPO / "docs" /
                                    "execution_candidate_runbook_v1.md"),
        "input_template_sha256": _sha_file(
            REPO / "docs" / "execution_input_manifest_template_v1.1.json"),
        "outer_loader_calls": "0",
        "holdout_loader_calls": "0",
        "final_loader_calls": "0",
        "real_outer_results": "NONE",
        "holdout_final": "SEALED",
        "batch5_consumed": "false",
        "g16": "RED-EXPECTED",
        "c5_reselect": "NOT-STARTED",
        "generated_at_utc": NOW,
        "generator": "scripts/build_execution_evidence.py",
    }
    for n in src_files:
        bindings[f"src_{n}"] = _sha_file(REPO / "certalpha" / n)
    for script in ("build_execution_preflight.py", "build_execution_evidence.py"):
        bindings[f"src_{script}"] = _sha_file(REPO / "scripts" / script)
    for n in test_files:
        bindings[f"test_{n}"] = _sha_file(REPO / "tests" / n)

    probes = results["pit_probe"]
    index = {
        "schema": "execution-evidence-index-v1",
        "name": PACK_NAME,
        "generated_at_utc": NOW,
        "generator": "scripts/build_execution_evidence.py",
        "binds": {
            "protocol_sha256": proto_sha,
            "test_manifest_head": man["head_sha"],
            "test_manifest_sha256": bindings["test_manifest_sha256"],
            "git_head": head,
            "preflight_status": pre_status,
        },
        "hash_envelope": "manifest.json (schema execution-evidence-v1) "
                         "持本索引与全部产物 sha256",
        "files": ["protocol.json", "protocol.md", "protocol_sha256.txt",
                  "execution_preflight.json", "test_count.json",
                  "run_all.log", "pit_probe.json", "fee_golden_cases.json",
                  "accounting_golden_cases.json",
                  "capacity_monotonicity.json",
                  "atomic_publish_test.json", "evidence_manifest.json"],
        "loader_calls": {"outer": 0, "holdout": 0, "final": 0},
        "sections": {
            "pit_probe": {"pass": probes["pass"],
                          "probes": f"{probes['passed']}/{probes['total']}"},
            "fee_golden": {"pass": results["fee_golden"]["pass"],
                           "cases": f"{results['fee_golden']['passed']}/"
                                    f"{results['fee_golden']['total']}"},
            "accounting": {"pass": results["accounting"]["pass"]},
            "capacity": {"pass": results["capacity"]["pass"],
                         "checks": f"{sum(c['pass'] for c in results['capacity']['checks'])}/"
                                   f"{len(results['capacity']['checks'])}"},
            "atomic": {"pass": results["atomic"]["pass"],
                       "checks": f"{sum(c['pass'] for c in results['atomic']['checks'])}/"
                                 f"{len(results['atomic']['checks'])}"},
        },
        "flags": {"outer_execution": "NOT-AUTHORIZED",
                  "real_outer_results": "NONE", "batch5": "NOT-CONSUMED",
                  "g16": "RED-EXPECTED", "c5": "NOT-STARTED",
                  "model_retrained": False},
    }

    files = {
        "protocol.json": PROTO_JSON.read_bytes(),
        "protocol.md": PROTO_MD.read_bytes(),
        "protocol_sha256.txt": (
            f"protocol_id=certalpha_execution_cost_v1_1\n"
            f"sha256={proto_sha}\n").encode(),
        "execution_preflight.json": PREFLIGHT.read_bytes(),
        "test_count.json": man_path.read_bytes(),
        "run_all.log": run_log.read_bytes(),
        "pit_probe.json": (json.dumps(probes, ensure_ascii=False, indent=1,
                                      default=str) + "\n").encode(),
        "fee_golden_cases.json": (json.dumps(results["fee_golden"],
                                             ensure_ascii=False, indent=1)
                                  + "\n").encode(),
        "accounting_golden_cases.json": (
            json.dumps(results["accounting"], ensure_ascii=False, indent=1,
                       default=str) + "\n").encode(),
        "capacity_monotonicity.json": (
            json.dumps(results["capacity"], ensure_ascii=False, indent=1)
            + "\n").encode(),
        "atomic_publish_test.json": (
            json.dumps(results["atomic"], ensure_ascii=False, indent=1)
            + "\n").encode(),
        "evidence_manifest.json": (json.dumps(index, ensure_ascii=False,
                                              indent=1) + "\n").encode(),
    }

    state = ee.publish_evidence(args.out_root, PACK_NAME, files, bindings)
    issues = ee.verify_evidence(args.out_root, PACK_NAME)
    if issues:
        print(json.dumps({"status": "FAIL", "verify_issues": issues},
                         ensure_ascii=False, indent=1))
        return 1
    print(json.dumps({
        "status": "PUBLISHED" if state == "published" else "UNCHANGED",
        "pack": str(args.out_root / PACK_NAME),
        "files": len(files),
        "bindings": len(bindings),
        "bound_run": {"head": man["head_sha"], "passed": man["passed"],
                      "total": man["total"]},
        "git_head": head,
        "verify": "PASS",
        "pit": f"{probes['passed']}/{probes['total']}",
        "fee": f"{results['fee_golden']['passed']}/"
               f"{results['fee_golden']['total']}",
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
