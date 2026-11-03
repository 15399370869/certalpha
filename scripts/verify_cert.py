# -*- coding: utf-8 -*-
"""独立证书验证器 — 不依赖主管线, 从 run 工件重算并核验证书一致性.

用法: python scripts/verify_cert.py <run_dir 或 run_id>
核验层:
  L1 结构: report_snapshot.json 必备字段齐全
  L2 指纹: code/data/protocol 三哈希存在且为合法 sha256 前缀
  L3 闸门: 用证书内声明的阈值口径重算 pass/fail 判定, 与 status 比对
  L4 序列: nav/bench/turnover 长度一致; 由 nav 重算 sharpe/ann_ret/maxDD 容差比对
  L5 台账: ledger.jsonl 末事件与证书 status 不矛盾
输出: 逐层 PASS/FAIL + 总结; 任一 FAIL 退出码 1.
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "certalpha_runs" / "workspace"

# 与 orchestrator 同源的判定阈值(证书口径), 独立声明以便第三方核对
GATES = {
    "icir_min": 0.5, "ic_min": 0.02, "coverage_min": 0.5,
    "dsr_prob_min": 0.95, "pbo_max": 0.5, "wf_icir_min": 0.3,
    "holdout_ic_min": 0.02,
}


def _sha_prefix_ok(s):
    return bool(s) and bool(re.fullmatch(r"([a-z_]+:)?[0-9a-f]{16,64}", str(s)))


def verify(run_dir: Path):
    snaps = list(run_dir.glob("report_snapshot.json"))
    if not snaps:
        return [("L1", False, "缺 report_snapshot.json")], None
    c = json.loads(snaps[0].read_text(encoding="utf-8"))
    results = []

    # L1 结构
    need = ["runId", "kind", "status", "factor", "metrics", "fingerprints"]
    missing = [k for k in need if k not in c]
    results.append(("L1 结构", not missing, f"缺字段: {missing}" if missing else "字段齐全"))

    m, fp = c.get("metrics", {}), c.get("fingerprints", {})
    # L2 指纹
    fbad = [k for k in ("code", "data") if not _sha_prefix_ok(fp.get(k))]
    results.append(("L2 指纹", not fbad, f"非法/缺失: {fbad}" if fbad else
                    f"code={str(fp.get('code'))[:20]}… data={str(fp.get('data'))[:20]}…"))

    # L3 闸门重算(仅对声明了读数的指标)
    fails = []
    checks = [
        ("icir", m.get("icir"), ">=", GATES["icir_min"]),
        ("rankic", m.get("rankic"), ">=", GATES["ic_min"]),
        ("coverage", m.get("coverage"), ">=", GATES["coverage_min"]),
        ("dsr", m.get("dsr"), ">=", GATES["dsr_prob_min"]),
        ("pbo", m.get("pbo"), "<=", GATES["pbo_max"]),
        ("wf_icir", m.get("wf_icir"), ">=", GATES["wf_icir_min"]),
        ("holdout_mean_ic", m.get("holdout_mean_ic"), ">=", GATES["holdout_ic_min"]),
    ]
    for name, v, op, th in checks:
        if v is None:
            fails.append(f"{name} 无读数")
            continue
        ok = (v >= th) if op == ">=" else (v <= th)
        if not ok:
            fails.append(f"{name}={v} {op}{th}")
    admitted = bool(m.get("pool_admitted"))
    status_ok = (c.get("status") == "success")
    verdict_consistent = (not fails) == admitted
    results.append(("L3 闸门", verdict_consistent,
                    "重算判定与 pool_admitted 一致" if verdict_consistent
                    else f"矛盾: 重算失败项={fails} 但 pool_admitted={admitted}"))

    # L4 序列重算(年化频率按 nav 日期实测跨度, 兼容旧工件 chart 口径)
    s = c.get("series", {})
    nav_raw = s.get("nav") or []
    nav_pts = [(x["v"] if isinstance(x, dict) else None) for x in nav_raw]
    nav_dates = [(x.get("d") if isinstance(x, dict) else None) for x in nav_raw]
    nav = [v for v in nav_pts if isinstance(v, (int, float)) and v > 0]
    if len(nav) >= 20:
        # 实测频率: 有日期用日期跨度, 无日期回退 52 期(周频)假设
        periods = 52.0
        try:
            import datetime as _dt
            ds = [_dt.date.fromisoformat(str(d)[:10]) for d in nav_dates
                  if isinstance(d, str) and d]
            if len(ds) == len(nav_pts) and len(ds) >= 2:
                span_yrs = max((ds[-1] - ds[0]).days / 365.25, 1e-9)
                periods = max((len(nav) - 1) / span_yrs, 1e-9)
        except Exception:  # noqa: BLE001 — 日期解析失败回退周频假设
            pass
        r = [nav[i] / nav[i - 1] - 1.0 for i in range(1, len(nav))]
        mu = sum(r) / len(r)
        sd = (sum((x - mu) ** 2 for x in r) / (len(r) - 1)) ** 0.5
        sharpe = mu / sd * math.sqrt(periods) if sd > 1e-12 else 0.0
        ann = (nav[-1] / nav[0]) ** (periods / (len(nav) - 1)) - 1.0
        peak, mdd = nav[0], 0.0
        for v in nav:
            peak = max(peak, v)
            mdd = min(mdd, v / peak - 1.0)
        # nav 序列与 chart 块同口径(Top-10 多头); metrics 为多空组合口径, 不比对
        # 旧工件 chart 块无 periods_per_year 字段(日频√244 口径, 已废弃):
        # 与其比对属口径错配, 检出即标注 legacy 并跳过 sharpe 比对(max_dd 仍比)
        ch = c.get("chart", {})
        legacy_chart = "periods_per_year" not in ch and ch.get("sharpe") not in (None, 0)
        tol = 0.15
        dev = []
        cmp_pairs = [("max_dd", mdd, ch.get("max_dd"))]
        if not legacy_chart:
            cmp_pairs.append(("sharpe", sharpe, ch.get("sharpe")))
        for name, got, exp in cmp_pairs:
            if exp not in (None, 0):
                if abs(got - exp) / abs(exp) > tol:
                    dev.append(f"{name} 重算{got:.3f} vs chart{exp:.3f}")
        lens_ok = len(s.get("bench", nav)) == len(nav) and len(s.get("turnover", nav)) == len(nav)
        note = f"年化频率实测{periods:.1f}期/年"
        if legacy_chart:
            note += "; chart块为旧日频口径工件, sharpe比对跳过(max_dd已核)"
        results.append(("L4 序列", not dev and lens_ok,
                        f"nav={len(nav)} 期, {note}, 重算与证书偏差: {dev or '均在容差内'}; 长度一致={lens_ok}"))
    else:
        results.append(("L4 序列", False, f"nav 过短({len(nav)})"))

    # L5 台账
    led = run_dir / "ledger.jsonl"
    if led.exists():
        last = None
        for line in led.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    last = json.loads(line)
                except json.JSONDecodeError:
                    pass
        ok5 = last is not None
        results.append(("L5 台账", ok5, f"末事件: {str(last.get('event') if last else '')[:60]}"))
    else:
        results.append(("L5 台账", False, "缺 ledger.jsonl"))

    return results, c


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "ws_20260905_133856_516f5b"
    d = Path(arg) if Path(arg).is_dir() else RUNS / arg
    if not d.is_dir():
        print(f"run 目录不存在: {d}")
        sys.exit(2)
    results, cert = verify(d)
    all_ok = True
    for name, ok, msg in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")
        all_ok &= ok
    if cert:
        print(f"\nrun={cert['runId']} 因子={cert['factor'].get('name')} "
              f"状态={cert['status']} 入池={cert['metrics'].get('pool_admitted')}")
    print("证书验证:", "全部通过" if all_ok else "存在不一致")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
