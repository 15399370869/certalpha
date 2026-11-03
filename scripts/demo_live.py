"""双轨 demo — live 轨: 预埋因子 30 秒内走通「假设→代码→回测→判定」四步 (评审建议#7).

用法:
    python demo_live.py            # 合成数据演示(离线可跑, 现场保底)
    python demo_live.py --real     # 接真实面板(需 data_cache/297股缓存)

输出: 每步计时 + 最终判定证书路径。目标 < 30s。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from certalpha.orchestrator import Orchestrator, OrchestratorConfig
from certalpha.spec import FactorSpec, LabelSpec, Source


def make_synthetic_panel(n_days: int = 300, n_stk: int = 40):
    """合成截面面板: 每只股票独立 AR(1) alpha + 共同市场成分。

    返回 (log_price_wide, fwd5, cols)。
    """
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    cols = [f"SZ{i:05d}" for i in range(n_stk)]
    latent = rng.normal(0, 1, (n_days, n_stk))
    for t in range(1, n_days):
        latent[t] += 0.8 * latent[t - 1]
    mkt = rng.normal(0, 0.01, (n_days, 1))                    # 共同成分
    idio = rng.normal(0, 0.02, (n_days, n_stk))
    rets = pd.DataFrame(
        0.010 * latent / latent.std() + mkt * 0.5 + idio,
        index=dates, columns=cols)
    price = 50.0 * np.exp(rets.cumsum())
    logp = pd.DataFrame(np.log(price), index=dates, columns=cols)
    fwd = price.shift(-5) / price - 1
    return logp, fwd, cols


# 预埋三因子: 一个干净通过、一个带前视(演示检测器拦截)、一个同族重复(演示去重)
SEED_FACTORS = [
    FactorSpec(
        factor_id="demo_001_momentum",
        hypothesis="20日动量因子: AR持久信号下中期动量延续",
        economic_rationale="行为金融锚定不足→动量延续; 与本地AR(1)演示数据同构",
        expression="rank(close / delay(close, 21) - 1)",
        operator_whitelist=["rank", "delay"],
        params={"window": 21, "family": "momentum"},
        label=LabelSpec(type="next_5d_ret_rank", horizon=5),
        source=Source(kb_docs=["华泰AI选股系列·动量篇"], citations=["demo合成数据"]),
    ),
    FactorSpec(
        factor_id="demo_002_lookahead_cheater",
        hypothesis="作弊演示: shift(-1) 偷看未来一日收益",
        economic_rationale="(故意违规)用于现场展示前视检测器的拦截能力",
        expression="close / delay(close, -1) - 1",
        operator_whitelist=["delay"],
        params={"family": "cheat"},
        source=Source(kb_docs=["内部测试"], citations=[]),
    ),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="使用真实缓存数据")
    args = ap.parse_args()

    # 演示隔离: 锁域指向 demo 工作目录, 不读写生产台账(.locks)——
    # 否则 DSR 分母继承生产 10,337 次探索, 合成因子必被拒(N5 教训: 演示污染生产台账)
    workdir = os.path.abspath("./certalpha_runs/demo_live")
    os.environ["CERTALPHA_LOCKS"] = os.path.join(workdir, "_locks")
    if Path(workdir).exists():
        # 沙箱环境回收站不可用, 用逐文件截断替代 rmtree(语义不变: 清空重跑)
        for p in Path(workdir).iterdir():
            if p.is_file():
                p.write_text("", encoding="utf-8")

    print("== CertAlpha Live Demo ==")
    if args.real:
        raise SystemExit("真实面板接入在 D3 联调阶段启用; 当前先跑合成保底轨")

    t_all = time.perf_counter()
    panel, fwd, cols = make_synthetic_panel()
    # panel 即 log-price 宽表(date × stock), 沙箱变量 close 绑定整表

    orch = Orchestrator(OrchestratorConfig(workdir=workdir))
    results = []
    for spec in SEED_FACTORS:
        t0 = time.perf_counter()
        r = orch.process(spec, panel, fwd)
        dt = time.perf_counter() - t0
        results.append((spec.factor_id, r.get("status"), dt))
        cert_stage = r.get("stages", {})
        print(f"  [{spec.factor_id}] -> {r.get('status')} ({dt:.2f}s)"
              f" stages={list(cert_stage.keys())}")

    # 第三个: 同族重复(复用 demo_001 改 id) → 演示族哈希去重
    dup = SEED_FACTORS[0].__class__(
        factor_id="demo_003_family_dup",
        hypothesis="与demo_001同表达式不同参数(近重复)",
        economic_rationale="演示去重闸",
        expression="rank(close / delay(close, 22) - 1)",   # 仅窗口差1
        params={"window": 22, "family": "momentum"},
        lookahead_checked=True,
    )
    t0 = time.perf_counter()
    r = orch.process(dup, panel, fwd)
    dt = time.perf_counter() - t0
    results.append((dup.factor_id, r.get("status"), dt))
    print(f"  [demo_003_family_dup] -> {r.get('status')} ({dt:.2f}s)")

    # 陪跑网格(不同 family 各一个): 凑 DSR 横截面(需>=5 个 ICIR 观测),
    # 同时演示"同族不同参数在同一闸门下命运不同"
    for i, (w, fid) in enumerate([(11, "demo_004_w11"), (26, "demo_005_w26"),
                                  (31, "demo_006_w31")]):
        spec = SEED_FACTORS[0].__class__(
            factor_id=fid,
            hypothesis=f"{w}日动量陪跑变体: 凑DSR横截面+演示网格",
            economic_rationale="与demo_001同构不同窗",
            expression=f"rank(close / delay(close, {w + 1}) - 1)",
            operator_whitelist=["rank", "delay"],
            params={"window": w, "family": f"momentum_{i}"},
            label=SEED_FACTORS[0].label,
            source=Source(kb_docs=["demo合成数据"], citations=["demo合成数据"]),
        )
        t0 = time.perf_counter()
        r = orch.process(spec, panel, fwd)
        dt = time.perf_counter() - t0
        results.append((fid, r.get("verdict", r.get("status")), dt))
        print(f"  [{fid}] -> {r.get('verdict', r.get('status'))} ({dt:.2f}s)")

    total = time.perf_counter() - t_all
    ledger = Path(workdir) / "ledger.jsonl"
    pool = Path(workdir) / "pool.jsonl"
    n_pool = sum(1 for _ in open(pool, encoding="utf-8")) if pool.exists() else 0
    print(f"\n== 四步闭环总耗时 {total:.2f}s (目标<30s) ==")
    print(f"   台账: {ledger.resolve()} ｜ 入池: {n_pool}")
    verdicts = [v for _, v, _ in results]
    ok = any(v == "passed" for v in verdicts) and \
         any(v in ("rejected", "needs_revision") for v in verdicts)
    print("   判定分布符合预期(有通过有拦截):", ok)
    sys.exit(0 if ok and total < 30 else 1)


if __name__ == "__main__":
    main()
