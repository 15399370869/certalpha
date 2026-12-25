# -*- coding: utf-8 -*-
"""theory_guided_arms — 令文 §九 搜索侧接线的可运行入口 (确定性, 零 LLM)。

读 `hypothesis_registry.jsonl` (paper_miner 闸门产出的理论标签登记表) →
`factor_search.theory_policy.TheoryPolicy` →
  1) 打印臂标签 (字段族/算子族) 与 mine 池准入/拒绝理由;
  2) 打印 bandit 理论先验向量 (字段族证据密度 → 加性先验);
  3) 用 bandit 在该池内选下一批值得尝试的臂 (含跨池泄漏拦截回执)。

用法:
  .venv/Scripts/python.exe scripts/theory_guided_arms.py --registry <登记表.jsonl> \
      [--pool mine|sandbox|both] [--k 3] [--batch 1] \
      [--mine-budget 20] [--sandbox-budget 50] [--prior-beta 0.5] [--out 报告.json]

退出码: 0=正常; 3=mine 池空 (文献无 VERIFIED 证据, fail-closed, 无可配 mine 预算的臂);
        1=输入错误。
边界: 本脚本只做预算归属与池准入, 不产生任何有效性结论 (§十)。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from certalpha.factor_search import dsl  # noqa: E402
from certalpha.factor_search.bandit import ContextualThompson  # noqa: E402
from certalpha.factor_search.theory_policy import (  # noqa: E402
    TheoryPolicy, all_arm_tags, load_registry)

FIXTURE_PREFIX = "constructed://"


def _is_fixture_row(r: dict) -> bool:
    return str(r.get("url") or "").startswith(FIXTURE_PREFIX)


def build_report(rows: list, bad: int, *, mine_budget: int, sandbox_budget: int,
                 prior_beta: float, k: int, batch: int, pools: list) -> dict:
    policy = TheoryPolicy(rows, mine_budget=mine_budget,
                          sandbox_budget=sandbox_budget, prior_beta=prior_beta)
    priors = policy.prior_vector()
    bandit = ContextualThompson(dsl.N_ARMS, n_batches=max(batch + 1, 2),
                                seed=42, theory_prior=priors)
    out = {
        "registry": {"n_rows": len(rows), "n_malformed": bad,
                     "n_fixture_rows": sum(1 for r in rows if _is_fixture_row(r))},
        "arm_tags": all_arm_tags(),
        "policy": policy.summary(),
        "theory_prior": {dsl.ARMS[i]["name"]: priors[i] for i in range(dsl.N_ARMS)},
        "selections": [],
        "boundary": "本报告只做预算归属与池准入, 不含任何有效性结论 (§十)",
    }
    for pool in pools:
        sel = policy.select_arms(bandit, k, batch, pool)
        sel["guard_receipts"] = [
            policy.guard(a["arm_name"], pool, "VERIFIED_THEORY_CANDIDATE")
            for a in sel["arms"]]
        out["selections"].append(sel)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="§九 搜索侧理论标签接线 (确定性)")
    ap.add_argument("--registry", required=True, help="hypothesis_registry.jsonl")
    ap.add_argument("--pool", default="both", choices=("mine", "sandbox", "both"))
    ap.add_argument("--k", type=int, default=3, help="每池取 top-k 臂")
    ap.add_argument("--batch", type=int, default=1, help="批次序号 (bandit 上下文)")
    ap.add_argument("--mine-budget", type=int, default=20)
    ap.add_argument("--sandbox-budget", type=int, default=50)
    ap.add_argument("--prior-beta", type=float, default=0.5)
    ap.add_argument("--out", default="", help="报告写入路径 (JSON)")
    args = ap.parse_args(argv)

    try:
        rows, bad = load_registry(args.registry)
    except OSError as e:
        print(f"[theory_arms] 登记表读取失败 fail-closed: {e}", file=sys.stderr)
        return 1
    pools = ["mine", "sandbox"] if args.pool == "both" else [args.pool]
    rep = build_report(rows, bad, mine_budget=args.mine_budget,
                       sandbox_budget=args.sandbox_budget,
                       prior_beta=args.prior_beta, k=args.k, batch=args.batch,
                       pools=pools)

    if rep["registry"]["n_fixture_rows"]:
        print(f"[theory_arms] ⚠ 登记表含 {rep['registry']['n_fixture_rows']} 条"
              f"构造样例行 (url 前缀 {FIXTURE_PREFIX}) — 非真实文献证据, "
              f"仅用于演示分派逻辑")
    print(f"[theory_arms] 登记行 {len(rows)} (坏行 {bad}) | "
          f"字段族证据 {json.dumps(rep['policy']['evidence_by_field'], ensure_ascii=False)}")
    print(f"[theory_arms] mine 准入 {len(rep['policy']['mine_allowlist'])} 臂 / "
          f"拒绝 {len(rep['policy']['mine_denied'])} 臂")
    for pool_sel in rep["selections"]:
        print(f"\n== {pool_sel['pool']} 池 batch={pool_sel['batch']} "
              f"(准入 {pool_sel['n_allowed']} / 拒 {pool_sel['n_denied']}) ==")
        for a in pool_sel["arms"]:
            print(f"  ✓ {a['arm_name']:<20s} {a['field_family']:<12s} "
                  f"{a['operator_family']:<12s} score={a['score']:<8.4f} "
                  f"prior={a['theory_prior']:<6.2f} | {a['reason']}")
        for d in pool_sel["denied"][:3]:
            print(f"  ✗ {d['arm_name']:<20s} {d['field_family']:<12s} | {d['reason']}")
        if len(pool_sel["denied"]) > 3:
            print(f"  … 其余 {len(pool_sel['denied']) - 3} 臂同因被拒")
        receipts = pool_sel["guard_receipts"]
        print(f"  跨池回执: {json.dumps(receipts, ensure_ascii=False)}")

    if args.out:
        Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
        print(f"\n[theory_arms] 报告写入 {args.out}")

    if "mine" in pools and not rep["policy"]["mine_allowlist"]:
        print("\n[theory_arms] mine 池为空 → fail-closed: 文献无 VERIFIED 证据的方向"
              "不占 mine 预算 (全部可落沙盒)")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
