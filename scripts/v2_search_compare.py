# -*- coding: utf-8 -*-
"""v2_search_compare — 多种子搜索对照 runner CLI (裁定顺序第7项)。

【命名边界 — 审计2026-10-11 P0 更名】本 CLI 是 **v1 mine 层探索性 pilot**:
  - 协议绑定: factor_lab_protocol_v1.json (mine 层预算/阈值), 不是 v2 正式协议;
  - 默认 mode = "exploratory_mine_only" (原名 "full" 已废除, 禁止再称"正式/full");
  - 默认 3 种子 × 单折 × 预算120/策略, 五策略 (含探索性 E) — 与
    factor_lab_validation_protocol_v2.json 的预注册 (16种子×4折×480、A-D、
    32负对照) **不是同一件事**; v2 正式 campaign 从未运行, status 仍为
    draft_not_runnable;
  - 结果只可表述为"mine 层探索性方向差异", 不得写成有效性/精度结论。
v2 正式入口 = --campaign-v2: 只读 v2 协议钉表, fail-closed 拒绝启动
(status≠runnable / 冻结件缺 / 步骤3全链未实现 / 任何 CLI 覆盖 → exit 3)。

五策略 (裁定原文顺序, A 必留基线):
  A 分层随机 / B 规则网格 / C TPE-only / D Contextual Thompson+TPE / E 受限 DSL GP
公平性: 同 DSL、同预算、同种子、同 mine 闸门、同负对照; 判定路径与 fl_v1 一致
(static_check → 4池+活动查重 → certify 前视 → FEv.evaluate(mine) → gates_mine →
mine_reward); select/outer 由冻结下游脚本以同一配置处理全部 campaign。

用法 (pilot 预算/协议阈值只从 factor_lab_protocol_v1.json 读, CLI 不可覆盖阈值):
  python scripts/v2_search_compare.py --selftest      # 合成评估器自检 (不碰真实数据)
  python scripts/v2_search_compare.py --smoke         # 真数据冒烟 (预算5%, mode=smoke)
  python scripts/v2_search_compare.py                 # 探索性 pilot (mode=exploratory_mine_only)
  python scripts/v2_search_compare.py --campaign-v2   # v2 正式协议入口 (当前必拒 exit 3)
可选 (仅 pilot): --strategies A_stratified_random,B_rule_grid,...  --seeds 42,43,44
      --fold 4  --neg-control none|input|label  --neg-seed 7  --out <dir>
      (--campaign-v2 下任何此类 CLI 覆盖一律拒绝)
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
CHAIN_P = REPO / "scripts" / "v2_campaign_chain.py"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from certalpha.factor_search import dsl  # noqa: E402
from certalpha.factor_search.canonicalize import canonicalize  # noqa: E402
from certalpha.factor_search.v2_arms import STRATEGIES, dsl_fingerprint  # noqa: E402
from certalpha.factor_search.v2_runner import run_comparison  # noqa: E402
from certalpha.factor_search.static_checks import (build_probe_context,  # noqa: E402
                                                   certify, static_check)
from certalpha.factor_search.reward import (  # noqa: E402
    RunningZ, blocked_inner_oos_quality, gates_mine, mine_reward, stability,
)
from certalpha.factor_search.semantic_dedup import behavior_sample_sha256  # noqa: E402

PROTOCOL_P = REPO / "profiles/pku_certalpha/factor_lab_protocol_v1.json"
# v2 正式预注册协议 (审计2026-10-11 P0): campaign 入口只读它; status 当前 = draft_not_runnable
PROTOCOL_V2_P = REPO / "profiles/pku_certalpha/factor_lab_validation_protocol_v2.json"
SMOKE_SCALE = 0.05
# 命名契约 (审计2026-10-11 P0): "full" 语义废除 — 默认即探索性 mine 层 pilot
MODE_PILOT = "exploratory_mine_only"
DIR_SLUG = {"smoke": "smoke", MODE_PILOT: "pilot", "selftest_synthetic": "selftest"}


def sha16(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def git_head() -> str:
    """当前源码 commit。云端归档包 (无 .git) 回退读打包时钉入的 .SOURCE_COMMIT
    — 该文件内容 = 打包机本地 HEAD (真值), 不是云上重建仓的伪造 sha。"""
    import subprocess
    try:
        r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=30)
        if r.returncode == 0 and (r.stdout or "").strip():
            return (r.stdout or "").strip()
    except Exception:
        pass
    sc = REPO / ".SOURCE_COMMIT"
    try:
        if sc.exists():
            v = sc.read_text(encoding="utf-8").strip()
            if v:
                return v
    except Exception:
        pass
    return "unknown"


# ── 合成评估器 (selftest 专用; metrics.synthetic=true, 不冒充真实度量) ─────────
def synthetic_evaluator(state, arm_i, params, expr=None) -> dict:
    # expr: E 策略的 AST 子覆盖 (裁定第8项); 其余策略恒 None → 走模板 build
    expr = expr or dsl.build(dsl.ARMS[arm_i]["name"], params)
    try:
        canon = canonicalize(expr)
    except ValueError:
        canon = expr
    ch = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    if canon in state["dup_seen"]:
        return {"evaluated": False, "passed": False, "reward": None,
                "status": "static_rejected",
                "rejection_reason": f"duplicate_of:{state['dup_seen'][canon]}",
                "expression": expr, "canonical": canon, "canonical_hash": ch[:16]}
    state["dup_seen"][canon] = f"{state['strategy']}:seed{state['seed']}"
    h = int(ch[:8], 16)
    ic = ((h % 2001) - 1000) / 100000.0
    icir = abs(ic) * 60 + (h % 11) / 100.0
    passed = abs(ic) >= 0.006 and (h % 5) != 0
    reward = round(6.0 * ic + icir / 10.0 - (0.0 if passed else 0.5), 5)
    return {"evaluated": True, "passed": passed, "reward": reward, "z_ic": 0.0,
            "status": "mine_passed" if passed else "mine_rejected",
            "rejection_reason": None if passed else "synthetic_gate",
            "expression": expr, "canonical": canon, "canonical_hash": ch[:16],
            "complexity": expr.count("(") + 1, "depth": 2, "stability": 0.5,
            "metrics": {"ic_mean": round(ic, 6), "icir": round(icir, 4),
                        "coverage": 1.0, "n_days": 1000, "turnover": 0.1,
                        "max_abs_corr_incumbent": 0.2, "novelty": 0.8,
                        "p_value": round(0.5 * math.erfc(icir / math.sqrt(2.0)), 8),
                        "p_value_method": "synthetic_selftest_only",
                        "synthetic": True}}


# ── 真实评估器 (与 fl_v1 attempt() 同路径) ────────────────────────────────────
def make_real_evaluator(fc, probe, p_sha, data_hash_k, gates_ref):
    mine_positions = np.asarray(fc.mine_eval, dtype=int)
    n_sample_days = min(64, len(mine_positions))
    sample_offsets = np.linspace(
        0, len(mine_positions) - 1, n_sample_days, dtype=int)
    behavior_index = fc.idx[mine_positions[np.unique(sample_offsets)]]
    mine_density = fc.close.loc[behavior_index].notna().sum(axis=0)
    behavior_columns = list(sorted(
        fc.close.columns,
        key=lambda code: (-int(mine_density.get(code, 0)), str(code)))[:60])
    behavior_sample_id = f"fold{int(fc.k)}_mine_behavior_v1"
    behavior_sha = behavior_sample_sha256(
        behavior_index, behavior_columns, data_version=str(data_hash_k))

    def ev(state, arm_i, params, expr=None) -> dict:
        arm = dsl.ARMS[arm_i]
        # expr: E 策略的 AST 子覆盖 (第8项); 其余策略恒 None → 模板 build (与 fl_v1 同)
        expr = expr or dsl.build(arm["name"], params)
        sc = static_check(expr)
        if not sc["ok"]:
            return {"evaluated": False, "passed": False, "reward": None,
                    "status": "static_rejected", "rejection_reason": sc["reason"]}
        canon, chash = sc.get("canonical"), sc.get("canonical_hash")
        if canon in state["dup_seen"]:
            return {"evaluated": False, "passed": False, "reward": None,
                    "status": "static_rejected",
                    "rejection_reason": f"duplicate_of:{state['dup_seen'][canon]}",
                    "expression": expr, "canonical": canon, "canonical_hash": chash,
                    "complexity": sc.get("complexity"), "depth": sc.get("depth")}
        state["dup_seen"][canon] = f"{state['strategy']}:seed{state['seed']}"
        cert = certify(expr, probe)
        if not cert["ok"]:
            err = cert.get("error")
            return {"evaluated": False, "passed": False, "reward": None,
                    "status": "lookahead_rejected",
                    "rejection_reason": (f"verdict={cert['verdict']} "
                                         f"kinds={cert['violations']}"
                                         + (f" error={str(err)[:160]}" if err
                                            and not cert["violations"] else "")),
                    "expression": expr, "canonical": canon, "canonical_hash": chash,
                    "complexity": sc.get("complexity"), "depth": sc.get("depth")}
        import pku_factor_evaluate as FEv
        # Candidate-wise HAC p-values are retained for campaign-wide BH-FDR.
        # The daily IC series is used locally and removed before JSONL writing.
        m = FEv.evaluate(fc, expr, int(params["direction"]), "mine", want_daily=True)
        daily_ic = pd.Series(m.pop("ic_daily", {}), dtype=float).dropna()
        inner = blocked_inner_oos_quality(daily_ic.to_numpy())
        m["inner_oos_quality"] = inner.get("quality")
        m["inner_oos_audit"] = inner
        from certalpha.holdout import _hac_se
        if len(daily_ic) >= 20:
            hac_se = float(_hac_se(daily_ic))
            if math.isfinite(hac_se) and hac_se > 0:
                z_hac = float(daily_ic.mean() / hac_se)
                # One-sided H0: oriented mean RankIC <= 0.
                m["p_value"] = float(0.5 * math.erfc(z_hac / math.sqrt(2.0)))
                m["z_hac"] = z_hac
                m["p_value_method"] = "one_sided_newey_west_hac"
        nan = lambda v: (0.0 if not isinstance(v, float) or v != v else v)  # noqa: E731
        stab = stability(nan(m["pos_month_share"]), nan(m["worst_month_ic"]),
                         nan(m["state_consistency"]))
        to = m["turnover"] if m["turnover"] == m["turnover"] else 1.0
        ic = nan(m["ic_mean"])
        icir = nan(m["icir"])
        passed, fails = gates_mine(True, m["coverage"], m["n_days"], ic, icir, to, stab)
        z = state["rz"].z(ic)
        reward = mine_reward(ic, icir, stab, m["novelty"], to,
                             int(sc.get("complexity") or 0), z)
        behavior_output = (fc.values(expr).loc[behavior_index, behavior_columns]
                           * int(params["direction"]))
        return {"evaluated": True, "passed": bool(passed), "reward": round(float(reward), 5),
                "z_ic": round(float(z), 4), "stability": round(float(stab), 5),
                "status": "mine_passed" if passed else "mine_rejected",
                "rejection_reason": (";".join(fails) or None),
                "expression": expr, "canonical": canon, "canonical_hash": chash,
                "expression_hash": cert.get("expression_hash"),
                "complexity": sc.get("complexity"), "depth": sc.get("depth"),
                "_behavior_output": behavior_output,
                "_behavior_sample_id": behavior_sample_id,
                "_behavior_sample_sha256": behavior_sha,
                "metrics": {k: (None if (isinstance(v, float) and v != v) else v)
                            for k, v in m.items()}}
    return ev


# ── v2 正式 campaign 入口闸 (审计2026-10-11 关闭顺序 1-2) ──────────────────────
def campaign_v2_gate(cli_overrides: dict) -> int:
    """钉表只读自 v2 协议, fail-closed: 任一原因不满足即拒绝启动 (exit 3)。

    拒绝原因 (任一即拒, 全部打印):
      1. status != "runnable"  (当前 draft_not_runnable — 协议自带禁跑语义);
      2. frozen_guard 缺件: model_freeze.json + alpha/fold1..4_selected.json
         (协议原文: missing file is fatal);
      3. 步骤3 全链 (32负对照调度/select/outer/配对统计) 未实现 — 实现前永拒;
      4. 任何 CLI 覆盖 (--seeds/--fold/--strategies/...): 参数只读自协议, 禁止覆盖;
      5. 与 --smoke/--selftest 互斥组合。
    返回 0 只在全部满足时; 今天必然返回 3。钉表与原因均打印, 便于审计核对。
    """
    pr = json.loads(PROTOCOL_V2_P.read_text(encoding="utf-8"))
    sd, sc = pr.get("decision", {}), pr.get("shared_controls", {})
    seed_list = list(sd.get("seed_list", []))
    folds = list(sc.get("folds", []))
    budget = sc.get("trial_budget_per_strategy_fold_seed")
    strategies = list(sc.get("strategies", []))
    pins = {"protocol": pr.get("protocol"), "status": pr.get("status"),
            "n_seeds": sd.get("n_seeds"), "seed_list": seed_list,
            "folds": folds, "budget_per_strategy_fold_seed": budget,
            "strategies": strategies, "batching": sc.get("batching"),
            "negative_controls": (f"{len(seed_list)} seeds x fold1 x D x "
                                  f"2 shuffles (label+input) = {2 * len(seed_list)} runs"),
            "source": "factor_lab_validation_protocol_v2.json (只读, 不可 CLI 覆盖)"}
    print("[v2-campaign] 预注册钉表: " + json.dumps(pins, ensure_ascii=False,
                                                     default=str))
    reasons = []
    if pr.get("status") != "runnable":
        reasons.append(f"status={pr.get('status')!r} != 'runnable' — draft_not_runnable "
                       "协议禁止任何正式 campaign 启动 (审计P0/协议自带语义)")
    fz_root = REPO / "certalpha_runs" / "pku_ml" / "pku_oof_v1"
    missing = [p for p in [fz_root / "model_freeze.json"]
               + [fz_root / "alpha" / f"fold{k}_selected.json" for k in (1, 2, 3, 4)]
               if not p.exists()]
    if missing:
        reasons.append("frozen_guard 缺件 (missing is fatal): " +
                       ", ".join(str(p.relative_to(REPO)) for p in missing))
    chain_p = REPO / "scripts" / "v2_campaign_chain.py"
    if not chain_p.exists():
        reasons.append("步骤3 全链未实现 (scripts/v2_campaign_chain.py 缺席): "
                       "32负对照调度/select/outer/配对统计未接线 — 实现前本入口永拒")
    if cli_overrides:
        reasons.append("CLI 覆盖被钉死拒绝 (参数只读自协议): " +
                       ", ".join(f"--{k}={v}" for k, v in sorted(cli_overrides.items())))
    if reasons:
        for i, r in enumerate(reasons, 1):
            print(f"[v2-campaign][REFUSED {i}/{len(reasons)}] {r}")
        print("[v2-campaign] 允许表述: 仅修复与研究性试跑; 禁止宣称 AI 搜索有效 / "
              "进入 select/outer/holdout (v2 release_gates.prohibited_claim_before_gates)")
        print(json.dumps({"status": "refused", "exit": 3, "reasons": reasons,
                          "pins": pins}, ensure_ascii=False, default=str))
        return 3
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="合成评估器自检 (不碰数据)")
    ap.add_argument("--smoke", action="store_true", help="真数据冒烟, 预算5%%, mode=smoke")
    ap.add_argument("--campaign-v2", action="store_true",
                    help="v2 正式协议入口: 只读钉表, fail-closed (当前 draft_not_runnable 必拒)")
    # CLI 覆盖哨兵 (None = 未显式传参): campaign 模式据此判定"覆盖被钉死"
    ap.add_argument("--strategies", default=None)
    ap.add_argument("--seeds", default=None, help="pilot 默认 42,43,44 / smoke=42; campaign 禁用")
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--neg-control", choices=["none", "input", "label"], default=None)
    ap.add_argument("--neg-seed", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=None, help="并行 worker (仅 --campaign-v2)")
    args = ap.parse_args()

    overrides = {k: getattr(args, k) for k in
                 ("strategies", "seeds", "fold", "neg_control", "neg_seed")
                 if getattr(args, k) is not None}
    if args.campaign_v2:
        if args.smoke or args.selftest:
            overrides["mutual_exclusion"] = "smoke/selftest"
        rc = campaign_v2_gate(overrides)
        if rc != 0:
            sys.exit(rc)
        # gate 通过 — 分发到 scripts/v2_campaign_chain.py (正式入口)
        import subprocess
        cc_ver = "v2-rebuilt-1"
        chain_argv = [sys.executable, str(CHAIN_P), "--neg-mine"]
        if args.out:
            chain_argv += ["--out", args.out]
        if getattr(args, "workers", None):
            chain_argv += ["--workers", str(args.workers)]
        print(f"[v2-campaign] 闸门通过 → 分发至 v2_campaign_chain (版本 {cc_ver})")
        sys.exit(subprocess.call(chain_argv))

    proto = json.loads(PROTOCOL_P.read_text(encoding="utf-8"))
    p_sha = sha16(PROTOCOL_P)
    from certalpha.factor_search import static_checks as SC
    assert dsl.N_ARMS == len(proto["dsl"]["arms"]), "协议臂数≠DSL"
    assert SC.MAX_DEPTH == proto["dsl"]["max_depth"], "深度上限协议≠静态检查"
    B = proto["budget_per_fold"]
    mine_total, cold0, bs = B["mine_total"], B["cold_start"], B["batch_size"]
    n_batches = B["search_batches"]
    top_arms = proto["bandit"]["top_arms_per_batch"]
    gates_ref = proto["gates_mine"]

    strategies = (tuple(x.strip() for x in args.strategies.split(",") if x.strip())
                  if args.strategies else tuple(STRATEGIES))
    if args.seeds:
        seeds = tuple(int(x) for x in args.seeds.split(","))
    else:
        seeds = (42,) if (args.smoke or args.selftest) else (42, 43, 44)
    fold = args.fold if args.fold is not None else 4
    neg_kind = args.neg_control or "none"
    neg_seed_v = args.neg_seed if args.neg_seed is not None else 7

    if args.selftest:
        budget, cold, mode = 60, 20, "selftest_synthetic"
        out = Path(args.out) if args.out else Path(
            __import__("tempfile").mkdtemp(prefix="v2_selftest_"))
        ev, data_hash = synthetic_evaluator, "synthetic"
        prior, neg = (), {"kind": "none", "seed": None}
        scope_universe = "synthetic_selftest_only"
        scope_date_range = "synthetic_1000_observations"
        print("[v2] selftest: 合成评估器 (metrics.synthetic=true, 非真实度量)")
    else:
        import tempfile
        import pku_factor_evaluate as FEv
        scale = SMOKE_SCALE if args.smoke else 1.0
        budget = max(int(round(mine_total * scale)), 6)
        cold = min(int(round(cold0 * scale)), budget - 1)
        mode = "smoke" if args.smoke else MODE_PILOT
        neg = {"kind": neg_kind,
               "seed": (neg_seed_v if neg_kind != "none" else None)}
        print(f"[v2] mode={mode} budget={budget} cold={cold} seeds={seeds} "
              f"fold={fold} neg={neg}")
        t0 = time.time()
        close, lim, y5, valid, tradable, panel, vol_ter = FEv.build_global(
            label_shuffle_seed=(neg["seed"] if neg["kind"] == "label" else None),
            input_shuffle_seed=(neg["seed"] if neg["kind"] == "input" else None))
        data_hash = str(pd_read_data_hash(FEv))
        prior = load_prior_canonicals(FEv)
        fc = FEv.FoldContext(fold, close, lim, y5, valid, tradable, panel,
                             vol_ter, FEv.RUNS / "pku_oof_v1")
        # Do not invent a benchmark name: this path uses the versioned retired_source
        # training mask.  The exact membership is bound by data_hash.
        scope_universe = "pku_csmar_training_mask"
        scope_date_range = [str(fc.s0.date()), str(fc.s1.date())]
        probe = build_probe_context(panel, fc.idx, fc.s1, data_hash)
        ev = make_real_evaluator(fc, probe, p_sha, data_hash, gates_ref)
        out = Path(args.out) if args.out else (
            REPO / "certalpha_runs" / "factor_v2" /
            f"{DIR_SLUG.get(mode, mode)}_f{fold}")
        print(f"[v2] global built {time.time() - t0:.0f}s prior_dup={len(prior)}")

    ctx = {"protocol_sha16": p_sha, "data_hash": str(data_hash), "gates": gates_ref,
           "neg_control": neg, "evaluator_tag": ("synthetic_v1" if args.selftest
                                                else "fl_v1_path@pku_factor_evaluate"),
           "prior_canonicals": prior, "mode": mode, "git_commit": git_head(),
           "universe": scope_universe, "date_range": scope_date_range,
           "holdout_state": {"access_count": 0, "authorized": False},
           "dsl_fingerprint": dsl_fingerprint(),
           # 审计2026-10-11 P0: 报告必须自带 claim 边界, 不可被读成 v2 正式 campaign
           "claim_scope": ("synthetic_mechanism_only" if args.selftest else MODE_PILOT),
           "preregistered_v2_campaign": False,
           "behavior_dedup_required": not args.selftest}
    report = run_comparison(ev, strategies=strategies, seeds=seeds, budget=budget,
                            cold=cold, batch_size=bs, n_batches=n_batches,
                            top_arms=top_arms, out_dir=out, ctx=ctx)
    print(f"[v2] fairness={report['fairness']} mode={report['mode']}")
    for r in report["runs"]:
        st = r["stats"]
        print(f"  {r['strategy']:24s} seed={r['seed']} "
              f"n={st['n_attempts']} pass={st['n_mine_passed']} "
              f"rate={st['pass_rate']} best={st['best_reward']} "
              f"dup={st['n_duplicate']} t={r['elapsed_s']}s")
    print(f"[v2] report: {report['report_path']}")
    sys.exit(0)


def pd_read_data_hash(FEv) -> str:
    import pandas as pd
    return str(pd.read_parquet(FEv.tm.DATA / "factory/candidates.parquet",
                               columns=["data_hash"])["data_hash"].iloc[0])


def load_prior_canonicals(FEv) -> list:
    import pandas as pd
    from certalpha.factor_search.canonicalize import canonicalize as canon_fn
    seen = []
    paths = [FEv.tm.DATA / "factory/candidates.parquet"] + [
        FEv.tm.DATA / f"nested/fold{k}/factory/candidates.parquet" for k in (1, 2, 3)]
    for p in paths:
        if not p.exists():
            continue
        for e in pd.read_parquet(p, columns=["expression"])["expression"]:
            try:
                seen.append(canon_fn(str(e)))
            except ValueError:
                pass
    return seen


if __name__ == "__main__":
    main()
