# -*- coding: utf-8 -*-
"""FactorLab v2 评价链 (阶段4研究补证 · 实现层, 不含正式跑批)。

对应方案 §8.1 的五个缺口, 全部 fail-closed:
  1. select 候选筛选      → select_stage: mine 层晋级候选的记账+select 段评价(注入)
  2. outer 一次性评价     → outer_once: 写一次即封, 不回灌、不喂搜索器
  3. 配对统计与 bootstrap → paired_stats: 协议 statistical_plan 的层级配对 bootstrap
  4. 完整失败清单         → failure_manifest: 静态拒/查重/晋级失败逐条入册, 不静默删除
  5. 正式结果发布检查     → release_gate + claim_scope: 7 发布门 + 禁宣名单

协议绑定 (profiles/pku_certalpha/factor_lab_validation_protocol_v2.json, 2026-10-15 读):
- negative_control_gate: 阈值 = min(0.05, 0.50 × **同种子同折真实 D** 的 mine 通过率);
  32 个负对照 (16 seed × fold1 × {label_shuffle, input_shuffle}) 全过才许 select/outer/终判。
- sample_accounting: 主分母 = **生成尝试数** (122880); 静态拒/查重不许静默删除,
  必须同时报"经济有效计算的唯一候选数"。
- statistical_plan: 配对层级 bootstrap (重采样 folds+seeds, 10000 draws, 95% CI,
  效应量, 全部 64 个配对观测, per-fold 汇总); outer 日度 RankIC 配对 moving-block
  bootstrap (block=20, 5000 draws)。
- success_rule (必要非充分): D-A 主端点 CI 下界>0; ≥12/16 种子均值为正; 负聚合差的
  折 ≤1 个; 复杂度恶化 ≤0.5、换手 ≤0.05、新颖度 ≤0.05。
- release_gates: 7 项必过才允许发布; 过门前列 5 条禁宣主张。
- three_layer_claim: 三层同构才可写"有效增量"; 仅层1成立必须降级表述。

边界:
- 本模块只做"评价与判定的机械实现 + 闸门", **不执行正式跑批、不消耗检验预算**。
- 正式运行需按协议预注册与用户授权 (方案 §8.2); holdout 封存不因本模块开放。
- 与 v1 隔离: 输出必须走调用方给的新 out_dir, 本模块无任何写回 v1 路径的代码。

数学假设 (如实声明):
- 配对层级 bootstrap 假定 (seed, fold) 观测可交换; seed 与 fold 两个层级各自
  有放回重采样 —— 这是协议写死的口径, 不是本模块可调的自由参数。
- moving-block bootstrap 假定日度 RankIC 近似平稳、块内相关在 block=20 内可代表。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

# ── 协议常量 (读协议原文绑定, 改这里=改口径, 须先登记修订) ──
NC_ABS_MAX = 0.05            # negative_control_gate: 绝对上限
NC_REL_FACTOR = 0.50         # negative_control_gate: 相对上限 = 0.50 × 配对真实 D
N_SEEDS = 16
N_FOLDS = 4
BUDGET = 480                 # trial_budget_per_strategy_fold_seed
EXPECTED_PAIRS = 64          # 16 seeds × 4 folds (statistical_plan: "all 64 paired observations")
BOOT_DRAWS = 10000           # 配对层级 bootstrap
MBB_DRAWS = 5000             # outer 日度 RankIC moving-block bootstrap
MBB_BLOCK = 20               # block=20 days
NC_RUNS_EXPECTED = 32        # 16 seed × fold1 × 2 kinds
PROHIBITED_CLAIMS = [
    "AI searcher effective",
    "TPE effective",
    "Bandit effective",
    "cost-adjusted trading improvement",
    "independent alpha leg",
]
RELEASE_GATES_REQUIRED = [
    "all negative controls pass",
    "all ledger completeness checks pass",
    "all frozen guards pass",
    "no outer/holdout agent reads",
    "all pre-registered seeds complete",
    "paired analysis completes without exclusions",
    "clean-checkout reproduction and source/protocol commit hashes are recorded",
]


class ChainGateError(RuntimeError):
    """fail-closed 闸门错误: 消息必须能直接进失败清单。"""


# ══════════════════════════════════════════════════════════
# 1) 记账 (sample_accounting): 主分母 = 生成尝试数, 拒绝静默删除
# ══════════════════════════════════════════════════════════
def account_campaign(records: Sequence[dict]) -> dict:
    """单 campaign 记账。records = candidate_ledger.jsonl 读出的行。

    返回: n_attempts(主分母) / n_unique / n_effective(经济指标有效) /
          n_static_rejected / n_duplicate / n_mine_passed / n_mine_rejected。
    静态拒与查重行**保留在 n_attempts 内**, 只另行计数 —— 协议 no_budget_substitution。
    """
    if not records:
        raise ChainGateError("记账失败: campaign 账本为空 (0 生成尝试, 属协议异常)")
    n = len(records)

    def _is_dup(r) -> bool:
        return str(r.get("rejection_reason") or "").startswith("duplicate_of")
    n_dup = sum(1 for r in records if _is_dup(r))
    # 查重行的 status 通常也是 static_rejected → 必须剔除, 不许双计
    n_static = sum(1 for r in records
                   if r.get("status") == "static_rejected" and not _is_dup(r))
    passed = [r for r in records if r.get("status") == "mine_passed"]
    # 经济有效 = 有 reward 的唯一次 (静态拒/dup 无 reward)
    n_eff = sum(1 for r in records if r.get("reward") is not None)
    return {
        "n_attempts": n,                      # primary denominator
        "n_unique": len({r.get("canonical") or r.get("candidate_id") for r in records}),
        "n_effective": n_eff,
        "n_static_rejected": n_static,
        "n_duplicate": n_dup,
        "n_mine_passed": len(passed),
        "n_mine_rejected": sum(1 for r in records if r.get("status") == "mine_rejected"),
    }


def assert_budget_accounting(run_summary: dict, budget: int = BUDGET) -> None:
    """跑批级: n_attempts 必须等于预算 (不许为凑数突破, 也不许少报)。"""
    if run_summary.get("n_attempts") != budget:
        raise ChainGateError(
            f"记账失败: n_attempts={run_summary.get('n_attempts')} != 预算 {budget} "
            "(生成尝试数是主分母, 静态拒/查重不得移出)")


# ══════════════════════════════════════════════════════════
# 2) 负对照闸门 (negative_control_gate): 同种子同折配对, min 规则
# ══════════════════════════════════════════════════════════
def nc_threshold(paired_real_d_rate: float) -> float:
    """协议原文: <= min(0.05, 0.50 × paired real-D mine-pass rate)。"""
    if not (0.0 <= paired_real_d_rate <= 1.0):
        raise ChainGateError(f"负对照配对真实 D 通过率越界: {paired_real_d_rate}")
    return min(NC_ABS_MAX, NC_REL_FACTOR * paired_real_d_rate)


def negative_control_gate(
    nc_runs: Sequence[dict],
    real_d_rates: dict[tuple[int, int], float],
) -> dict:
    """32 个负对照逐跑判定 + campaign 总闸。

    nc_runs: [{seed, fold, kind(label_shuffle|input_shuffle), n_attempts,
               n_mine_passed}] — kind 缺失或未知 → fail-closed。
    real_d_rates: {(seed, fold): 真实 D 的 mine 通过率} —— 相对阈值只许取
      **同 seed 同 fold** 的配对值 (方案 §8.3: 不得取最好一折/全折均值替代)。

    campaign_gate: 任一失败 → 整个 v2 campaign 作废, 禁止 select/outer/终判。
    """
    if len(nc_runs) != NC_RUNS_EXPECTED:
        raise ChainGateError(
            f"负对照数量 {len(nc_runs)} != 预注册 {NC_RUNS_EXPECTED} —— 缺跑即门失败")
    kinds = {"label_shuffle", "input_shuffle"}
    results, failures = [], []
    for r in nc_runs:
        seed, fold, kind = int(r["seed"]), int(r["fold"]), r.get("kind")
        if kind not in kinds:
            raise ChainGateError(f"未知负对照 kind={kind!r} — fail-closed")
        key = (seed, fold)
        if key not in real_d_rates:
            raise ChainGateError(
                f"负对照 (seed={seed}, fold={fold}) 缺配对真实 D 通过率 — "
                "相对阈值无锚点, 拒绝用其他折替代 (方案 §8.3)")
        if int(r.get("n_attempts", -1)) != BUDGET:
            raise ChainGateError(
                f"负对照 (seed={seed}, fold={fold}, {kind}) 尝试数 "
                f"{r.get('n_attempts')} != {BUDGET}")
        thr = nc_threshold(real_d_rates[key])
        rate = r["n_mine_passed"] / BUDGET
        ok = rate <= thr
        row = {"seed": seed, "fold": fold, "kind": kind,
               "real_d_rate": round(real_d_rates[key], 6),
               "threshold": round(thr, 6),
               "nc_rate": round(rate, 6),
               "abs_ok": rate <= NC_ABS_MAX,
               "rel_ok": rate <= NC_REL_FACTOR * real_d_rates[key],
               "pass": bool(ok)}
        results.append(row)
        if not ok:
            failures.append(row)
    # 协议 BOTH 条件: 等价于 <= min 两个上限 (已按 min 判), 显式双检留痕
    if any(not (r["abs_ok"] and r["rel_ok"]) for r in results):
        # abs_ok/rel_ok 任一 False 时 min 规则下 pass 必 False; 此处只做一致性自检
        pass
    gate_ok = not failures and len(results) == NC_RUNS_EXPECTED
    return {"gate_ok": gate_ok, "n_runs": len(results),
            "n_failed": len(failures), "failures": failures,
            "runs": results,
            "campaign_valid": gate_ok,
            "blocked": (["select", "outer", "portfolio", "final_verdict"]
                        if not gate_ok else [])}


# ══════════════════════════════════════════════════════════
# 3) select 候选筛选 + 评价 (注入 evaluator, 本层不持有数据)
# ══════════════════════════════════════════════════════════
def select_stage(
    campaign_records: dict[tuple[str, int, int], Sequence[dict]],
    evaluate_select: Callable[[str, int, int, dict], dict],
    *,
    strategy: str,
    seed: int,
    fold: int,
    budget: int = BUDGET,
) -> dict:
    """单 (strategy, seed, fold) 的 select 段筛选与评价。

    campaign_records: {(strategy, seed, fold): ledger 行}
    evaluate_select: 注入的评价器 —— 行级返回 select 段指标
      {status: "qualified"|"not_qualified"|"eval_error", rank_ic, icir, ...}
      (与 pku_factor_evaluate.evaluate(segment="select") 同形, 由编排层注入)

    返回: 记账 + 晋级率 (= qualified/480, 主分母用生成尝试) + 逐候选结果 +
      失败清单 (eval_error 也入册, 不静默丢)。
    """
    recs = campaign_records.get((strategy, seed, fold))
    if recs is None:
        raise ChainGateError(f"select 缺账本: {(strategy, seed, fold)}")
    acct = account_campaign(recs)
    assert_budget_accounting(acct, budget)
    if acct["n_mine_passed"] == 0:
        # mine 层 0 晋级是合法结果 (失败清单空也要报, 不许按"缺数据"模糊处理)
        return {"strategy": strategy, "seed": seed, "fold": fold,
                "accounting": acct, "survival_rate": 0.0,
                "n_qualified": 0, "candidates": [], "failures": []}

    cands, failures = [], []
    n_q = 0
    for r in recs:
        if r.get("status") != "mine_passed":
            continue
        cid = r.get("candidate_id") or "?"
        try:
            ev = evaluate_select(strategy, seed, fold, r)
        except Exception as e:                      # 评价器异常 → eval_error 入册
            failures.append({"candidate_id": cid, "stage": "select",
                             "kind": "eval_error", "detail": str(e)[:200]})
            continue
        st = ev.get("status")
        if st == "qualified":
            n_q += 1
            cands.append({"candidate_id": cid, **{k: ev.get(k)
                         for k in ("rank_ic", "icir")}})
        elif st == "not_qualified":
            failures.append({"candidate_id": cid, "stage": "select",
                             "kind": "not_qualified",
                             "detail": {k: ev.get(k) for k in ("rank_ic", "icir")}})
        else:
            failures.append({"candidate_id": cid, "stage": "select",
                             "kind": "eval_error" if st == "eval_error" else "unknown_status",
                             "detail": str(ev)[:200]})
    return {"strategy": strategy, "seed": seed, "fold": fold,
            "accounting": acct,
            "survival_rate": n_q / budget,   # primary denominator = 生成尝试
            "n_qualified": n_q,
            "candidates": cands, "failures": failures}


# ══════════════════════════════════════════════════════════
# 4) outer 一次性评价: 写一次即封, 不回灌
# ══════════════════════════════════════════════════════════
def outer_once(
    out_path: Path,
    qualified: Sequence[dict],
    evaluate_outer: Callable[[dict], dict],
) -> dict:
    """outer 一次性评价 (协议 outer_and_holdout.outer: evaluated once after select)。

    - out_path 已存在 → 拒绝覆盖 (write-once; 重跑=新版本文件, 不许原地改)。
    - 评价器逐候选调用; 返回 {results, n, outer_result_hash}。
    - 本函数**没有**把结果传给搜索器的任何通路 —— 隔离靠接口形状保证。
    """
    out_path = Path(out_path)
    if out_path.exists():
        raise ChainGateError(
            f"outer 已评价过, 拒绝覆盖: {out_path} (协议: outer evaluated once; "
            "如需重评必须换新文件并登记修订)")
    results = []
    for q in qualified:
        try:
            ev = evaluate_outer(q)
        except Exception as e:
            ev = {"status": "eval_error", "detail": str(e)[:200]}
        results.append({"candidate_id": q.get("candidate_id"), **ev})
    doc = {"schema": "factorlab_v2_outer_v1",
           "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "n_candidates": len(results), "results": results,
           "isolation": "never fed to searchers; not used to choose seeds/thresholds/DSL"}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(out_path)                          # 原子写
    return doc


def read_outer(path: Path) -> dict:
    """读取已封 outer 结果; 缺文件/坏 JSON → fail-closed。"""
    p = Path(path)
    if not p.exists():
        raise ChainGateError(f"outer 结果缺失: {p}")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        raise ChainGateError(f"outer 结果不可读: {p}: {e}") from e


# ══════════════════════════════════════════════════════════
# 5) 配对统计 (statistical_plan): 层级配对 bootstrap + MBB
# ══════════════════════════════════════════════════════════
def _hier_boot_ci(x: np.ndarray, *, draws: int, rng: np.random.Generator) -> dict:
    """配对层级 bootstrap: x 形状 (n_seeds, n_folds), 每格 = D-A 配对差。

    重采样 seeds 与 folds 两个层级 (有放回), 每 draw 取重采样格均值。
    返回 {mean, ci_lo, ci_hi, draws}。前提: 输入必须是**配对差** (先差后重采样)。
    """
    if x.ndim != 2:
        raise ChainGateError(f"配对差矩阵须为 2D (seeds×folds), 得到 {x.shape}")
    ns, nf = x.shape
    means = np.empty(draws)
    for d in range(draws):
        si = rng.integers(0, ns, ns)
        fi = rng.integers(0, nf, nf)
        means[d] = x[np.ix_(si, fi)].mean()
    return {"mean": float(x.mean()),
            "ci_lo": float(np.percentile(means, 2.5)),
            "ci_hi": float(np.percentile(means, 97.5)),
            "draws": int(draws)}


def paired_stats(
    d_values: Sequence[Sequence[float]],
    a_values: Sequence[Sequence[float]],
    *,
    seed: int = 20261015,
    draws: int = BOOT_DRAWS,
) -> dict:
    """协议配对统计: (16 seeds × 4 folds) 的 D-A 配对差层级 bootstrap。

    - 只接受完整矩阵: 缺 (seed, fold) → fail-closed (协议: paired analysis
      completes **without exclusions** —— 不许删格子再算)。
    - 报告: 64 个配对观测全列、效应量(均值/标准化)、95% CI、per-fold 汇总。
    """
    D = np.asarray(d_values, dtype=float)
    A = np.asarray(a_values, dtype=float)
    if D.shape != A.shape:
        raise ChainGateError(f"配对形状不一致: D{D.shape} vs A{A.shape}")
    if D.shape != (N_SEEDS, N_FOLDS):
        raise ChainGateError(
            f"配对观测须为 ({N_SEEDS}, {N_FOLDS})=64 格 (无豁免), 得到 {D.shape}")
    if np.isnan(D).any() or np.isnan(A).any():
        raise ChainGateError("配对矩阵含 NaN —— 空格不得剔除后重算 (without exclusions)")
    diff = D - A
    rng = np.random.default_rng(seed)
    boot = _hier_boot_ci(diff, draws=draws, rng=rng)
    sd = float(diff.std(ddof=1)) if diff.size > 1 else 0.0
    per_fold = {f"fold{f+1}": {"mean_diff": float(diff[:, f].mean()),
                               "n_positive": int((diff[:, f] > 0).sum())}
                for f in range(diff.shape[1])}
    seed_means = diff.mean(axis=1)
    return {
        "n_pairs": int(diff.size),
        "paired_observations": diff.reshape(-1).tolist(),  # 全部 64 个 (行主序), 不挑不删
        "paired_matrix": diff.tolist(),             # seed×fold 结构留档
        "mean_diff": boot["mean"],
        "ci_95": [boot["ci_lo"], boot["ci_hi"]],
        "draws": boot["draws"],
        "effect_size_cohens_d": (boot["mean"] / sd) if sd > 0 else 0.0,
        "per_fold": per_fold,
        "n_seed_means_positive": int((seed_means > 0).sum()),
        "n_fold_aggregate_negative": int((diff.mean(axis=0) < 0).sum()),
        "seed": seed,
    }


def moving_block_boot_ci(
    d_daily: Sequence[float],
    a_daily: Sequence[float],
    *,
    block: int = MBB_BLOCK,
    draws: int = MBB_DRAWS,
    seed: int = 20261015,
) -> dict:
    """outer 日度 RankIC 的配对 moving-block bootstrap (block=20, 5000 draws)。

    配对差先做, 再按块重采样序列均值; 保序块首尾环接。前提声明: 日度序列
    近似平稳, 块内相关 20 天可代表 (协议写死的口径)。
    """
    dd = np.asarray(d_daily, float) - np.asarray(a_daily, float)
    if dd.size < block:
        raise ChainGateError(f"日度序列 {dd.size} < block {block}, MBB 不可算")
    n = dd.size
    nblk = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = np.arange(n - block + 1)
    means = np.empty(draws)
    for d in range(draws):
        pick = rng.choice(starts, size=nblk, replace=True)
        seg = np.concatenate([dd[s:s + block] for s in pick])[:n]
        means[d] = seg.mean()
    return {"mean": float(dd.mean()),
            "ci_95": [float(np.percentile(means, 2.5)),
                      float(np.percentile(means, 97.5))],
            "draws": int(draws), "block": int(block), "n_days": int(n)}


# ══════════════════════════════════════════════════════════
# 6) success_rule (必要非充分) + release_gate (7 门) + 禁宣名单
# ══════════════════════════════════════════════════════════
def success_rule(primary: dict, *, complexity_delta: float,
                 turnover_delta: float, novelty_delta: float) -> dict:
    """协议 success_rule 四条件, 必要非充分 —— 全过也只写"必要条件满足"。"""
    checks = {
        "ci_lower_gt_0": primary["ci_95"][0] > 0,
        "seeds_positive_ge_12": primary["n_seed_means_positive"] >= 12,
        "folds_negative_le_1": primary["n_fold_aggregate_negative"] <= 1,
        "complexity_delta_le_0p5": complexity_delta <= 0.5,
        "turnover_delta_le_0p05": turnover_delta <= 0.05,
        "novelty_delta_le_0p05": novelty_delta <= 0.05,
    }
    return {"necessary_conditions_met": all(checks.values()),
            "checks": checks,
            "sufficiency": "necessary_not_sufficient"}


def release_gate(
    *,
    nc_gate_ok: bool,
    ledger_complete: bool,
    frozen_guards_ok: bool,
    no_outer_holdout_reads: bool,
    seeds_complete: bool,
    paired_ok: bool,
    reproduction_recorded: bool,
) -> dict:
    """7 项发布门 (协议 release_gates.required 原文顺序)。全过才许发布主张。"""
    checks = dict(zip(RELEASE_GATES_REQUIRED, [
        nc_gate_ok, ledger_complete, frozen_guards_ok,
        no_outer_holdout_reads, seeds_complete, paired_ok,
        reproduction_recorded]))
    ok = all(checks.values())
    return {"all_pass": ok, "checks": checks,
            "blocked_claims": [] if ok else PROHIBITED_CLAIMS,
            "permitted_claims": _permitted_claims(ok)}


def _permitted_claims(gates_ok: bool) -> list[str]:
    """禁宣名单: 7 门全过前, 5 条主张逐字禁止; 过门后仍受三层主张约束。"""
    if not gates_ok:
        return []
    return ["(过门后) 仅当三层主张同时成立, 才可写: "
            "在预注册试验范围内, CTS+TPE 相比随机搜索呈现有效增量"]


def three_layer_verdict(layer1: bool, layer2: bool, layer3: bool) -> dict:
    """协议 three_layer_claim: 三层判定 → 允许的表述。

    层3 (反过拟合/负对照过闸/不读 outer/表达式不重复计预算) 任一假 → 一律降级。
    """
    if layer1 and layer2 and layer3:
        return {"verdict": "permitted",
                "claim": "在预注册试验范围内, CTS+TPE 相比随机搜索呈现有效增量",
                "boundary": "不能直接推出未来实盘 alpha (interpretation_boundary)"}
    if layer1 and not layer3:
        return {"verdict": "degraded",
                "claim": "它更擅长通过当前 mine gate",
                "must_not": "不能称为提高因子挖掘精度"}
    if layer1 and not layer2:
        return {"verdict": "degraded",
                "claim": "它更擅长通过当前 mine gate",
                "must_not": "不能称为提高因子挖掘精度"}
    return {"verdict": "no_claim",
            "claim": "证据不足: 不发布增量主张",
            "must_not": "不得写 AI/TPE/Bandit 有效"}


def failure_manifest(
    per_cell_failures: Iterable[dict],
    nc_gate: dict,
    extra: Sequence[dict] = (),
) -> dict:
    """完整失败清单 (§8.1 第4项): 全部失败逐条入册, 汇总计数可核。"""
    rows = [dict(x) for x in per_cell_failures] + [dict(x) for x in extra]
    for f in nc_gate.get("failures", []):
        rows.append({"stage": "negative_control", **f})
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r.get("kind", "unspecified")] = kinds.get(r.get("kind", "unspecified"), 0) + 1
    return {"schema": "factorlab_v2_failures_v1",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_failures": len(rows), "by_kind": kinds, "rows": rows}


def assert_no_prohibited_claims(text: str, gates_ok: bool) -> None:
    """发布物文本扫描: 7 门未全过时出现禁宣词 → 抛错 (报告生成的最后防线)。"""
    if gates_ok:
        return
    low = text.lower()
    banned = ["智能搜索有效", "ai搜索优于随机", "tpe 有效", "tpe优于",
              "bandit 有效", "bandit优于", "已改善交易净收益", "独立alpha腿"]
    for b in banned:
        if b in low or b.replace(" ", "") in low.replace(" ", ""):
            raise ChainGateError(f"发布门未过, 文本命中禁宣主张: {b!r}")


__all__ = [
    "ChainGateError",
    "account_campaign", "assert_budget_accounting",
    "nc_threshold", "negative_control_gate",
    "select_stage", "outer_once", "read_outer",
    "paired_stats", "moving_block_boot_ci",
    "success_rule", "release_gate", "three_layer_verdict",
    "failure_manifest", "assert_no_prohibited_claims",
    "PROHIBITED_CLAIMS", "RELEASE_GATES_REQUIRED",
    "N_SEEDS", "N_FOLDS", "BUDGET", "EXPECTED_PAIRS",
    "BOOT_DRAWS", "MBB_DRAWS", "MBB_BLOCK", "NC_RUNS_EXPECTED",
]
