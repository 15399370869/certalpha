#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""v2_campaign_chain — v2 预注册协议 campaign 编排执行器。

campaign_chain_version = "v2-rebuilt-1"

14 项职责:
  1. 读取 factor_lab_validation_protocol_v2.json
  2. 校验协议状态、版本和哈希
  3. 生成完整 campaign ID
  4. 展开 seed × fold × strategy × control_type
  5. 为每个 shard 创建独立工作目录
  6. 执行负对照阶段
  7. 检查负对照是否全部通过
  8. 通过后才允许主实验
  9. 汇总 select/outer 结果
  10. 运行配对 bootstrap
  11. 生成完整失败清单
  12. 生成最终 campaign manifest
  13. 将所有输入和输出写入 ledger
  14. 让 --campaign-v2 成为唯一正式入口

用法:
    python scripts/v2_campaign_chain.py --help
    python scripts/v2_campaign_chain.py --dry          # 打印 shard 展开、不运行
    python scripts/v2_campaign_chain.py --neg-mine     # 负对照 → 主 mine (全链 shard)
    python scripts/v2_campaign_chain.py --smoke        # 冒烟: 1 seed × 1 fold × 5% budget
    python scripts/v2_campaign_chain.py --shard <n>    # 单 shard (用于云并行)
    python scripts/v2_campaign_chain.py --manifest     # 从已有产物重新生成 manifest

CLI 覆盖安全:
    --shard、--workers、--out 用于资源控制, 不改变协议参数 (种子/折/预算/策略)。
    --seed、--fold、--strategies、--budget 被拒绝。
"""
import argparse
import datetime
import hashlib
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

# ── 项目路径 ──────────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

CAMPAIGN_CHAIN_VERSION = "v2-rebuilt-1"

# ── 策略名字映射（协议名 → 实现名）────────────────────────
STRATEGY_ALIAS = {"D_cts_tpe": "D_thompson_tpe"}

PROTOCOL_V2_P = REPO / "profiles/pku_certalpha" / "factor_lab_validation_protocol_v2.json"
PROTOCOL_V1_P = REPO / "profiles/pku_certalpha" / "factor_lab_protocol_v1.json"

# ── 1. 协议读取与校验 ──────────────────────────────────────────────────────


def load_protocol(p: Path = PROTOCOL_V2_P) -> dict:
    """读取并校验 v2 协议。1. 读取; 2. 校验状态/版本/哈希。"""
    raw = p.read_text(encoding="utf-8")
    doc = json.loads(raw)
    sha = hashlib.sha256(raw.encode()).hexdigest()[:16]
    req = doc.get("status")
    assert req == "runnable", (
        f"协议 status={req!r} != 'runnable' — 协议禁止正式 campaign。"
        f" protocol={doc.get('protocol')}")

    v = doc.get("version", "")
    assert v and v != "2.0-draft", (
        f"协议 version={v!r} 仍为 draft。拒绝启动。"
        f" protocol={doc.get('protocol')}")
    doc["_sha16"] = sha
    doc["_path"] = str(p.resolve())
    return doc


def validate_protocol_v1() -> str:
    """读取 v1 协议, 返回 SHA16 (用于 ctx)."""
    raw = PROTOCOL_V1_P.read_text(encoding="utf-8")
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ── 2. 冻结件校验 ──────────────────────────────────────────────────────────


def check_frozen_guard() -> list[str]:
    """校验冻结件: model_freeze.json + alpha/fold{1..4}_selected.json. 返回缺失列表。"""
    fz_root = REPO / "certalpha_runs" / "pku_ml" / "pku_oof_v1"
    required = [fz_root / "model_freeze.json"] + [
        fz_root / "alpha" / f"fold{k}_selected.json" for k in (1, 2, 3, 4)]
    return [str(p.relative_to(REPO)) for p in required if not p.exists()]


# ── 3. Campaign ID ────────────────────────────────────────────────────────


def make_campaign_id() -> str:
    """生成唯一 campaign ID.

    格式: v2_rebuilt_1_{timestamp}_{sha16[8:]}
    SHA 来自协议文件字节, 提供"协议即身份"语义。
    """
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    raw = PROTOCOL_V2_P.read_bytes()
    p_sha = hashlib.sha256(raw).hexdigest()[:8]
    return f"v2_rebuilt_1_{ts}_{p_sha}"


# ── 4. Shard 展开 ──────────────────────────────────────────────────────────


def expand_shards(protocol: dict) -> list[dict]:
    """展开 seed × fold (主 mine 每 shard 运行全部策略)。

    主 mine: (seed, fold) 为基本 shard, 运行 ALL strategies。
    负对照: per seed × fold1 × 2 shuffle 类型 (label/input), 仅 D_cts_tpe。

    返回 shard dict 列表, 每个包含:
      kind: "main" | "neg_label" | "neg_input"
      seed, fold, shard_id
    """
    sd, sc = protocol["decision"], protocol["shared_controls"]
    seeds = sd["seed_list"]
    folds = sc["folds"]
    strategies = sc["strategies"]

    shards = []
    # 主 mine: per (seed, fold), 运行全部策略
    for seed in seeds:
        for fold in folds:
            shards.append({
                "kind": "main",
                "seed": seed,
                "fold": fold,
                "strategies": list(strategies),
                "shard_id": f"main_s{seed:03d}_f{fold}",
            })

    # 负对照: fold1 × 2 shuffles, 仅运行协议指定的 D。负对照不是策略间
    # 公平性比较，不得为了复用 runner 再偷偷跑 A/B/C 扩大预算。
    for kind_key, kind_label in [("neg_label", "label"), ("neg_input", "input")]:
        for seed in seeds:
            shards.append({
                "kind": kind_key,
                "kind_label": kind_label,
                "seed": seed,
                "fold": 1,
                "strategies": ["D_cts_tpe"],
                "shard_id": f"neg{kind_label[:1]}_s{seed:03d}_f1",
            })

    return shards


def group_shards_by_phase(shards: list[dict]) -> dict:
    """按阶段分组: 负对照 phase-1, 主 mine phase-2."""
    neg = [s for s in shards if s["kind"] != "main"]
    main = [s for s in shards if s["kind"] == "main"]
    return {"phase_1_neg_control": neg, "phase_2_mine_main": main}


# ── 5. 工作目录 ────────────────────────────────────────────────────────────


def make_shard_dir(campaign_root: Path, shard: dict) -> Path:
    """为每个 shard 创建独立工作目录。返回路径。"""
    phase = "neg" if shard["kind"] != "main" else "main"
    # 主 shard 用 shared (所有策略同目录), 负对照用 D_cts_tpe
    strat_dir = "shared" if shard["kind"] == "main" else "D_thompson_tpe"
    parent = campaign_root / phase / strat_dir
    parent.mkdir(parents=True, exist_ok=True)
    # 每 shard 独立目录, 避免 ledger 冲突
    d = parent / f"seed{shard['seed']:03d}_fold{shard['fold']}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ── 6. 执行 shard ─────────────────────────────────────────────────────────


def scaled_per_strategy_budget(base_budget: int, cold_start: int,
                               scale: float = 1.0) -> tuple[int, int]:
    """Return (budget, cold) for one strategy; never multiply by strategy count."""
    if scale == 1.0:
        return int(base_budget), int(cold_start)
    cold = max(int(round(cold_start * scale)), 2)
    budget = max(int(round(base_budget * scale)), cold + 20)
    return budget, cold


def summarize_strategy_runs(report: dict, shard_kind: str) -> tuple[dict, dict]:
    """Return (primary shard stats, per-strategy stats).

    Negative controls are pre-registered on D only.  Main shards expose an
    aggregate while retaining every per-strategy denominator.
    """
    by_strategy = {r["strategy"]: r.get("stats", {}) for r in report.get("runs", [])}
    if shard_kind != "main":
        return by_strategy.get("D_thompson_tpe", {}), by_strategy
    attempts = sum(int(s.get("n_attempts", 0)) for s in by_strategy.values())
    passed = sum(int(s.get("n_mine_passed", 0)) for s in by_strategy.values())
    return ({"n_attempts": attempts, "n_mine_passed": passed,
             "pass_rate": round(passed / attempts, 6) if attempts else 0.0},
            by_strategy)


def run_shard(shard: dict, campaign_root: Path, smoke_scale: float = 1.0) -> dict:
    """执行单个 shard (mine 层)。返回 shard 运行报告。

    调用 v2_runner.run_comparison 完成。
    每个 shard 写入独立 candidate_ledger.jsonl 和 trail_ledger.json。
    """
    shard_dir = make_shard_dir(campaign_root, shard)
    out_dir = shard_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 延迟 import: pku_factor_evaluate 很重
    import pku_factor_evaluate as FEv
    from certalpha.factor_search.static_checks import build_probe_context
    from certalpha.factor_search.v2_runner import run_comparison
    from scripts.v2_search_compare import (
        make_real_evaluator, pd_read_data_hash, load_prior_canonicals,
        git_head, dsl_fingerprint, sha16 as v1_sha16)

    t0 = time.time()
    seed, fold = shard["seed"], shard["fold"]
    strategies = tuple(STRATEGY_ALIAS.get(s, s) for s in shard["strategies"])
    protocol_v2 = load_protocol()
    budget_per_sfs = protocol_v2["shared_controls"]["trial_budget_per_strategy_fold_seed"]
    # run_comparison 会对 strategies 中的每个策略各跑 budget 次；这里必须传
    # “每策略预算 480”，不能先乘策略数，否则四策略会被放大为 4×预算。
    budget = budget_per_sfs

    proto_v1 = json.loads(PROTOCOL_V1_P.read_text(encoding="utf-8"))
    p_sha = v1_sha16(PROTOCOL_V1_P)
    B = proto_v1["budget_per_fold"]
    cold0, bs = B["cold_start"], B["batch_size"]
    budget, cold0 = scaled_per_strategy_budget(budget, cold0, smoke_scale)
    n_batches = B["search_batches"]
    top_arms = proto_v1["bandit"]["top_arms_per_batch"]
    gates_ref = proto_v1["gates_mine"]

    if shard["kind"].startswith("neg"):
        shuffle_seed = shard["seed"]
        kw = {"label_shuffle_seed": shuffle_seed} if "label" in shard["kind"] else {}
        kw = {"input_shuffle_seed": shuffle_seed} if "input" in shard["kind"] else kw
    else:
        kw = {}

    close, lim, y5, valid, tradable, panel, vol_ter = FEv.build_global(**kw)
    data_hash = pd_read_data_hash(FEv)
    prior_canonicals = load_prior_canonicals(FEv)
    fc = FEv.FoldContext(fold, close, lim, y5, valid, tradable, panel,
                         vol_ter, FEv.RUNS / "pku_oof_v1")
    probe = build_probe_context(panel, fc.idx, fc.s1, data_hash)
    ev = make_real_evaluator(fc, probe, p_sha, data_hash, gates_ref)

    neg_kind = shard.get("kind_label", "none")
    ctx = {
        # Formal identity is the registered v2 campaign protocol.  The v1 hash
        # remains separately visible because its evaluator/DSL gates are reused.
        "protocol_sha16": protocol_v2["_sha16"],
        "base_evaluator_protocol_sha16": p_sha,
        "data_hash": str(data_hash),
        "gates": gates_ref,
        "neg_control": {"kind": neg_kind, "seed": (seed if neg_kind != "none" else None)},
        "evaluator_tag": "fl_v1_path@pku_factor_evaluate",
        "prior_canonicals": prior_canonicals,
        "mode": "campaign_chain",
        "git_commit": git_head(),
        "universe": "pku_csmar_training_mask",
        "date_range": [str(fc.s0.date()), str(fc.s1.date())],
        "holdout_state": {"access_count": 0, "authorized": False},
        "expected_strategies": list(strategies),
        "dsl_fingerprint": dsl_fingerprint(),
        "claim_scope": "campaign_chain_mine",
        "preregistered_v2_campaign": True,
        "campaign_chain_version": CAMPAIGN_CHAIN_VERSION,
    }

    report = run_comparison(
        ev, strategies=strategies, seeds=(seed,), budget=budget,
        cold=cold0, batch_size=bs, n_batches=n_batches,
        top_arms=top_arms, out_dir=out_dir, ctx=ctx)
    report["shard"] = shard
    report["elapsed_s"] = round(time.time() - t0, 2)

    # shard 级别持久化
    report_p = out_dir / "shard_report.json"
    report_p.write_text(json.dumps(report, ensure_ascii=False, default=str))
    shard["_status"] = "done"
    shard["_report_path"] = str(report_p)
    shard["_elapsed_s"] = report["elapsed_s"]
    primary_stats, strategy_stats = summarize_strategy_runs(report, shard["kind"])
    shard["_strategy_stats"] = strategy_stats
    shard["_stats"] = primary_stats
    return shard


# ── 7. 负对照门检查 ──────────────────────────────────────────────────────


def check_neg_control_gate(neg_shards: list[dict], real_d_pass_rate_map: dict = None) -> dict:
    """7. 检查负对照是否全部通过。

    协议要求: 所有 32 负对照必须通过 BOTH 条件:
      - abs pass_rate <= 0.05
      - relative pass_rate <= 0.50 × 配对真实 D pass_rate
    """
    protocol = load_protocol()
    ng = protocol.get("negative_control_gate", {})
    cond1_abs = ng.get("label_shuffle", "").split("absolute <= 0.05")  # fallback default
    abs_threshold = 0.05
    rel_threshold = 0.50

    results = []
    overall_pass = True
    for s in neg_shards:
        sk = s.get("kind_label", "unknown")
        pr = s["_stats"].get("pass_rate", 1.0)
        # 真实 D pass rate (对应 seed, fold1)
        real_rate = (real_d_pass_rate_map or {}).get(s["seed"], 0.05)
        cond1 = pr <= abs_threshold
        cond2 = pr <= rel_threshold * real_rate
        passed = cond1 and cond2
        if not passed:
            overall_pass = False
        results.append({
            "shard_id": s["shard_id"],
            "seed": s["seed"],
            "shuffle": sk,
            "pass_rate": pr,
            "real_d_pass_rate": real_rate,
            "cond1_abs_le_0_05": cond1,
            "cond2_rel_le_real": cond2,
            "pass": passed,
        })

    return {
        "overall_pass": overall_pass,
        "n_controls": len(neg_shards),
        "n_pass": sum(1 for r in results if r["pass"]),
        "n_fail": sum(1 for r in results if not r["pass"]),
        "results": results,
    }


# ── 11. 失败清单 ──────────────────────────────────────────────────────────


def build_failure_manifest(shards: list[dict],
                           neg_gate_result: dict = None) -> list[dict]:
    """11. 生成完整失败清单: 任何未通过/未完成的 shard."""
    failures = []
    for s in shards:
        if s.get("_status") != "done":
            failures.append({
                "shard_id": s["shard_id"],
                "status": s.get("_status", "unknown"),
                "reason": "shard 未完成",
            })
    if neg_gate_result and not neg_gate_result["overall_pass"]:
        failures.append({
            "shard_id": "neg_control_gate",
            "status": "failed",
            "reason": f"负对照门未通过: {neg_gate_result['n_fail']}/{neg_gate_result['n_controls']} failed",
            "details": [r for r in neg_gate_result["results"] if not r["pass"]],
        })
    return failures


# ── 12. Campaign manifest ────────────────────────────────────────────────


def build_campaign_manifest(campaign_id: str, protocol: dict,
                            shards: list[dict],
                            phases: dict,
                            neg_gate: dict = None,
                            failures: list[dict] = None,
                            campaign_root: str = None) -> dict:
    """12. 生成最终 campaign manifest。"""
    done_shards = [s for s in shards if s.get("_status") == "done"]
    stats = {"total_shards": len(shards),
             "completed": len(done_shards),
             "failed": len([s for s in shards if s.get("_status") == "failed"]),
             "pending": len(shards) - len(done_shards)}
    if done_shards:
        total_attempts = sum(s["_stats"].get("n_attempts", 0) for s in done_shards)
        total_passed = sum(s["_stats"].get("n_mine_passed", 0) for s in done_shards)
        stats["total_attempts"] = total_attempts
        stats["total_passed"] = total_passed
        if total_attempts:
            stats["overall_pass_rate"] = round(total_passed / total_attempts, 6)

    mft = {
        "campaign_id": campaign_id,
        "campaign_chain_version": CAMPAIGN_CHAIN_VERSION,
        "protocol": protocol.get("protocol"),
        "protocol_version": protocol.get("version"),
        "protocol_sha16": protocol.get("_sha16"),
        "protocol_path": protocol.get("_path"),
        "timestamp": datetime.datetime.now().isoformat(),
        "campaign_root": str(campaign_root) if campaign_root else None,
        "phases": {k: len(v) for k, v in phases.items()},
        "shard_stats": stats,
        "neg_control_gate": neg_gate,
        "failures": failures or [],
        "all_shards": [{"shard_id": s["shard_id"],
                        "kind": s.get("kind"),
                        "status": s.get("_status", "unknown"),
                        "elapsed_s": s.get("_elapsed_s")}
                       for s in shards],
    }
    return mft


# ── 13. Ledger 写入 ──────────────────────────────────────────────────────


def write_ledger(campaign_root: Path, manifest: dict) -> Path:
    """13. 将所有输入和输出写入 ledger (trail_ledger + candidate_ledger)."""
    ledger_p = campaign_root / "trail_ledger.json"
    ledger_p.write_text(json.dumps(manifest, ensure_ascii=False, default=str, indent=2))
    return ledger_p


def build_campaign_governance(campaign_root: Path, protocol: dict,
                              campaign_id: str) -> dict:
    """Rebuild campaign-wide controls from every candidate ledger.

    This deliberately scans the append-only facts rather than summing selected
    candidates or trusting shard summaries.  Missing/failed shards therefore
    appear as an unreconciled pre-registered budget, not as a smaller universe.
    """
    from certalpha.search_governance import (
        build_search_governance_report, write_search_governance_report)

    records = []
    for path in sorted(Path(campaign_root).rglob("candidate_ledger.jsonl")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"损坏候选账本 {path}:{lineno}: {exc}") from exc
            rec.setdefault("ledger_source", str(path))
            records.append(rec)

    sd, sc = protocol["decision"], protocol["shared_controls"]
    per = int(sc["trial_budget_per_strategy_fold_seed"])
    main_budget = len(sd["seed_list"]) * len(sc["folds"]) * len(sc["strategies"]) * per
    neg_budget = len(sd["seed_list"]) * 2 * per
    expected_budget = main_budget + neg_budget

    def unique_values(key: str) -> list:
        values = []
        for rec in records:
            value = rec.get(key)
            marker = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
            if value not in (None, "") and marker not in {x[0] for x in values}:
                values.append((marker, value))
        return [x[1] for x in values]

    code_versions = unique_values("code_version")
    data_versions = unique_values("data_hash")
    universes = unique_values("universe")
    date_ranges = unique_values("date_range")
    report = build_search_governance_report(
        records, preregistered_budget=expected_budget,
        scope={
            "campaign_id": campaign_id,
            "protocol_hash": protocol.get("_sha16"),
            "code_version": code_versions[0] if len(code_versions) == 1 else code_versions,
            "data_version": data_versions[0] if len(data_versions) == 1 else data_versions,
            "universe": universes[0] if len(universes) == 1 else universes,
            "date_range": date_ranges,
            "main_budget": main_budget,
            "negative_control_budget": neg_budget,
        },
        holdout_state={"access_count": 0, "authorized": False},
    )
    path = write_search_governance_report(
        Path(campaign_root) / "multiple_testing_report.json", report)
    return {"path": str(path), "report_sha256": report["report_sha256"],
            "budget": report["budget_accounting"],
            "trials": report["trial_accounting"],
            "fdr_status": report["false_discovery_rate"]["status"],
            "dsr_status": report["deflated_sharpe_ratio"]["status"],
            "pbo_status": report["probability_of_backtest_overfitting"]["status"],
            "reality_check_status": report["bootstrap_reality_check"]["status"],
            "holdout": report["holdout_one_shot"]}


# ── 14. 入口 ──────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            f"v2 campaign chain {CAMPAIGN_CHAIN_VERSION}\n\n"
            "14 项职责覆盖负对照→主 mine→select/outer→bootstrap 全链。\n"
            "Shard 模型: 64 主 shard (16 seed × 4 fold, 每 shard 运行全部4策略)\n"
            "+ 32 负对照 shard (16 seed × 2 shuffle)\n"),
        epilog=(
            "执行模式:\n"
            "  --dry             打印 shard 展开, 不运行\n"
            "  --smoke           冒烟: 1 seed(101) x fold1 x 5%/seed/strategy\n"
            "  --neg-mine        完整链: phase-1 负对照 → phase-2 主 mine\n"
            "  --shard <s>       单 shard (通过 shard_id 定位, 用于云并行)\n"
            "  --manifest        从已有产物重新生成 manifest\n\n"
            "资源控制:\n"
            "  --out <dir>       输出根目录 (默认 certalpha_runs/factor_v2/campaign_v2/)\n"
            "  --workers <N>     并行 worker (默认 4, 仅 --neg-mine 有效)\n\n"
            "CLI 安全:\n"
            "  --seed / --fold / --strategies / --budget 被拒绝 (参数只读自协议)\n"))
    ap.add_argument("--dry", action="store_true", help="打印 shard 展开, 不运行任何模型")
    ap.add_argument("--smoke", action="store_true", help="冒烟: 1 seed x fold1 x 5%% 预算")
    ap.add_argument("--neg-mine", action="store_true", help="负对照 → 主 mine 全链")
    ap.add_argument("--shard", type=str, default=None, help="单 shard: 如 D_cts_s101_f1")
    ap.add_argument("--manifest", action="store_true", help="从已有产物重新生成 manifest")
    ap.add_argument("--out", type=str, default=None, help="输出根目录")
    ap.add_argument("--workers", type=int, default=4, help="并行 worker (默认 4)")

    # CLI 覆盖哨兵: 拒绝任何尝试覆盖协议参数的 --seed/--fold/--strategies/--budget
    ap.add_argument("--seed", type=str, default=argparse.SUPPRESS,
                    help=argparse.SUPPRESS)
    ap.add_argument("--fold", type=str, default=argparse.SUPPRESS,
                    help=argparse.SUPPRESS)
    ap.add_argument("--strategies", type=str, default=argparse.SUPPRESS,
                    help=argparse.SUPPRESS)
    ap.add_argument("--budget", type=str, default=argparse.SUPPRESS,
                    help=argparse.SUPPRESS)

    args = ap.parse_args()

    extra = [k for k in ("seed", "fold", "strategies", "budget")
             if hasattr(args, k)]
    if extra:
        print(f"[v2-chain] FAIL-CLOSED: CLI 覆盖 {extra} 被拒绝。"
               "参数只读自协议。", file=sys.stderr)
        sys.exit(3)

    if not any([args.dry, args.smoke, args.neg_mine, args.shard, args.manifest]):
        ap.print_help()
        sys.exit(1)

    # ── 1-2. 协议读取与校验 ──
    protocol = load_protocol()
    print(f"[v2-chain] 协议: {protocol['protocol']} v{protocol['version']} "
          f"sha16={protocol['_sha16']} status={protocol['status']}")

    missing = check_frozen_guard()
    if missing:
        print(f"[v2-chain] FAIL-CLOSED: 冻结件缺件: {missing}", file=sys.stderr)
        sys.exit(3)

    # ── 3. Campaign ID ──
    campaign_id = make_campaign_id()
    print(f"[v2-chain] campaign_id={campaign_id}")
    print(f"[v2-chain] campaign_chain_version={CAMPAIGN_CHAIN_VERSION}")

    # ── 4. Shard 展开 ──
    shards = expand_shards(protocol)
    phases = group_shards_by_phase(shards)
    print(f"[v2-chain] shards: {len(shards)} total "
          f"(neg={len(phases['phase_1_neg_control'])}, "
          f"main={len(phases['phase_2_mine_main'])})")

    if args.dry:
        print(f"\n{'shard_id':30s} {'kind':10s} {'seed':>4s} {'fold':>4s} strategies")
        for s in shards:
            print(f"{s['shard_id']:30s} {s['kind']:10s} "
                  f"{s['seed']:4d} {s['fold']:4d} "
                  f"{','.join(s['strategies'])}")
        print(f"\n[v2-chain] dry run complete: {len(shards)} shards, exit 0")
        sys.exit(0)

    # ── 5. 输出目录 ──
    campaign_root = Path(args.out) if args.out else (
        REPO / "certalpha_runs" / "factor_v2" / "campaign_v2" / campaign_id)
    # smoke 单独出目录
    if args.smoke:
        campaign_root = (Path(args.out) if args.out else
                         REPO / "certalpha_runs" / "factor_v2" / "campaign_smoke")

    campaign_root.mkdir(parents=True, exist_ok=True)
    print(f"[v2-chain] campaign_root={campaign_root}")

    # ── Smoke 模式 ──
    if args.smoke:
        print(f"\n[v2-chain] === SMOKE: 1 seed(101) x fold1 "
              f"x 全部 4 策略 ===")
        # 主 mine: seed=101, fold=1 (单 shard, 运行全部策略)
        # 负对照: seed=101, fold1, label+input
        smoke_shards = [s for s in shards
                        if s["seed"] == 101 and s["fold"] == 1]

        print(f"[v2-chain] smoke shards: {len(smoke_shards)} "
              f"(main={sum(1 for s in smoke_shards if s['kind']=='main')}, "
              f"neg={sum(1 for s in smoke_shards if s['kind']!='main')})")
        # 按比例缩减 cold_start + budget
        smoke_scale = 0.05  # 5%, budget ≈24/策略, cold≈2
        print(f"[v2-chain] smoke scale: {smoke_scale} (5%%, budget = "
              f"max({protocol['shared_controls']['trial_budget_per_strategy_fold_seed']} * 0.05, 22))")

        results = []
        errors = []
        for s in smoke_shards:
            try:
                res = run_shard(s, campaign_root, smoke_scale=smoke_scale)
                results.append(res)
                st = res.get("_stats", {})
                print(f"  [{res['shard_id']}] "
                      f"pass={st.get('n_mine_passed','?')}/{st.get('n_attempts','?')} "
                      f"rate={st.get('pass_rate','?'):.4f} "
                      f"elapsed={res.get('_elapsed_s', 0):.0f}s")
            except Exception as e:
                errors.append({"shard_id": s["shard_id"], "error": str(e)})
                print(f"  [{s['shard_id']}] ERROR: {e}")

        # 负对照 gate (smoke)
        neg_results = [r for r in results if r["kind"] != "main"]
        if neg_results:
            real_d = None
            for r in results:
                if r["kind"] == "main":
                    st = r.get("_strategy_stats", {}).get("D_thompson_tpe", {})
                    real_d = st.get("pass_rate", 0.05)
                    break
            neg_gate = check_neg_control_gate(neg_results,
                                              {101: real_d} if real_d else None)
            print(f"[v2-chain] neg gate (smoke): "
                  f"overall_pass={neg_gate['overall_pass']} "
                  f"({neg_gate['n_pass']}/{neg_gate['n_controls']})")

        failures = build_failure_manifest(results, neg_gate if neg_results else None)
        if errors:
            for e in errors:
                failures.append(e)

        manifest = build_campaign_manifest(
            campaign_id, protocol, results, phases, neg_gate if neg_results else None,
            failures, str(campaign_root))
        write_ledger(campaign_root, manifest)

        print(f"\n[v2-chain] smoke complete. failures={len(failures)}")
        if failures:
            print(f"  failures: {json.dumps(failures, ensure_ascii=False, default=str)}")
        print(f"  ledger: {campaign_root / 'trail_ledger.json'}")
        sys.exit(1 if failures else 0)

    # ── 单 shard ──
    if args.shard:
        target = args.shard
        matched = [s for s in shards if s["shard_id"] == target]
        if not matched:
            print(f"[v2-chain] shard_id={target} 未匹配。可用:",
                  [s["shard_id"] for s in shards[:5]], "...",
                  file=sys.stderr)
            sys.exit(3)
        s = matched[0]
        print(f"[v2-chain] 单 shard: {s['shard_id']}")
        res = run_shard(s, campaign_root)
        st = res.get("_stats", {})
        print(f"  pass={st.get('n_mine_passed','?')}/{st.get('n_attempts','?')} "
              f"rate={st.get('pass_rate','?'):.4f}")
        # shard done, 无 manifest
        print(f"[v2-chain] shard complete. ({res.get('_elapsed_s',0):.0f}s)")
        sys.exit(0)

    # ── --neg-mine 全链 ──
    if args.neg_mine:
        print(f"\n[v2-chain] === PHASE 1: 负对照 ({len(phases['phase_1_neg_control'])} "
              f"shards) ===")
        neg_shards = phases["phase_1_neg_control"]

        # 串行执行 (负对比对整个 campaign 安全更关键, 不允许并行重入)
        t0 = time.time()
        for s in neg_shards:
            try:
                res = run_shard(s, campaign_root)
                s.update(res)
            except Exception as e:
                s["_status"] = "failed"
                s["_error"] = str(e)
                print(f"  [{s['shard_id']}] ERROR: {e}")
                break  # fail-fast: 负对照失败即停
        t_neg = time.time() - t0
        print(f"[v2-chain] phase-1 elapsed: {t_neg:.0f}s ({t_neg/60:.0f}min)")

        # 7. 检查负对照门
        done_neg = [s for s in neg_shards if s.get("_status") == "done"]
        # 收集真实 D pass_rate (main, fold1, 该 seed)
        real_d_rates = {}
        # 等 phase-2 跑完后再算。先只用协议默认 0.05 兜底
        print(f"[v2-chain] 负对照: {len(done_neg)}/{len(neg_shards)} done "
              f"(fail-fast 策略; gate 检查在主 mine 之前做, 但现在先查 gate)")

        # 检查 gate (用 0.05 作为兜底 real_d_rate)
        neg_gate = check_neg_control_gate(done_neg)
        print(f"[v2-chain] neg_control_gate: "
              f"{'PASS' if neg_gate['overall_pass'] else 'FAIL'} "
              f"({neg_gate['n_pass']}/{neg_gate['n_controls']})")

        if not neg_gate["overall_pass"]:
            print("[v2-chain] *** FAIL-CLOSED: 负对照未通过, 拒绝进入主实验。"
                   "v2 协议禁止。", file=sys.stderr)
            # 仍然生成manifest/failure, exit 3
            failures = build_failure_manifest(neg_shards, neg_gate)
            manifest = build_campaign_manifest(
                campaign_id, protocol, neg_shards, phases,
                neg_gate, failures, str(campaign_root))
            write_ledger(campaign_root, manifest)
            print(f"[v2-chain] campaign ledger: {campaign_root / 'trail_ledger.json'}")
            sys.exit(3)

        # ── 8. 通过后才允许主实验 ──
        print(f"\n[v2-chain] === PHASE 2: 主 mine ({len(phases['phase_2_mine_main'])} "
              f"shards) ===")
        main_shards = phases["phase_2_mine_main"]
        t0 = time.time()

        if args.workers > 1:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            print(f"[v2-chain] 并行 worker={args.workers}")
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                fut_map = {}
                for s in main_shards:
                    fut = pool.submit(run_shard, s, campaign_root)
                    fut_map[fut] = s["shard_id"]
                for fut in as_completed(fut_map):
                    sid = fut_map[fut]
                    try:
                        res = fut.result()
                        st = res.get("_stats", {})
                        print(f"  [{sid}] pass={st.get('n_mine_passed','?')}/"
                              f"{st.get('n_attempts','?')} "
                              f"rate={st.get('pass_rate','?'):.4f} "
                              f"elapsed={res.get('_elapsed_s',0):.0f}s")
                        # update shard map
                        for s in main_shards:
                            if s["shard_id"] == sid:
                                s.update(res)
                                break
                    except Exception as e:
                        print(f"  [{sid}] ERROR: {e}")
                        for s in main_shards:
                            if s["shard_id"] == sid:
                                s["_status"] = "failed"
                                s["_error"] = str(e)
                                break
        else:
            for s in main_shards:
                try:
                    res = run_shard(s, campaign_root)
                    s.update(res)
                    st = res.get("_stats", {})
                    print(f"  [{s['shard_id']}] pass="
                          f"{st.get('n_mine_passed','?')}/{st.get('n_attempts','?')} "
                          f"rate={st.get('pass_rate','?'):.4f} "
                          f"elapsed={res.get('_elapsed_s',0):.0f}s")
                except Exception as e:
                    s["_status"] = "failed"
                    s["_error"] = str(e)
                    print(f"  [{s['shard_id']}] ERROR: {e}")
                    continue  # fail-soft on main: 收集所有失败

        t_main = time.time() - t0
        print(f"[v2-chain] phase-2 elapsed: {t_main:.0f}s ({t_main/60:.0f}min)")

        # ── 9-10. select/outer/bootstrap ──
        # Current implementation stops at mine.  This is a hard release failure,
        # not a TODO that may still exit 0 and be mistaken for completed evidence.
        print("[v2-chain] select/outer/bootstrap 尚未实现 — 发布门禁必失败")

        # ── 11. 失败清单 ──
        # 重新计算 neg_gate, 现在有 real_d_rates
        main_d_shards = [s for s in main_shards
                         if s.get("_strategy_stats", {}).get("D_thompson_tpe")]
        real_d_rates = {}
        for s in main_d_shards:
            seed = s["seed"]
            pr = s.get("_strategy_stats", {}).get(
                "D_thompson_tpe", {}).get("pass_rate", 0)
            if seed not in real_d_rates:
                real_d_rates[seed] = pr
            real_d_rates[seed] = max(real_d_rates.get(seed, 0), pr)
        neg_gate = check_neg_control_gate(done_neg, real_d_rates)
        print(f"[v2-chain] neg_gate (with real D rates): "
              f"{'PASS' if neg_gate['overall_pass'] else 'FAIL'} "
              f"({neg_gate['n_pass']}/{neg_gate['n_controls']})")

        all_shards = neg_shards + main_shards
        failures = build_failure_manifest(all_shards, neg_gate)
        failures.append({
            "shard_id": "release_select_outer",
            "status": "failed",
            "reason": ("select/outer/paired bootstrap 未实现；mine 结果不得发布为"
                       "智能搜索有效性或样本外证据"),
        })

        # ── 12-13. manifest + ledger ──
        multiplicity = build_campaign_governance(
            campaign_root, protocol, campaign_id)
        if any(multiplicity.get(k) != "computed" for k in
               ("dsr_status", "pbo_status", "reality_check_status")):
            failures.append({
                "shard_id": "release_multiplicity",
                "status": "failed",
                "reason": ("缺少同池同窗逐候选净收益矩阵：DSR/PBO/Bootstrap "
                           "Reality Check 未形成可发布裁决"),
            })
        manifest = build_campaign_manifest(
            campaign_id, protocol, all_shards, phases,
            neg_gate, failures, str(campaign_root))
        manifest["multiple_testing"] = multiplicity
        ledger_p = write_ledger(campaign_root, manifest)
        print(f"[v2-chain] campaign ledger: {ledger_p}")

        # ── 汇总打印 ──
        if manifest["shard_stats"]["overall_pass_rate"]:
            print(f"[v2-chain] overall pass rate: "
                  f"{manifest['shard_stats']['overall_pass_rate']:.4f}")

        if failures:
            print(f"[v2-chain] failures: {len(failures)}")
            for f in failures:
                print(f"  {f['shard_id']}: {f.get('reason', f.get('error','?'))}")

        # 退出码: 0=全部通过, 3=有失败
        sys.exit(3 if failures else 0)

    # ── --manifest (重新生成) ──
    if args.manifest:
        # 从 campaign_root 已有产物重新构建
        neg_dir = campaign_root / "neg"
        main_dir = campaign_root / "main"
        completed = []
        for d in [neg_dir, main_dir]:
            if not d.exists():
                continue
            for strategy_dir in d.iterdir():
                if not strategy_dir.is_dir():
                    continue
                for seed_dir in strategy_dir.iterdir():
                    report_p = seed_dir / "shard_report.json"
                    if report_p.exists():
                        rep = json.loads(report_p.read_text(encoding="utf-8"))
                        shard = rep.get("shard", {})
                        shard["_status"] = "done"
                        shard["_report_path"] = str(report_p)
                        shard["_elapsed_s"] = rep.get("elapsed_s", 0)
                        primary_stats, strategy_stats = summarize_strategy_runs(
                            rep, shard.get("kind", "main"))
                        shard["_strategy_stats"] = strategy_stats
                        shard["_stats"] = primary_stats
                        completed.append(shard)

        if not completed:
            print(f"[v2-chain] {campaign_root} 无可用的已产产物", file=sys.stderr)
            sys.exit(2)

        # 重新分组
        neg_completed = [s for s in completed if s.get("kind", "") != "main"]
        main_completed = [s for s in completed if s.get("kind", "") == "main"]
        all_completed = neg_completed + main_completed

        # neg gate
        main_d = [s for s in main_completed
                  if s.get("_strategy_stats", {}).get("D_thompson_tpe")]
        real_d_rates = {}
        for s in main_d:
            seed = s["seed"]
            pr = s.get("_strategy_stats", {}).get(
                "D_thompson_tpe", {}).get("pass_rate", 0)
            real_d_rates[seed] = max(real_d_rates.get(seed, 0), pr)
        neg_gate = check_neg_control_gate(neg_completed, real_d_rates)

        failures = build_failure_manifest(completed, neg_gate)
        failures.append({
            "shard_id": "release_select_outer", "status": "failed",
            "reason": "select/outer/paired bootstrap 未实现；禁止发布有效性结论",
        })
        multiplicity = build_campaign_governance(
            campaign_root, protocol, campaign_id)
        if any(multiplicity.get(k) != "computed" for k in
               ("dsr_status", "pbo_status", "reality_check_status")):
            failures.append({
                "shard_id": "release_multiplicity", "status": "failed",
                "reason": "逐候选净收益矩阵不完整，多重检验裁决证据不足",
            })
        manifest = build_campaign_manifest(
            campaign_id, protocol, all_completed, phases,
            neg_gate, failures, str(campaign_root))
        manifest["multiple_testing"] = multiplicity
        manifest_p = campaign_root / "trail_ledger.json"
        manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, default=str, indent=2))
        print(f"[v2-chain] manifest regenerated: {manifest_p}")
        print(f"[v2-chain] shards: {len(all_completed)} total, "
              f"neg_gate={'PASS' if neg_gate.get('overall_pass') else 'FAIL'}")
        sys.exit(3 if failures else 0)


if __name__ == "__main__":
    main()
