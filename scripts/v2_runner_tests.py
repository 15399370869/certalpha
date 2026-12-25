# -*- coding: utf-8 -*-
"""v2_runner_tests — 裁定顺序第7项 (v2 多种子智能搜索对照) 回归。

独立脚本 (不接入 tests/test_inventory.json, 避免触发封存回归)。三层验证:
  策略层 (V4-V8 驱动 searcher 本体) / runner 层 (V1-V3,V9,V10,V12 真跑对照) /
  CLI 层 (V11 --selftest 子进程)。合成评估器 metrics.synthetic=true, 只验机制不冒充质量。
输出: [OK]/[FAIL] 行 + 末行 JSON footer {passed,total,status}。
"""
import itertools
import json
import shutil
import subprocess
import sys
# 统一 UTF-8 输出 (审计2026-10-11 P1): Windows GBK 环境直跑不得因治理符号崩溃
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from certalpha.factor_search import dsl  # noqa: E402
from certalpha.factor_search.v2_arms import (STRAT_A, STRAT_B, STRAT_C, STRAT_D,  # noqa: E402
                                             STRAT_E, STRATEGIES, dsl_fingerprint,
                                             make_searcher)
from certalpha.factor_search.v2_runner import run_comparison  # noqa: E402
from v2_search_compare import synthetic_evaluator  # noqa: E402

RES = []
N = dsl.N_ARMS
PY = REPO / ".venv" / "Scripts" / "python.exe"


def check(name, cond, detail=""):
    RES.append(bool(cond))
    print(f"[{'OK' if cond else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""),
          flush=True)


def rec(r, passed=True, evaluated=True):
    return {"evaluated": evaluated, "passed": passed, "reward": r}


def params_in_space(arm_i, params):
    space = dsl.ARMS[arm_i]["space"]
    return set(params) == set(space) and all(
        params[k] in list(v) for k, v in space.items())


def drive(searcher, budget, rec_fn):
    """走 budget 步 next/observe, 返回 (arm序列, params序列, meta序列)。"""
    arms, pms, metas = [], [], []
    for t in range(budget):
        arm_i, params, meta = searcher.next(t)
        arms.append(arm_i); pms.append(params); metas.append(meta)
        searcher.observe(t, arm_i, params, rec_fn(t, arm_i))
    return arms, pms, metas


def mk(strategy, seed=42, budget=60, cold=20, bs=10, nb=8, top=3):
    return make_searcher(strategy, seed=seed, budget=budget, cold=cold,
                         batch_size=bs, n_batches=nb, top_arms=top)


# ── V1 五策略与 A 必留 ────────────────────────────────────────────────────────
want = ("A_stratified_random", "B_rule_grid", "C_tpe_only", "D_thompson_tpe",
        "E_dsl_gp")
check("V1a 五策略名与裁定原文一致", STRATEGIES == want, str(STRATEGIES))
try:
    run_comparison(synthetic_evaluator, strategies=(STRAT_B, STRAT_C), seeds=(1,),
                   budget=5, cold=2, batch_size=10, n_batches=8, top_arms=3,
                   out_dir=Path(tempfile.mkdtemp(prefix="v2_noA_")),
                   ctx={"protocol_sha16": "x", "data_hash": "y", "gates": {},
                        "neg_control": {"kind": "none"}, "evaluator_tag": "t",
                        "dsl_fingerprint": dsl_fingerprint(), "mode": "t"})
    check("V1b 缺 A 基线 fail-closed", False, "未抛错")
except RuntimeError as e:
    check("V1b 缺 A 基线 fail-closed", "基线" in str(e), str(e)[:80])

# ── V4 A 无反馈: 评估结果不同 → 轨迹不变 ──────────────────────────────────────
a1 = drive(mk(STRAT_A), 60, lambda t, i: rec(1.0, True))
a2 = drive(mk(STRAT_A, seed=42), 60, lambda t, i: rec(-1.0, False))
check("V4a A 分层随机轨迹与反馈无关 (全过 vs 全败一致)",
      a1[0] == a2[0] and a1[1] == a2[1])
cnt = {i: a1[0].count(i) for i in range(N)}
check("V4b A 臂分层均衡 (计数差 ≤1)", max(cnt.values()) - min(cnt.values()) <= 1,
      str(cnt))
check("V4c A 参数全部在 DSL 空间内",
      all(params_in_space(i, p) for i, p in zip(a1[0], a1[1])))

# ── V5 B 规则网格: 确定性 + 反馈无关 + 与独立重算一致 ─────────────────────────
b1 = drive(mk(STRAT_B), 60, lambda t, i: rec(0.0, False))
b2 = drive(mk(STRAT_B, seed=7), 60, lambda t, i: rec(9.9, True))   # 种子也不影响 B
check("V5a B 网格轨迹与反馈/种子无关", b1[0] == b2[0] and b1[1] == b2[1])
ok_grid = True
for t, (arm_i, params) in enumerate(zip(b1[0], b1[1])):
    keys = list(dsl.ARMS[arm_i]["space"].keys())
    combos = list(itertools.product(*(list(v) for v in dsl.ARMS[arm_i]["space"].values())))
    want_arm = t % N
    want_combo = combos[(t // N) % len(combos)]
    if arm_i != want_arm or params != dict(zip(keys, want_combo)):
        ok_grid = False
        break
check("V5b B 序列 = 臂轮转 × 空间笛卡尔积字典序 (独立重算一致)", ok_grid)

# ── V6 C TPE-only: 臂分层轮转 + 参数学 ───────────────────────────────────────
c = mk(STRAT_C)
carms, cpm, cmeta = drive(c, 60, lambda t, i: rec(0.5 + (i % 3) * 0.1, True))
ccnt = {i: carms.count(i) for i in range(N)}
check("V6a C 臂分层轮转 (计数差 ≤1)", max(ccnt.values()) - min(ccnt.values()) <= 1,
      str(ccnt))
check("V6b C 参数在空间内", all(params_in_space(i, p) for i, p in zip(carms, cpm)))
check("V6c C 的 TPE 接受了观察 (min_obs 后有后验数据)",
      sum(len(v) for v in c.tpe.obs.values()) == 60)

# ── V7 D Thompson+TPE: 冷启动分层 + 后验只收已评估候选 ────────────────────────
d = mk(STRAT_D, budget=100, cold=40)
dcnt_eval, dpass = {}, 0
arms7, pm7, meta7 = [], [], []
for t in range(100):
    arm_i, params, meta = d.next(t)
    arms7.append(arm_i); pm7.append(params); meta7.append(meta)
    ev = (t % 7 != 0)                       # 每7步一个静态/查重拒绝 (未评估)
    r = rec(0.4 if arm_i == 2 else -0.2, (arm_i == 2), evaluated=ev)
    d.observe(t, arm_i, params, r)
cold_cnt = {i: arms7[:40].count(i) for i in range(N)}
check("V7a D 冷启动 40 步严格分层 (20臂×2)",
      max(cold_cnt.values()) - min(cold_cnt.values()) <= 1, str(cold_cnt))
n_eval = sum(1 for t in range(100) if t % 7 != 0)
check("V7b D bandit 后验条数 = 已评估步数 (拒绝不进后验)",
      d.bandit.n_obs == n_eval, f"n_obs={d.bandit.n_obs} want={n_eval}")
check("V7c D 参数在空间内且带批次元数据",
      all(params_in_space(i, p) for i, p in zip(arms7, pm7))
      and meta7[40]["op"] == "thompson_top" and meta7[0]["op"] == "cold_stratified")
check("V7d D 后期向高通过臂集中 (臂2 步数 > 均匀期望)",
      arms7[40:].count(2) > 60 / N, f"arm2_post={arms7[40:].count(2)}")

# ── V8 E 受限 DSL GP ─────────────────────────────────────────────────────────
e = mk(STRAT_E, budget=60)
earms, epm, emeta = drive(e, 60, lambda t, i: rec(float(t % 10), True))
check("V8a E 参数全部在 DSL 空间内 (交叉/变异不越界)",
      all(params_in_space(i, p) for i, p in zip(earms, epm)))
n_cold = sum(1 for m in emeta if m["op"] == "cold_init")
EVOLVED = {"crossover_mutate", "ast_mutate", "ast_crossover"}   # 裁定第8项: E 现含 AST 层
n_gp = sum(1 for m in emeta if m["op"] == "crossover_mutate")
n_ast = sum(1 for m in emeta if str(m["op"]).startswith("ast_"))
check("V8b E 冷启动恰好 INIT_QUOTA 步, 其余为参数层或 AST 层 (op 词表穷尽)",
      n_cold == 4 and n_gp + n_ast == 56 and n_ast >= 1 and
      all(m["op"] in EVOLVED or m["op"] == "cold_init" for m in emeta),
      f"cold={n_cold} param={n_gp} ast={n_ast}")
check("V8c E 演化个体记录亲本索引且亲本先被评估 (参数层+AST 层)",
      all(0 <= m["parents"][0] < i and 0 <= m["parents"][1] < i
          for i, m in enumerate(emeta) if m["op"] in EVOLVED)
      and (n_gp + n_ast) > 0)

# ── V9 查重: 同式二次评估 → duplicate_of ─────────────────────────────────────
params9 = {"direction": 1, "transform": "identity",
           **{k: list(v)[0] for k, v in dsl.ARMS[0]["space"].items()
              if k not in ("direction", "transform")}}
st9 = {"dup_seen": {}, "strategy": "T", "seed": 1}
r1 = synthetic_evaluator(st9, 0, params9)
r2 = synthetic_evaluator(st9, 0, params9)
check("V9 同表达式二次评估判 duplicate_of 且不重评",
      r1.get("evaluated") is True
      and str(r2.get("rejection_reason", "")).startswith("duplicate_of:")
      and r2.get("evaluated") is False, str(r2.get("rejection_reason"))[:70])

# ── V10/V12 runner 全链 + 公平性 + 账本 ──────────────────────────────────────
budget_f, seeds_f = 40, (42, 43)
out_f = Path(tempfile.mkdtemp(prefix="v2_full_"))
ctx = {"protocol_sha16": "p16", "data_hash": "dhash", "gates": {"g": 1},
       "neg_control": {"kind": "input", "seed": 7},
       "evaluator_tag": "synthetic_v1", "prior_canonicals": (),
       "mode": "unit", "dsl_fingerprint": dsl_fingerprint()}
rep = run_comparison(synthetic_evaluator, strategies=STRATEGIES, seeds=seeds_f,
                     budget=budget_f, cold=14, batch_size=10, n_batches=8,
                     top_arms=3, out_dir=out_f, ctx=ctx)
checks_ok = all(rep["fairness"]["checks"].values())
check("V10a 公平性核账全过", rep["fairness"]["ok"] and checks_ok,
      str([k for k, v in rep["fairness"]["checks"].items() if not v]))
check("V10b 5策略 × 2种子 = 10 runs, 每 run 预算齐",
      len(rep["runs"]) == 10 and all(r["stats"]["n_attempts"] == budget_f
                                     for r in rep["runs"]))
check("V10c 单一评估器/负对照/DSL/协议-数据指纹",
      rep["evaluator_tag"] == "synthetic_v1"
      and rep["neg_control"] == ctx["neg_control"]
      and rep["dsl_fingerprint"] == dsl_fingerprint()
      and rep["protocol_sha16"] == "p16" and rep["data_hash"] == "dhash")
ledger_ok, gen_ok = True, True
for stg in STRATEGIES:
    for sd in seeds_f:
        lp = out_f / stg / f"seed{sd}" / "candidate_ledger.jsonl"
        rows = [json.loads(x) for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]
        if len(rows) != budget_f:
            ledger_ok = False
        if any(r.get("generator") != stg for r in rows):
            gen_ok = False
check("V12a 各 campaign 账本行数 == 预算", ledger_ok)
check("V12b 账本 generator 字段 == 策略名 (同 select/outer 可分辨)", gen_ok)

# ── V3 确定性: 同种子重跑轨迹逐位一致 ────────────────────────────────────────
out_f2 = Path(tempfile.mkdtemp(prefix="v2_full2_"))
rep2 = run_comparison(synthetic_evaluator, strategies=STRATEGIES, seeds=seeds_f,
                      budget=budget_f, cold=14, batch_size=10, n_batches=8,
                      top_arms=3, out_dir=out_f2, ctx=ctx)
t1 = [r["trace"] for r in rep["runs"]]
t2 = [r["trace"] for r in rep2["runs"]]
check("V3 同种子同预算 → 五策略轨迹逐位一致 (确定性)", t1 == t2)

# ── V11 CLI --selftest 子进程 ────────────────────────────────────────────────
out_c = Path(tempfile.mkdtemp(prefix="v2_cli_"))
r = subprocess.run([str(PY), "scripts/v2_search_compare.py", "--selftest",
                    "--seeds", "42,43", "--out", str(out_c)],
                   cwd=str(REPO), capture_output=True, encoding="utf-8",
                   errors="replace", timeout=300)
rep_p = out_c / "comparison_report.json"
rep_j = json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.exists() else {}
check("V11 CLI --selftest exit 0 + 报告落盘 + 公平性过 + 模式标注合成",
      r.returncode == 0 and rep_p.exists() and rep_j.get("fairness", {}).get("ok")
      is True and rep_j.get("mode") == "selftest_synthetic",
      f"rc={r.returncode} {r.stderr[-120:] if r.stderr else ''}")

# ── V13 审计2026-10-11 P0: --campaign-v2 按 v2 协议 status fail-closed ─────────
r = subprocess.run([str(PY), "scripts/v2_search_compare.py", "--campaign-v2"],
                   cwd=str(REPO), capture_output=True, encoding="utf-8",
                   errors="replace", timeout=120)
prv2 = json.loads((REPO / "profiles" / "pku_certalpha" /
                   "factor_lab_validation_protocol_v2.json").read_text(encoding="utf-8"))
exp_rc = 0 if prv2.get("status") == "runnable" else 3
check("V13 --campaign-v2 按协议 status 分派 (draft→exit3 拒绝启动)",
      r.returncode == exp_rc,
      f"status={prv2.get('status')} rc={r.returncode} {(r.stdout or '')[-160:]}")
out13 = r.stdout or ""
check("V13b 拒绝时打印钉表 (16种子/480/4策略/32负对照) 与原因",
      prv2.get("status") == "runnable" or (
          "draft_not_runnable" in out13 and '"n_seeds": 16' in out13
          and '"budget_per_strategy_fold_seed": 480' in out13
          and "32 runs" in out13 and "[REFUSED" in out13))

# ── V14 审计2026-10-11 P0: "full" 语义废除, 默认改 exploratory_mine_only ───────
src_cli = (REPO / "scripts" / "v2_search_compare.py").read_text(encoding="utf-8")
src_run = (REPO / "certalpha" / "factor_search" / "v2_runner.py").read_text(encoding="utf-8")
check("V14 命名契约: mode=exploratory_mine_only 且无残留 'full' 默认",
      'MODE_PILOT = "exploratory_mine_only"' in src_cli
      and 'mode = "smoke" if args.smoke else "full"' not in src_cli
      and 'ctx.get("mode", "full")' not in src_run
      and 'ctx.get("mode", "exploratory_mine_only")' in src_run)

# ── V15 审计2026-10-11 P0: campaign 模式 CLI 覆盖被钉死 ──────────────────────
r2 = subprocess.run([str(PY), "scripts/v2_search_compare.py",
                     "--campaign-v2", "--seeds", "42"],
                    cwd=str(REPO), capture_output=True, encoding="utf-8",
                    errors="replace", timeout=120)
check("V15 campaign 模式下 CLI 覆盖被钉死拒绝",
      r2.returncode != 0 and "CLI 覆盖被钉死拒绝" in (r2.stdout or "")
      and "seeds=42" in (r2.stdout or ""),
      f"rc={r2.returncode} {(r2.stdout or '')[-160:]}")

# ── footer ───────────────────────────────────────────────────────────────────
total, passed = len(RES), int(sum(RES))
print(f"\n[{'ALL PASS' if passed == total else 'SOME FAIL'}] {passed}/{total}")
print(json.dumps({"passed": passed, "total": total,
                  "status": "pass" if passed == total else "fail"},
                 ensure_ascii=False))
sys.exit(0 if passed == total else 1)
