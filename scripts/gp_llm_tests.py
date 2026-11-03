# -*- coding: utf-8 -*-
"""gp_llm_tests — 裁定顺序第8项 (GP/符号回归 受限DSL AST + LLM 增强边界) 回归。

独立脚本 (不接入 tests/test_inventory.json, 避免触发封存回归)。两组:
  G 组: gp_ast 变异/交叉 — 产出必过 static_check+词表白名单、确定性、
        失败回退 fail-closed、与 runner 集成 (E 的 ast_* 记录真实过闸);
  L 组: llm_bounds 五种允许贡献/四条硬禁令 — 判定字段拒收、外层视图拒收、
        hypothesis 必带证据锚、candidate_dsl 必过 static_check 闸门。
输出: [OK]/[FAIL] 行 + 末行 JSON footer {passed,total,status}。
"""
import json
import random
import re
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
from certalpha.factor_search import dsl, gp_ast, llm_bounds  # noqa: E402
from certalpha.factor_search.llm_bounds import LLMBoundaryError  # noqa: E402
from certalpha.factor_search.static_checks import static_check  # noqa: E402
from certalpha.factor_search.v2_arms import (STRAT_A, STRAT_E, STRATEGIES,  # noqa: E402
                                             dsl_fingerprint)
from certalpha.factor_search.v2_runner import run_comparison  # noqa: E402
from v2_search_compare import synthetic_evaluator  # noqa: E402

RES = []


def check(name, cond, detail=""):
    RES.append(bool(cond))
    print(f"[{'OK' if cond else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""),
          flush=True)


def raises(fn, *a, **kw):
    try:
        fn(*a, **kw)
        return False
    except LLMBoundaryError:
        return True
    except Exception as e:                      # 其他异常也算未按边界失败
        print(f"    [note] 意外异常 {type(e).__name__}: {e}")
        return False


def seed_exprs():
    return [
        dsl.build("mom_vs_center", {"X": "close", "w": 20, "direction": 1,
                                    "transform": "identity"}),
        dsl.build("flow_activity", {"V": "volume", "w": 40, "direction": 1,
                                    "transform": "identity"}),
        dsl.build("pv_corr", {"X": "close", "V": "volume", "w": 10,
                              "direction": -1, "transform": "identity"}),
        dsl.build("vol_ratio", {"X": "open", "wp": (5, 40), "direction": 1,
                                "transform": "rank"}),
        dsl.build("range_position", {"w": 20, "direction": 1,
                                     "transform": "identity"}),
    ]


# ── G1 变异产出必过 static_check + 词表白名单, 且不等于亲本 ───────────────────
exprs = seed_exprs()
bad, n_out = [], 0
for e in exprs:
    rng = random.Random(11)
    for _ in range(8):
        out = gp_ast.mutate(e, rng)
        if out is None:
            continue
        n_out += 1
        try:
            gp_ast.assert_whitelist(out)
            sc = static_check(out)
            if not sc.get("ok") or out == e:
                bad.append((e, out, sc.get("reason")))
        except AssertionError as ex:
            bad.append((e, out, str(ex)))
check("G1 变异产出全部过 static_check+词表白名单且不等于亲本",
      n_out >= 10 and not bad, f"n_out={n_out} bad={bad[:2]}")

# ── G2 确定性: 同种子 propose 序列逐位一致 ────────────────────────────────────
def seq(seed):
    rng = random.Random(seed)
    return [gp_ast.propose(exprs, rng) for _ in range(10)]
check("G2 同种子 propose 序列逐位一致", seq(7) == seq(7), str(seq(7))[:120])

# ── G3 交叉: 共享算子对可产出合法子 ───────────────────────────────────────────
p1, p2 = exprs[0], exprs[1]        # mom_vs_center × flow_activity 共享 ts_mean
kids = [gp_ast.crossover(p1, p2, random.Random(s)) for s in range(10)]
kids = [k for k in kids if k]
ok = all(k not in (p1, p2) and static_check(k)["ok"] and
         (gp_ast.assert_whitelist(k) is None) for k in kids)
check("G3 交叉产出合法且不等于双亲 (10 种子)", bool(kids) and ok,
      f"n_kids={len(kids)}")

# ── G4 深度炸弹亲本: 不放行越限子 (要么 None 要么过闸) ────────────────────────
deep = "rank(rank(rank(rank(rank(rank(rank(close)))))))"
bad4 = []
for _ in range(20):
    out = gp_ast.mutate(deep, random.Random(3))
    if out is not None and not static_check(out)["ok"]:
        bad4.append(out)
check("G4 越限亲本的子必须回退 (None) 或过闸", not bad4, str(bad4[:1]))

# ── G5 垃圾输入: 返回 None 不抛异常 ──────────────────────────────────────────
check("G5a 语法错输入 mutate→None 不抛",
      gp_ast.mutate("close /", random.Random(1)) is None)
check("G5b 全垃圾 pop propose→None",
      gp_ast.propose(["???", "", None], random.Random(1)) is None)

# ── G6 词表白名单审计: 越界 AST 必炸 ─────────────────────────────────────────
def explodes(src):
    try:
        gp_ast.assert_whitelist(src)
        return False
    except AssertionError:
        return True
check("G6 Attribute/Subscript/任意调用被拒",
      explodes("close.__class__") and explodes("close[0]") and
      explodes("__import__('os')") and explodes("exec('x=1')"))

# ── G7 runner 集成: E 的 ast_* 记录真实存在且逐条过闸, A 基线在场 ────────────
out7 = Path(tempfile.mkdtemp(prefix="gp_ast_run_"))
rep = run_comparison(synthetic_evaluator, strategies=STRATEGIES,
                     seeds=(42,), budget=36, cold=4, batch_size=10, n_batches=8,
                     top_arms=3, out_dir=out7,
                     ctx={"protocol_sha16": "x", "data_hash": "y", "gates": {},
                          "neg_control": {"kind": "none"}, "evaluator_tag": "t",
                          "dsl_fingerprint": dsl_fingerprint(), "mode": "t"})
ast_recs, bad7 = [], []
for f in out7.glob("**/candidate_ledger.jsonl"):
    for line in f.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        meta = r.get("search_meta") or {}
        if str(meta.get("op", "")).startswith("ast_"):
            ast_recs.append(r)
            e = r.get("expression")
            if not e or not static_check(e).get("ok"):
                bad7.append((meta.get("op"), e))
            else:
                try:
                    gp_ast.assert_whitelist(e)
                except AssertionError as ex:
                    bad7.append((meta.get("op"), str(ex)))
check("G7a 对照公平性过 + E 产出真实 ast_* 记录",
      rep["fairness"]["ok"] is True and len(ast_recs) >= 1,
      f"fair={rep['fairness']['ok']} ast_recs={len(ast_recs)}")
check("G7b ast_* 记录逐条过 static_check+白名单", not bad7, str(bad7[:2]))
stats = {r["strategy"]: r["stats"] for r in rep["runs"]}
check("G7c 同预算硬约束 (A=E=36 步)",
      stats[STRAT_A]["n_attempts"] == stats[STRAT_E]["n_attempts"] == 36,
      str({k: v["n_attempts"] for k, v in stats.items()}))

# ── G8 A/B 不带 expr 覆盖 (AST 层只属于 E) ───────────────────────────────────
out8 = Path(tempfile.mkdtemp(prefix="gp_noast_"))
run_comparison(synthetic_evaluator, strategies=STRATEGIES, seeds=(1,), budget=8,
               cold=2, batch_size=10, n_batches=8, top_arms=3, out_dir=out8,
               ctx={"protocol_sha16": "x", "data_hash": "y", "gates": {},
                    "neg_control": {"kind": "none"}, "evaluator_tag": "t",
                    "dsl_fingerprint": dsl_fingerprint(), "mode": "t"})
has_expr = False
for f in out8.glob("**/candidate_ledger.jsonl"):
    for line in f.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("generator") != STRAT_A:      # AST 覆盖只属 E, 只查 A 自己的行
            continue
        if "expr" in (r.get("search_meta") or {}):
            has_expr = True
check("G8 A 不产生 expr 覆盖 (meta 无 expr 键)", not has_expr)

# ── L1 五种允许贡献全部接受 ───────────────────────────────────────────────────
okk = []
okk.append(llm_bounds.validate({"kind": "hypothesis", "content": "量价背离反映流动性耗竭",
                                "evidence_anchor": "paper#p12"}))
okk.append(llm_bounds.validate({"kind": "mechanism", "content": "换手率上升压缩信息扩散",
                                "evidence_anchor": "ev_card#007"}))
okk.append(llm_bounds.validate({"kind": "candidate_dsl", "content": "候选表达式",
                                "expression": "close / ts_mean(close, 20) - 1"}))
okk.append(llm_bounds.validate({"kind": "failure_summary",
                                "content": "窗口 60 在高换手期失效",
                                "steps": ["S3", "S7"]}))
okk.append(llm_bounds.validate({"kind": "test_draft", "content": "补一条负对照草案"}))
check("L1 五种允许贡献全部接受", len(okk) == 5 and
      all(x["kind"] in llm_bounds.KINDS for x in okk))

# ── L2 判定字段/越界 kind/outer 视图 → 拒收 ──────────────────────────────────
check("L2a kind 白名单 (未知 kind 拒)",
      raises(llm_bounds.validate, {"kind": "verdict", "content": "x"}))
check("L2b 有效性判定字段拒 (顶层 passed / 嵌套 verdict / outer)",
      raises(llm_bounds.validate, {"kind": "failure_summary", "content": "x",
                                   "passed": 1}) and
      raises(llm_bounds.validate, {"kind": "hypothesis", "content": "x",
                                   "evidence_anchor": "a",
                                   "metrics": {"verdict": "valid"}}) and
      raises(llm_bounds.validate, {"kind": "failure_summary", "content": "x",
                                   "outer_ic": 0.03}))
check("L2c outer/holdout 视图拒 (view 字段)",
      raises(llm_bounds.validate, {"kind": "failure_summary", "content": "x",
                                   "view": "holdout"}) and
      raises(llm_bounds.validate, {"kind": "failure_summary", "content": "x",
                                   "view": "outer"}))

# ── L3 hypothesis/mechanism 必带证据锚 ────────────────────────────────────────
check("L3 无锚 hypothesis 拒 + 空白锚拒",
      raises(llm_bounds.validate, {"kind": "hypothesis", "content": "x"}) and
      raises(llm_bounds.validate, {"kind": "mechanism", "content": "x",
                                   "evidence_anchor": "   "}))

# ── L4 candidate_dsl 必过 static_check 闸门 ──────────────────────────────────
bomb = "rank(rank(rank(rank(rank(rank(rank(rank(rank(close)))))))))"
check("L4 candidate_dsl 越限/语法错拒 + 合法过",
      raises(llm_bounds.validate, {"kind": "candidate_dsl", "content": "x",
                                   "expression": bomb}) and
      raises(llm_bounds.validate, {"kind": "candidate_dsl", "content": "x",
                                   "expression": "close /"}) and
      llm_bounds.validate({"kind": "candidate_dsl", "content": "x",
                           "expression": "ts_mean(close, 20)"})["canonical_hash"])

# ── L5 上下文白名单: mine 放行且不含 outer/holdout, 其余视图拒 ───────────────
ctx = llm_bounds.build_context("mine")
dump = json.dumps(ctx, ensure_ascii=False, default=str)
check("L5 build_context(mine) 不含 outer/holdout 且 outer 视图拒",
      not re.search(r"outer|holdout|hold_out", dump, re.I) and
      raises(llm_bounds.build_context, "outer") and
      raises(llm_bounds.build_context, "holdout"))

# ── L6 candidate_dsl 提案路径: 进统一 evaluator 坐标, 假设类不产提案 ─────────
prop = llm_bounds.payload_to_proposal({"kind": "candidate_dsl", "content": "x",
                                       "expression": "ts_delta(close, 5)"})
check("L6 提案坐标合法 + 非 candidate 类无提案",
      isinstance(prop, tuple) and prop[0] == 0 and
      prop[1]["direction"] in (1, -1) and prop[2] == "ts_delta(close, 5)" and
      llm_bounds.payload_to_proposal(
          {"kind": "hypothesis", "content": "x", "evidence_anchor": "a"}) is None)

# ── L7 规范化载荷序列化稳定 ──────────────────────────────────────────────────
a = llm_bounds.to_json({"kind": "test_draft", "content": "草案"})
b = llm_bounds.to_json({"content": "草案", "kind": "test_draft"})
check("L7 to_json 字段序稳定", a == b, a)

# ── footer ───────────────────────────────────────────────────────────────────
total, passed = len(RES), int(sum(RES))
print(f"\n[{'ALL PASS' if passed == total else 'SOME FAIL'}] {passed}/{total}")
print(json.dumps({"passed": passed, "total": total,
                  "status": "pass" if passed == total else "fail"},
                 ensure_ascii=False))
sys.exit(0 if passed == total else 1)
