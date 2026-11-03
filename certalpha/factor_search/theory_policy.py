# -*- coding: utf-8 -*-
"""theory_policy — 令文 §九「搜索侧接线」(确定性, 零 LLM)。

令文 §九 分工原文口径:

    论文证据  → 定义经济机制与字段族 → 生成受限 DSL 的 seed expressions → 带理论标签的模板臂
    Contextual Bandit → 在 mine 内选择下一批值得尝试的字段族/算子族/机制族
    TPE       → 选择窗口、平滑、rank、lag、阈值等条件参数
    遗传规划  → 在受限 DSL 内变异、交叉、简化表达式
    固定验证流水线 → 静态检查/时间因果/重复去除/mine/select/outer/负对照/成本/容量

`hypothesis_evidence_gate` 只产出**标签与准入函数**(theory_seed_arms / mine_admits)。
本模块把那一层接到搜索侧, 给出三件确定性的事:

1. **臂标签**: 每个 DSL 臂的 (字段族, 算子族) —— 由 `dsl.ARMS` 的**全参数组合**
   实例化后解析得出, 不靠人工维护映射表 (加臂即自动获得标签)。
2. **两池准入**: mine 池只放「其字段族至少有一条 VERIFIED_THEORY_CANDIDATE 支撑」
   的臂; 无证据支撑的臂落沙盒。登记表为空 → mine 池为空 (fail-closed: 任何方向
   都没有文献证据时, 搜索侧不得自行补理论)。
3. **运行时跨池泄漏拦截**: 声明 EXPLORATORY 的候选出现在 mine 池、或未获准入的臂
   被用于该池 → `PoolLeakError`, 调用方必须停下而不是降级放过 (§八 两池纪律)。

边界 (不得宣称):
  * 本层只决定「哪些方向配预算」与「哪个池能跑」, **不产生任何有效性结论**;
  * bandit 先验 (`theory_prior`) 只做**先验**, 不构成「有文献证据即保证有效」的语义
    (AlphaMemo §四: 正面证据只做先验, 复用历史成功会加剧过拟合);
  * 机制族 (mechanism_family) 由登记行携带, 本层**不从表达式反推经济机制** ——
    机制是论文侧的证据声明, 不是公式的性质。
"""
from __future__ import annotations

import ast
import itertools
import json
from pathlib import Path

from certalpha.factor_search import dsl
from certalpha.hypothesis_evidence_gate import (POOL_MINE, POOL_SANDBOX,
                                               _expr_fields, field_family, mine_admits)

BUDGET_MINE = "mine"
BUDGET_SANDBOX = "sandbox"
POOLS = (BUDGET_MINE, BUDGET_SANDBOX)

# 算子族判定优先级 (先命中者胜): 表示"这个臂主要在测什么结构"
_OPERATOR_FAMILY_ORDER = (
    ("co-movement", {"corr"}),
    ("volatility", {"ts_std"}),
    ("range", {"ts_max", "ts_min"}),
    ("momentum", {"ts_delta", "delay", "ts_rank", "ts_sum", "wma"}),
    ("level", {"ts_mean", "ema", "resi", "abs"}),
)


class PoolLeakError(RuntimeError):
    """跨池泄漏 / 未准入臂被使用 —— fail-closed: 调用方必须终止该次尝试,
    不得"降级放过"(§八: 两池必须进入不同预算池、不同报告、不同结论口径)。"""


# ---------------------------------------------------------------------------
# 臂标签 (确定性推导)
# ---------------------------------------------------------------------------

_ARM_CACHE: dict = {}


def _arm_expressions(arm_name: str) -> list:
    """臂的**全参数组合** → 表达式列表 (确定性; 与随机抽样无关)。"""
    if arm_name not in dsl.ARM_INDEX:
        raise KeyError(f"未知臂: {arm_name}")
    arm = dsl.ARMS[dsl.ARM_INDEX[arm_name]]
    keys = sorted(arm["space"])
    combos = itertools.product(*(arm["space"][k] for k in keys))
    return [dsl.build(arm_name, dict(zip(keys, combo))) for combo in combos]


def _arm_tokens(arm_name: str) -> tuple:
    fields, ops = set(), set()
    for expr in _arm_expressions(arm_name):
        fields |= _expr_fields(expr)
        for n in ast.walk(ast.parse(expr)):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                ops.add(n.func.id)
    return fields, ops


def operator_family(ops) -> str:
    """算子族标签 (按优先级: co-movement > volatility > range > momentum > level)。"""
    for fam, members in _OPERATOR_FAMILY_ORDER:
        if set(ops) & members:
            return fam
    return "other"


def arm_tags(arm_name: str) -> dict:
    """臂 → {field_family, operator_family, fields, operators}。"""
    if arm_name in _ARM_CACHE:
        return dict(_ARM_CACHE[arm_name])
    fields, ops = _arm_tokens(arm_name)
    ff = field_family(" + ".join(sorted(fields))) if fields else "other"
    tag = {"arm": arm_name, "field_family": ff,
           "operator_family": operator_family(ops),
           "fields": sorted(fields), "operators": sorted(ops)}
    _ARM_CACHE[arm_name] = tag
    return dict(tag)


def all_arm_tags() -> list:
    return [arm_tags(a["name"]) for a in dsl.ARMS]


# ---------------------------------------------------------------------------
# 登记表读取
# ---------------------------------------------------------------------------

def load_registry(path) -> tuple:
    """hypothesis_registry.jsonl → (rows, n_malformed)。文件不存在 → ([], 0)。"""
    p = Path(path)
    if not p.is_file():
        return [], 0
    rows, bad = [], 0
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        if isinstance(obj, dict):
            rows.append(obj)
        else:
            bad += 1
    return rows, bad


# ---------------------------------------------------------------------------
# 理论策略
# ---------------------------------------------------------------------------

class TheoryPolicy:
    """登记行 (理论标签) → 搜索侧的两池准入 + bandit 先验。

    rows: hypothesis_registry.jsonl 的行 (含 evidence_status / expression /
          mechanism_type / theory_tier / mine_eligible)。
    """

    def __init__(self, rows=None, *, mine_budget: int = 20,
                 sandbox_budget: int = 50, prior_beta: float = 0.5):
        self.rows = [r for r in (rows or []) if isinstance(r, dict)]
        self.mine_budget = int(mine_budget)
        self.sandbox_budget = int(sandbox_budget)
        self.prior_beta = float(prior_beta)
        self.evidence_by_field: dict = {}
        self.evidence_by_mechanism: dict = {}
        self.dropped_rows: list = []
        self.reviewed_expressions: set = set()
        self._build()

    # -- 统计口径 ----------------------------------------------------------
    def _build(self) -> None:
        for r in self.rows:
            st = (r.get("evidence_status") or "").strip()
            if st == POOL_MINE and not mine_admits(r):
                st = POOL_SANDBOX
            if st == POOL_MINE:
                from .canonicalize import canonical_hash
                self.reviewed_expressions.add(canonical_hash(str(r['expression'])))
            if st not in (POOL_MINE, POOL_SANDBOX):
                self.dropped_rows.append(
                    {"hypothesis_id": r.get("hypothesis_id") or "",
                     "evidence_status": st or "<空>",
                     "why": "NO_HYPOTHESIS/无状态, 不入任何池"})
                continue
            ff = field_family(str(r.get("expression") or ""))
            slot = self.evidence_by_field.setdefault(
                ff, {"VERIFIED": 0, "EXPLORATORY": 0, "mechanisms": {}, "rows": []})
            slot["VERIFIED" if st == POOL_MINE else "EXPLORATORY"] += 1
            slot["rows"].append(r.get("hypothesis_id") or "")
            mech = (r.get("mechanism_type") or "unspecified") or "unspecified"
            ms = self.evidence_by_mechanism.setdefault(
                mech, {"VERIFIED": 0, "EXPLORATORY": 0})
            ms["VERIFIED" if st == POOL_MINE else "EXPLORATORY"] += 1
            slot["mechanisms"][mech] = slot["mechanisms"].get(mech, 0) + 1

    @property
    def verified_field_families(self) -> set:
        return {k for k, v in self.evidence_by_field.items() if v["VERIFIED"] > 0}

    def field_evidence(self, ff: str) -> dict:
        return self.evidence_by_field.get(
            ff, {"VERIFIED": 0, "EXPLORATORY": 0, "mechanisms": {}, "rows": []})

    def mechanism_evidence(self, mech: str) -> dict:
        return self.evidence_by_mechanism.get(mech, {"VERIFIED": 0, "EXPLORATORY": 0})

    # -- 两池准入 ----------------------------------------------------------
    def decide(self, arm_name: str, pool: str) -> tuple:
        """→ (allow, reason, tags)。mine 池 fail-closed。"""
        if pool not in POOLS:
            raise ValueError(f"未知池 {pool!r}, 只支持 {POOLS}")
        tags = arm_tags(arm_name)
        ff = tags["field_family"]
        if pool == BUDGET_MINE:
            if self.mine_budget <= 0:
                return False, "mine 预算为 0 (无候选可占 mine 预算)", tags
            if ff in self.verified_field_families:
                from .canonicalize import canonical_hash
                if any(canonical_hash(expr) not in self.reviewed_expressions
                       for expr in _arm_expressions(arm_name)):
                    return False, '该搜索臂包含未按具体公式及参数复核的变体；字段族证据不能代替逐候选支持', tags
                ev = self.field_evidence(ff)
                return True, (f"字段族 {ff} 有 {ev['VERIFIED']} 条 VERIFIED 理论证据"), tags
            ev = self.field_evidence(ff)
            return False, (f"字段族 {ff} 无 VERIFIED 理论证据 "
                           f"(VERIFIED=0, EXPLORATORY={ev['EXPLORATORY']}) — "
                           f"fail-closed, 只落沙盒"), tags
        return True, "沙盒池接收全部未获 mine 准入的方向", tags

    def mine_allowlist(self) -> list:
        return [a["name"] for a in dsl.ARMS if self.decide(a["name"], BUDGET_MINE)[0]]

    def denied_in_mine(self) -> list:
        out = []
        for a in dsl.ARMS:
            ok, why, _ = self.decide(a["name"], BUDGET_MINE)
            if not ok:
                out.append({"arm": a["name"], "reason": why})
        return out

    # -- bandit 先验 -------------------------------------------------------
    def prior_vector(self) -> list:
        """字段族证据密度 → bandit 加性先验。

        规则 (冻结口径, 写死以便复现):
          * 无任何证据 (VERIFIED=EXPLORATORY=0) → 0.0 (不偏袒);
          * 只有 EXPLORATORY → -prior_beta/2 (负面先验, 但不禁止);
          * 有 VERIFIED → +prior_beta * VERIFIED/(VERIFIED+EXPLORATORY)。
        """
        out = []
        for a in dsl.ARMS:
            ev = self.field_evidence(arm_tags(a["name"])["field_family"])
            n_v, n_e = ev["VERIFIED"], ev["EXPLORATORY"]
            if n_v + n_e == 0:
                val = 0.0
            elif n_v == 0:
                val = -0.5 * self.prior_beta
            else:
                val = self.prior_beta * (n_v / (n_v + n_e))
            out.append(round(val, 6))
        return out

    # -- 选择与拦截 --------------------------------------------------------
    def select_arms(self, bandit, k: int, batch_idx: int, pool: str) -> dict:
        """在池内选下一批臂: bandit 排序 (含理论先验) → 池准入过滤 → top-k。"""
        if pool not in POOLS:
            raise ValueError(f"未知池 {pool!r}, 只支持 {POOLS}")
        ranked = bandit.sample_top_arms(bandit.n_arms, batch_idx)
        allowed, denied = [], []
        for d in ranked:
            name = dsl.ARMS[d["arm"]]["name"]
            ok, why, tags = self.decide(name, pool)
            item = {"arm": d["arm"], "arm_name": name,
                    "score": round(float(d["score"]), 4),
                    "theory_prior": round(float(self.prior_vector()[d["arm"]]), 4),
                    "field_family": tags["field_family"],
                    "operator_family": tags["operator_family"], "reason": why}
            (allowed if ok else denied).append(item)
        return {"pool": pool, "batch": batch_idx,
                "n_allowed": len(allowed), "n_denied": len(denied),
                "arms": allowed[:k], "denied": denied[:len(denied)]}

    def guard(self, arm_name: str, pool: str, declared_evidence_status: str) -> dict:
        """运行时跨池泄漏拦截 (§八/§九)。硬违规 → raise PoolLeakError。

        规则:
          * mine 池 + 候选声明 EXPLORATORY → 硬违规 (沙盒候选侵占 mine 预算);
          * mine 池 + 臂未获准入 → 硬违规 (无证据方向占用 mine 预算);
          * 沙盒池 + 候选声明 VERIFIED → 记 leak 但放行 (不得把该次结果计入 mine 统计)。
        """
        st = (declared_evidence_status or "").strip()
        ok, why, _ = self.decide(arm_name, pool)
        if pool == BUDGET_MINE:
            if st == POOL_SANDBOX:
                raise PoolLeakError(
                    f"{arm_name}: EXPLORATORY_IDEA_ONLY 候选不得在 mine 池被评估 "
                    f"(两池预算键必须分开)")
            if not ok:
                raise PoolLeakError(f"{arm_name}: {why}")
            return {"leak": False, "allow": True, "pool": pool, "reason": why}
        if st == POOL_MINE:
            return {"leak": True, "kind": "verified_in_sandbox", "allow": True,
                    "pool": pool,
                    "reason": "VERIFIED 候选在沙盒池运行 → 记 leak, "
                              "该次结果不得计入 mine 池统计"}
        return {"leak": False, "allow": True, "pool": pool, "reason": why}

    # -- 报告 --------------------------------------------------------------
    def summary(self) -> dict:
        return {
            "n_rows": len(self.rows),
            "n_dropped_rows": len(self.dropped_rows),
            "evidence_by_field": {k: {"VERIFIED": v["VERIFIED"],
                                      "EXPLORATORY": v["EXPLORATORY"],
                                      "mechanisms": v["mechanisms"]}
                                  for k, v in sorted(self.evidence_by_field.items())},
            "evidence_by_mechanism": {k: dict(v)
                                      for k, v in sorted(self.evidence_by_mechanism.items())},
            "verified_field_families": sorted(self.verified_field_families),
            "mine_allowlist": self.mine_allowlist(),
            "mine_denied": self.denied_in_mine(),
            "budgets": {BUDGET_MINE: self.mine_budget,
                        BUDGET_SANDBOX: self.sandbox_budget},
            "prior_beta": self.prior_beta,
            "boundary": "本层只决定预算归属与池准入, 不含任何有效性结论 (§十)",
        }
