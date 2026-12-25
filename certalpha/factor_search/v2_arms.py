# -*- coding: utf-8 -*-
"""v2 多种子搜索对照 — 五策略统一接口 (裁定顺序第7项)。

A 分层随机 (必留基线) / B 规则网格 / C TPE-only / D Contextual Thompson+TPE /
E 受限 DSL GP。裁定公平性硬约束: 同 DSL、同预算、同种子、同 mine/select/outer、
同负对照; A 不得被"智能搜索"替代。

策略只回答一个问题: 下一步试哪个 (臂, 参数)。
- 不接触数据、不判定有效性 — 判定始终走 v2_runner 注入的统一 evaluator (与 fl_v1
  同一 static_check → 查重 → certify → FEv.evaluate → gates_mine → reward 路径);
- 参数只在 dsl.ARMS 离散空间内取值 (E 的交叉/变异同样受限, 不生成任意 Python);
- E 另有 AST 层 (裁定第8项): gp_ast 在同词表上对已评估表达式做变异/交叉,
  每个子必须过 static_check 才出闸, 过不了回退模板参数路径 (fail-closed)。
"""
import itertools
import random

from . import dsl, gp_ast
from .failure_aware import structural_features
from .bandit import ContextualThompson
from .tpe import DiscreteTPE

STRAT_A = "A_stratified_random"
STRAT_B = "B_rule_grid"
STRAT_C = "C_tpe_only"
STRAT_D = "D_thompson_tpe"
STRAT_E = "E_dsl_gp"
# 顺序 = 裁定原文顺序; A 为必留基线 (run_comparison 拒绝缺 A 的策略表)
STRATEGIES = (STRAT_A, STRAT_B, STRAT_C, STRAT_D, STRAT_E)


def _reward_eligible(rec: dict) -> bool:
    """New ledgers carry an explicit decision; legacy unit callers are inferred.

    The compatibility branch accepts only economic statuses, never static,
    duplicate, look-ahead or evaluation failures.
    """
    if "reward_update_eligible" in rec:
        return bool(rec.get("reward_update_eligible"))
    return (bool(rec.get("evaluated")) and rec.get("reward") is not None
            and rec.get("status") in (None, "mine_passed", "mine_rejected"))


class BaseSearcher:
    """策略公共接口: next(step) → (arm_i, params, meta); observe(step, arm_i, params, rec)。"""

    strategy = "?"

    def __init__(self, *, seed: int, budget: int, cold: int, batch_size: int,
                 n_batches: int, top_arms: int):
        self.seed = int(seed)
        self.budget = int(budget)
        self.cold = max(0, int(cold))
        self.batch_size = max(1, int(batch_size))
        self.n_batches = int(n_batches)
        self.top_arms = int(top_arms)
        self.rng = random.Random(seed)
        # 分层序: 初始化时打乱一次并沿用 (每臂计数差 ≤1, 与 fl_v1 冷启动同构)
        self._order = list(range(dsl.N_ARMS))
        self.rng.shuffle(self._order)

    def _strat_arm(self, step: int) -> int:
        return self._order[step % dsl.N_ARMS]

    def next(self, step: int):
        raise NotImplementedError

    def observe(self, step: int, arm_i: int, params: dict, rec: dict) -> None:
        return None


class StratifiedRandomSearcher(BaseSearcher):
    """A 分层随机基线: 臂分层轮转 + 参数均匀随机, 完全无反馈 (必要对照)。"""

    strategy = STRAT_A

    def next(self, step: int):
        arm_i = self._strat_arm(step)
        params = dsl.sample_params(dsl.ARMS[arm_i], self.rng)
        return arm_i, params, {"op": "stratified_random"}


class RuleGridSearcher(BaseSearcher):
    """B 规则网格: 各臂参数空间笛卡尔积按字典序确定性轮转, 无随机无反馈。"""

    strategy = STRAT_B

    def __init__(self, **kw):
        super().__init__(**kw)
        self._grids = []
        for arm in dsl.ARMS:
            keys = list(arm["space"].keys())
            combos = list(itertools.product(*(list(v) for v in arm["space"].values())))
            self._grids.append((keys, combos))

    def next(self, step: int):
        arm_i = step % dsl.N_ARMS
        keys, combos = self._grids[arm_i]
        idx = (step // dsl.N_ARMS) % len(combos)
        params = dict(zip(keys, combos[idx]))
        return arm_i, params, {"op": "grid", "grid_idx": idx}


class TPEOnlySearcher(BaseSearcher):
    """C TPE-only: 臂分层轮转 (不学臂), 只让 TPE 学参数。"""

    strategy = STRAT_C

    def __init__(self, **kw):
        super().__init__(**kw)
        self.tpe = DiscreteTPE(seed=self.seed)

    def next(self, step: int):
        arm_i = self._strat_arm(step)
        arm = dsl.ARMS[arm_i]
        params = self.tpe.suggest(arm["name"], arm["space"])
        return arm_i, params, {"op": "tpe"}

    def observe(self, step, arm_i, params, rec) -> None:
        # 统一奖励合同: 只有明确 eligible 的经济评价才进 TPE 后验。
        # 静态/查重/前视/执行异常均完整记账，但绝不污染优化器。
        if _reward_eligible(rec) and rec.get("reward") is not None:
            self.tpe.observe(dsl.ARMS[arm_i]["name"], params, float(rec["reward"]))


class ThompsonTPESearcher(BaseSearcher):
    """D Contextual Thompson + TPE — 与冻结 fl_v1 同构:
    冷启动分层 → 每批 bandit 选 top 臂, 参数走 TPE。"""

    strategy = STRAT_D

    def __init__(self, **kw):
        super().__init__(**kw)
        self.bandit = ContextualThompson(dsl.N_ARMS, n_batches=self.n_batches + 1,
                                         seed=self.seed)
        self.tpe = DiscreteTPE(seed=self.seed)

    def next(self, step: int):
        if step < self.cold:
            arm_i = self._strat_arm(step)
            batch = 0
            op = "cold_stratified"
        else:
            rel = step - self.cold
            batch = rel // self.batch_size + 1
            top = self.bandit.sample_top_arms(self.top_arms, batch)
            arm_i = top[rel % len(top)]["arm"]
            op = "thompson_top"
        params = self.tpe.suggest(dsl.ARMS[arm_i]["name"], dsl.ARMS[arm_i]["space"])
        return arm_i, params, {"op": op, "batch": batch}

    def observe(self, step, arm_i, params, rec) -> None:
        if step < self.cold:
            batch = 0
        else:
            batch = (step - self.cold) // self.batch_size + 1
        if _reward_eligible(rec):
            self.bandit.observe(arm_i, batch, bool(rec.get("passed")))
            if rec.get("reward") is not None:
                self.tpe.observe(dsl.ARMS[arm_i]["name"], params,
                                 float(rec["reward"]))


class DSLGPSearcher(BaseSearcher):
    """E 受限 DSL GP: (臂, 参数) 个体种群 — 锦标赛选择 + 同名键参数交叉 +
    离散步进变异。交叉/变异只在 dsl.ARMS 离散空间内取值, 不生成任意 Python
    (裁定第7/8项: 受限 DSL AST, 非任意 Python 生成)。"""

    strategy = STRAT_E
    INIT_QUOTA = 4          # 冷启动个体数下限 (至少 2 亲本可选)
    TOURNAMENT = 3
    AST_P = 0.5             # 冷启动满后走 AST 层的概率 (其余走参数层)

    def __init__(self, **kw):
        super().__init__(**kw)
        # 已评估个体 {idx, arm, params, reward, expr} — expr 为账本实评表达式
        self.pop: list[dict] = []
        self._seq = 0
        self.failure_surrogate = None  # explicit development-only opt-in
        self.diversity_weight = 0.1
        self.diversity_parent_weight = 0.0
        self.failure_parent_weight = 0.0
        self.directed_mutation_base_probability = 1.0

    def _tournament(self) -> dict:
        k = min(self.TOURNAMENT, len(self.pop))
        cands = self.rng.sample(self.pop, k)
        cluster_counts = {}
        if self.diversity_parent_weight > 0:
            for item in self.pop:
                cluster = item.get("similarity_cluster")
                cluster_counts[cluster] = cluster_counts.get(cluster, 0) + 1
        def score(parent):
            base = parent["reward"] or -1e18
            if parent["reward"] is not None and self.diversity_parent_weight > 0:
                count = cluster_counts.get(parent.get("similarity_cluster"), 1)
                base += self.diversity_parent_weight / count
            model = self.failure_surrogate
            if (parent["reward"] is not None and model is not None and model.ready
                    and self.failure_parent_weight > 0):
                prediction = model.predict(parent["expr"])
                risk = max(prediction.get("failure_risk", {}).values(), default=0.0)
                base -= self.failure_parent_weight * risk
            return (parent["reward"] is not None, base)
        # None reward (未过门槛也带 reward; 真 None 视为最差) 沉底
        return max(cands, key=score)

    def _crossover(self, p1: dict, p2: dict):
        arm_i = p1["arm"] if self.rng.random() < 0.5 else p2["arm"]
        base, other = (p1, p2) if p1["arm"] == arm_i else (p2, p1)
        space = dsl.ARMS[arm_i]["space"]
        child = dict(base["params"])
        for k in child:
            if k in other["params"] and self.rng.random() < 0.5:
                v = other["params"][k]
                if v in list(space[k]):          # 同名键须落在该臂空间内
                    child[k] = v
        return arm_i, child

    def _mutate(self, arm_i: int, params: dict):
        space = dsl.ARMS[arm_i]["space"]
        keys = [k for k, v in space.items() if len(list(v)) > 1]
        if not keys:
            return arm_i, params
        k = self.rng.choice(keys)
        choices = list(space[k])
        i = choices.index(params[k])
        step = self.rng.choice([1, -1])
        params = dict(params)
        params[k] = choices[(i + step) % len(choices)]
        return arm_i, params

    def _next_base(self, step: int):
        if len(self.pop) < min(self.INIT_QUOTA, self.budget):
            arm_i = self._strat_arm(step)
            params = dsl.sample_params(dsl.ARMS[arm_i], self.rng)
            meta = {"op": "cold_init"}
            return arm_i, params, meta
        p1 = self._tournament()
        p2 = self._tournament()
        # AST 层 (第8项): 在亲本已评表达式上变异/交叉, 子必须过 static_check
        if self.rng.random() < self.AST_P:
            child = gp_ast.propose([p1.get("expr"), p2.get("expr")], self.rng)
            if child:
                src, op = child
                arm_i = p1["arm"]
                params = dict(p1["params"])   # direction/transform 作搜索坐标随亲本
                meta = {"op": op,
                        "parents": [p1["idx"], p2["idx"]],
                        "parent_candidate_ids":
                            [p1["candidate_id"], p2["candidate_id"]],
                        "expr": src}
                return arm_i, params, meta
            # AST 层全失败 → 回退参数层 (fail-closed: 绝不放行未过闸表达式)
        arm_i, params = self._crossover(p1, p2)
        arm_i, params = self._mutate(arm_i, params)
        meta = {"op": "crossover_mutate",
                "parents": [p1["idx"], p2["idx"]],
                "parent_candidate_ids":
                    [p1["candidate_id"], p2["candidate_id"]]}
        return arm_i, params, meta

    def next(self, step: int):
        model = self.failure_surrogate
        if model is None or not model.ready or len(self.pop) < self.INIT_QUOTA:
            return self._next_base(step)
        proposals = [self._next_base(step) for _ in range(4)]
        parent = self._tournament()
        recent = self.pop[-min(30, len(self.pop)):]
        complex_failures = sum(bool({"F08", "F09"} & set(p.get("failure_codes", [])))
                               for p in recent)
        directed_probability = min(0.9, max(0.1,
            self.directed_mutation_base_probability
            + 0.4 * complex_failures / max(1, len(recent))))
        directed = (gp_ast.mutate_for_failure(
            parent["expr"], parent.get("failure_codes", []), self.rng)
            if self.rng.random() < directed_probability else None)
        if directed:
            proposals.append((parent["arm"], dict(parent["params"]),
                              {"op": "failure_directed_mutation", "expr": directed,
                               "parents": [parent["idx"]],
                               "parent_candidate_ids": [parent["candidate_id"]]}))
        scored = []
        for arm_i, params, meta in proposals:
            expr = meta.get("expr") or dsl.build(dsl.ARMS[arm_i]["name"], params)
            pred = model.predict(expr)
            if pred["state"] != "ready":
                continue
            feat = structural_features(expr)
            # Distance to current parents is a descriptive novelty proxy.
            keys = ("max_window", "division_count", "call_count")
            novelty = min((sum(abs(feat[k] - structural_features(p["expr"])[k])
                               for k in keys) for p in self.pop), default=0.0)
            novelty = min(novelty / 20.0, 1.0)
            risk = max(pred["failure_risk"].values(), default=0.0)
            priority = (float(pred["quality"] or 0.0)
                        + 0.2 * float(pred["uncertainty"] or 0.0)
                        + self.diversity_weight * novelty - 0.5 * risk)
            scored.append((priority, arm_i, params, meta, pred, novelty))
        if not scored:
            return self._next_base(step)
        if self.rng.random() < 0.25:
            priority, arm_i, params, meta, pred, novelty = self.rng.choice(scored)
            selection_branch = "uniform_exploration"
            conditional_draw_probability = 1.0 / len(scored)
        else:
            priority, arm_i, params, meta, pred, novelty = max(
                scored, key=lambda x: x[0])
            selection_branch = "surrogate_priority"
            conditional_draw_probability = 1.0
        return arm_i, params, {**meta, "surrogate_priority": priority,
                               "selection_branch": selection_branch,
                               "conditional_draw_probability": conditional_draw_probability,
                               "predicted_quality": pred["quality"],
                               "predicted_uncertainty": pred["uncertainty"],
                               "predicted_failure_risk": pred["failure_risk"],
                               "structural_novelty": novelty,
                               "directed_mutation_probability": directed_probability,
                               "failure_history_hash": pred["history_hash"],
                               "screened_proposals": len(proposals)}

    def observe(self, step, arm_i, params, rec) -> None:
        # GP population is an optimizer state too.  Engineering failures and
        # insufficient rewards must never become selectable parents.
        if not _reward_eligible(rec):
            return
        r = rec.get("reward")
        expr = rec.get("expression") or dsl.build(dsl.ARMS[arm_i]["name"],
                                                  dict(params))
        self.pop.append({"idx": self._seq,
                         "candidate_id": str(rec.get("candidate_id")),
                         "arm": arm_i, "params": dict(params),
                         "reward": (None if r is None else float(r)),
                         "expr": expr,
                         "similarity_cluster": rec.get("similarity_cluster"),
                         "failure_codes": list(rec.get("failure_codes") or [])})
        self._seq += 1


_REGISTRY = {
    STRAT_A: StratifiedRandomSearcher,
    STRAT_B: RuleGridSearcher,
    STRAT_C: TPEOnlySearcher,
    STRAT_D: ThompsonTPESearcher,
    STRAT_E: DSLGPSearcher,
}


def make_searcher(strategy: str, **kw) -> BaseSearcher:
    if strategy not in _REGISTRY:
        raise ValueError(f"未知策略 {strategy!r}; 可选 {sorted(_REGISTRY)}")
    return _REGISTRY[strategy](**kw)


def dsl_fingerprint() -> str:
    """DSL 指纹 (臂名+参数空间) — 公平性检查: 五策略必须共用同一 DSL。"""
    import hashlib
    import json as _json
    blob = _json.dumps([(a["name"], {k: list(v)
                                     for k, v in a["space"].items()})
                        for a in dsl.ARMS], ensure_ascii=False, sort_keys=True,
                       default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


__all__ = ["STRATEGIES", "STRAT_A", "STRAT_B", "STRAT_C", "STRAT_D", "STRAT_E",
           "BaseSearcher", "make_searcher", "dsl_fingerprint"]
