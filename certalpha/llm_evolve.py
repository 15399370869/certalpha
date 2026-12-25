"""LLM 语义进化搜索（EvoAlpha 式: 分析→交叉→变异→Final Alpha）。
另含 Alpha-GPT 式想法打磨(Idea Polisher) 与表达式解释(Knowledge Decompiler)。

EvoAlpha (ICASSP 2026, Wu et al.):
  LLM 替代 GA 随机交叉/变异 → 基于金融语义做「分析→交叉→变异」
  双父代随机抽样 → LLM CoT → Final Alpha → AST+白名单+前视校验 → 回测 → 去重
Alpha-GPT (EMNLP 2025 Demo, Wang et al.):
  Trading Idea Polisher + Knowledge Compiler/Decompiler + 三阶段流水线

此模块与 hybrid_miner.GeneSpliceSearch（模板拼接 GA）形成对照 —— 同一种子/数据对比。
"""

from __future__ import annotations

import ast
import inspect
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from .prescreen import daily_rank_ic
from . import response_style
from .research_feedback import ResearchFeedback, render_feedback
from pathlib import Path
import hashlib
import uuid

# ---------------------------------------------------------------------------
# 算子速查表（EvoAlpha 风格，用于 LLM Prompt 注入）
# 对齐 certalpha/orchestrator.py 的 _OPERATOR_FUNCS + _OPERATOR_VARS
# ---------------------------------------------------------------------------

OPERATOR_CHEATSHEET = """## 时序算子 (滚动窗口 n 是正整数)
ts_mean(x, n)              # n 日滚动均值
ts_std(x, n)               # n 日滚动标准差
ts_max(x, n)               # n 日滚动最大值
ts_min(x, n)               # n 日滚动最小值
ts_sum(x, n)               # n 日滚动求和
ts_rank(x, n)              # x 在过去 n 日内的分位 [0,1]
ts_delta(x, n)             # x - shift(x, n)
delay(x, n)                # shift(x, n) (历史, n>=1)
corr(a, b, n)              # n 日滚动相关系数
ema(x, w)                  # 指数加权均线 (span=w)
wma(x, w)                  # 加权移动平均
rsquare(x, w)              # 滚动回归 R²
resi(x, w)                 # 对时间趋势回归的残差
idx_max(x, n)              # n 日内最大值距今天数
idx_min(x, n)              # n 日内最小值距今天数
ts_quantile(x, n, q)       # n 日滚动分位数
ts_count(x, n)             # n 日内有效样本数
slp(x, delta_p=0.8)        # SLP 算子，delta_p 语义见实现合同

## 横截面/序列归一化 (不带窗口)
rank(x)                    # DataFrame 按当日横截面排名
sign(x)                    # 符号函数
abs(x)                     # 绝对值

## 字段 (表达式直接使用)
close   volume   high   low   open   amount

## 算术与数学
+(a,b)  -(a,b)  *(a,b)  /(a,b)  -(x)  pow(x,n)
"""

EVOLUTION_SYSTEM_PROMPT = """你是一位资深量化金融研究员与 Alpha 因子工程师。
你的任务是基于两个父代 Alpha 公式，做"分析 → 交叉 → 变异"，输出一个新的子代 Alpha。

【硬性约束 — 不满足任意一条都会被自动拒绝】
1. 输出的最终公式只能调用下方算子速查表中列出的算子。
2. 字段名必须用小写字母（close, volume, high, low, open, amount）。
3. 禁止任何前视信息：不得使用 shift(-N)、负窗口、未来收益、未来收盘等。
   所有窗口参数 n 必须是正整数字面量。
4. 最终公式必须是一行可被 Python eval() 解析的表达式。
5. 算子参数顺序与速查表一致；嵌套时用括号清楚分组。
6. 不要使用列表、字典、循环等 Python 语法——仅函数调用、算术、字段名。

{operator_cheatsheet}

## 输出格式（严格遵守这 6 行小标题）
Analysis:
- Alpha1 解读: <一两句话说明 Alpha1 的结构与金融含义>
- Alpha2 解读: <一两句话说明 Alpha2 的结构与金融含义>

Crossover:
- 思路: <为什么这样组合，组合了哪些子表达式>
- Crossover Alpha: <一行表达式>

Mutation:
- 变异: <对 Crossover Alpha 做了什么变异（替换常数、加算子、删项等）以及为什么>
- Final Alpha: <一行表达式，这一行是最终落地的子代>
""" + response_style.FACTOR_FIELDS


def render_evolution_user_prompt(alpha1: str, alpha2: str) -> str:
    """EvoAlpha 式进化 User Prompt（渲染两个父代）。"""
    return (
        f"请基于以下两个父代 Alpha 公式，按步骤生成一个新的 Alpha 子代。\n\n"
        f"## 算子速查表（仅这些算子可用）\n{OPERATOR_CHEATSHEET}\n\n"
        f"## 父代\nAlpha1: {alpha1}\nAlpha2: {alpha2}\n\n"
        f"## 输出格式（严格遵守这 6 行小标题）\n"
        f"Analysis:\n- Alpha1 解读: ...\n- Alpha2 解读: ...\n\n"
        f"Crossover:\n- 思路: ...\n- Crossover Alpha: <一行表达式>\n\n"
        f"Mutation:\n- 变异: ...\n- Final Alpha: <一行表达式>"
    )


def build_evolution_messages(alpha1: str, alpha2: str) -> list[dict]:
    """构建 EvoAlpha 式进化 CoT 消息（兼容消息列表风格；多数项目 client 用双字符串）。"""
    system = EVOLUTION_SYSTEM_PROMPT.format(operator_cheatsheet=OPERATOR_CHEATSHEET)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": render_evolution_user_prompt(alpha1, alpha2)},
    ]


# ---------------------------------------------------------------------------
# 表达式抽取 (EvoAlpha 式: 从 LLM CoT 输出中提取 Final Alpha 行)
# ---------------------------------------------------------------------------

_FINAL_ALPHA_RE = re.compile(
    r"^[\s\-*]*Final\s*Alpha\s*[:：]\s*(.+?)\s*$", re.MULTILINE | re.IGNORECASE
)
_CROSSOVER_ALPHA_RE = re.compile(
    r"^[\s\-*]*Crossover\s*Alpha\s*[:：]\s*(.+?)\s*$", re.MULTILINE | re.IGNORECASE
)


def extract_final_alpha(text: str) -> str:
    """从 LLM CoT 响应中提取 Final Alpha 表达式行。"""
    m = _FINAL_ALPHA_RE.search(text)
    if m:
        return m.group(1).strip().rstrip("`")
    # Fallback: 取最后一行含表达式的
    lines = text.strip().split("\n")
    for line in reversed(lines):
        line = line.strip().strip("`").strip()
        if line and not line.startswith(("Analysis", "Crossover", "Mutation", "思路", "-")):
            return line
    raise ValueError("未找到 Final Alpha 表达式")


def extract_crossover_alpha(text: str) -> str | None:
    """提取 Crossover Alpha（中间产物，用于分析）。"""
    m = _CROSSOVER_ALPHA_RE.search(text)
    if m:
        return m.group(1).strip().rstrip("`")
    return None


# ---------------------------------------------------------------------------
# 表达式校验（复用 certalpha 白名单 + 前视检测）
# ---------------------------------------------------------------------------

def _validate_evolved_expression(expr: str) -> str | None:
    """对 LLM 产出的表达式做白名单校验。返回 None 表示通过，字符串表示拒绝原因。"""
    from .orchestrator import _OPERATOR_FUNCS, _OPERATOR_VARS, _validate_expression_ast
    try:
        _validate_expression_ast(expr)
    except ValueError as e:
        return str(e)
    # 前视检测：扫描禁止模式
    if "shift(-" in expr.lower():
        return "查出前视 shift(-N)"
    # 所有窗口参数必须正整数字面量
    for tok in re.findall(r"[,\(]\s*(-?\d+)", expr):
        if int(tok) < 0:
            return f"查出负窗口参数: {tok}"
    return None


# ---------------------------------------------------------------------------
# 核心进化搜索类
# ---------------------------------------------------------------------------

@dataclass
class EvolvedCandidate:
    """LLM 进化产出的候选（与 GACandidate 同结构，便于对比）。"""
    expression: str
    rationale: str                    # LLM 的分析+变异思路
    parents: list[str]                # 父代表达式
    is_icir: float = float("nan")     # IS 段 ICIR（适应度）
    val_icir: float = float("nan")    # VAL 段 ICIR（观察）
    valid: bool = True
    reject_reason: str = ""
    failure_stage: str = ""
    error_location: dict = field(default_factory=dict)
    failure_type: str = ""
    navigation_binding: dict = field(default_factory=dict)


def _nan0(x: float) -> float:
    return 0.0 if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


class LLMEvolutionSearch:
    """EvoAlpha 式 LLM 语义进化搜索。

    与 GeneSpliceSearch（模板拼接 GA）形成对照 —— 同一种子/数据/评估协议。
    区别在于：
    - GeneSpliceSearch: 随机模板拼接 + 字符串替换（无金融语义）
    - LLMEvolutionSearch: LLM CoT 分析父代结构 → 语义交叉 → 语义变异
    """

    def __init__(
        self,
        llm_client: Any,
        panel: pd.DataFrame,
        forward: pd.DataFrame,
        is_end: Any,
        val_end: Any,
        seed_factors: list[dict],  # [{expression, rationale}]
        pop: int = 12,
        n_gen: int = 4,
        patience: int = 2,
        seed: int = 42,
        temperature: float = 0.9,
        workdir: str | None = None,
        research_scope: dict | None = None,
        research_hypothesis: str = "",
        navigation=None,
    ):
        self.navigation = navigation
        self.research_hypothesis = research_hypothesis or "；".join(str(x.get("hypothesis") or x.get("rationale") or "") for x in seed_factors) or "待补全"
        self.client = llm_client
        # No rows after the exploration boundary reach factor execution.
        self.panel = panel.loc[panel.index <= pd.Timestamp(val_end)]
        if self.navigation is not None:
            self.navigation.verify_panel(self.panel)
        self.forward = forward.reindex(self.panel.index)
        self.is_end = pd.Timestamp(is_end)
        self.val_end = pd.Timestamp(val_end)
        self.seed_factors = seed_factors
        self.pop = pop
        self.n_gen = n_gen
        self.patience = patience
        self.rng = np.random.default_rng(seed)
        self.temperature = temperature
        self.history: list[dict] = []
        self.scope = dict(research_scope or {})
        self.scope.update(is_end=str(self.is_end), val_end=str(self.val_end), partition="exploration")
        self.scope.setdefault("data_hash", hashlib.sha256(
            pd.util.hash_pandas_object(self.panel, index=True).values.tobytes() +
            pd.util.hash_pandas_object(self.forward, index=True).values.tobytes()).hexdigest())
        self.scope.setdefault("code_hash", hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        self.protocol_id = hashlib.sha256(json.dumps(self.scope, sort_keys=True).encode()).hexdigest()
        self.attempts: list[dict] = []
        from ._paths import RUNS_DIR
        self.audit_dir = Path(workdir) if workdir else Path(RUNS_DIR) / ("evolution_" + uuid.uuid4().hex)
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        self._evaluation_error = ""
        self.seed = seed

    # -- 评估: 与 GeneSpliceSearch._icir 完全一致的口径 --
    def _icir(self, expr: str, lo: pd.Timestamp, hi: pd.Timestamp) -> float:
        if self.navigation is not None:
            self.navigation.reserve('evaluations', 'evolution_ic_window')
        from .orchestrator import compile_expression
        from .spec import FactorSpec
        self._evaluation_error = ""
        try:
            fn = compile_expression(FactorSpec(
                factor_id="le", hypothesis="le", economic_rationale="le",
                expression=expr, params={}), self.panel)
            fac = fn(self.panel)
            if not isinstance(fac, pd.DataFrame):
                raise ValueError("shape: factor output must be a DataFrame")
            if not fac.index.equals(self.panel.index):
                raise ValueError("index: factor dates must exactly match input dates")
            if not fac.columns.equals(self.forward.columns):
                raise ValueError("shape: factor instruments must exactly match label instruments")
            if np.isinf(fac.to_numpy(dtype=float)).any():
                raise ValueError("nonfinite: factor output contains infinity")
            if fac.isna().all().all():
                raise ValueError("missing_values: factor output is entirely missing")
        except Exception as exc:
            self._evaluation_error = f"{type(exc).__name__}: {exc}"
            return float("nan")
        mask = (fac.index > lo) & (fac.index <= hi)
        if mask.sum() < 20:
            return float("nan")
        ic = daily_rank_ic(fac[mask], self.forward.reindex(fac.index)[mask])
        ic = ic.dropna()
        if len(ic) < 10 or ic.std() == 0:
            return float("nan")
        return float(ic.mean() / ic.std())

    def _evolve_one(self, parent_a: str, parent_b: str, seed_i: int,
                    repair_feedback: list[ResearchFeedback] | None = None) -> EvolvedCandidate:
        """单次 LLM 进化调用（分析→交叉→变异→校验→评估）。"""
        system = EVOLUTION_SYSTEM_PROMPT.format(
            operator_cheatsheet=OPERATOR_CHEATSHEET)
        user = render_evolution_user_prompt(parent_a, parent_b)
        user += "\n原始研究假设：" + self.research_hypothesis
        if repair_feedback:
            user += "\n修复以下失败实现，保留原研究意图；所有修改作为新尝试记录。\n" + render_feedback(repair_feedback)
        client = self.client
        if self.navigation is not None:
            self.navigation.begin_candidate('evolution_attempt')
            user += self.navigation.prompt() + '\n另起一行输出 NAVIGATION_JSON: {"navigation_plan":{...}}，填写上述 params 内容。'
            client = self.navigation.client(client)
        try:
            raw = client.chat(system, user)
            if isinstance(raw, dict):
                text = raw.get("text", raw.get("content", str(raw)))
            else:
                text = str(raw)
        except Exception as e:
            return EvolvedCandidate(
                expression="", rationale=f"LLM error: {e}",
                parents=[parent_a, parent_b], valid=False,
                reject_reason=str(e)[:200], failure_stage="generation")

        # 提取 Final Alpha
        try:
            expr = extract_final_alpha(text)
        except ValueError as e:
            return EvolvedCandidate(
                expression="", rationale=f"提取失败: {e}",
                parents=[parent_a, parent_b], valid=False,
                reject_reason=str(e)[:200], failure_stage="parse")

        # Syntax and callable arity diagnostics before execution.
        try:
            tree = ast.parse(expr, mode="eval")
            from .orchestrator import make_operator_env
            env = make_operator_env(self.panel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    function = env.get(node.func.id)
                    if callable(function):
                        try:
                            inspect.signature(function).bind(*([None] * len(node.args)),
                                                            **{k.arg: None for k in node.keywords})
                        except TypeError as exc:
                            return EvolvedCandidate(expr, "参数错误", [parent_a, parent_b], valid=False,
                                reject_reason=str(exc), failure_stage="validation", failure_type="arguments",
                                error_location={"line": node.lineno, "column": node.col_offset + 1, "operator": node.func.id})
                        except ValueError:
                            pass  # Some builtins have no inspectable signature.
        except SyntaxError as exc:
            return EvolvedCandidate(expr, "语法错误", [parent_a, parent_b], valid=False,
                reject_reason=exc.msg, failure_stage="parse", failure_type="syntax",
                error_location={"line": exc.lineno, "column": exc.offset})
        # 校验
        reject = _validate_evolved_expression(expr)
        if reject:
            return EvolvedCandidate(
                expression=expr, rationale=f"校验拒绝: {reject}",
                parents=[parent_a, parent_b], valid=False,
                reject_reason=reject, failure_stage="validation", failure_type="ast_contract",
                error_location=next(({"line": n.lineno, "column": n.col_offset+1,
                                     "operator": n.func.id} for n in ast.walk(tree)
                                     if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                                     and n.func.id in reject), {"line": 1, "column": 1}))

        binding = {}
        if self.navigation is not None:
            try:
                line = next(line.partition('NAVIGATION_JSON:')[2].strip() for line in text.splitlines() if line.startswith('NAVIGATION_JSON:'))
                binding = self.navigation.validate_proposal(expr, json.loads(line))
            except (ValueError, StopIteration) as exc:
                return EvolvedCandidate(expression=expr, rationale='研究方案未绑定', parents=[parent_a,parent_b],
                    valid=False, reject_reason=str(exc), failure_stage='navigation', failure_type='invalid_plan')
        # 评估
        is_icir = self._icir(expr, pd.Timestamp("1970-01-01"), self.is_end)
        error = self._evaluation_error
        if not np.isfinite(is_icir):
            return EvolvedCandidate(expression=expr, rationale="评估未完成", parents=[parent_a, parent_b],
                                    valid=False, reject_reason=error or "有效IC样本不足或方差为零",
                                    failure_stage="execution" if error else "sample",
                                    failure_type=next((x for x in ("shape", "index", "nonfinite", "missing_values") if x + ":" in error), "runtime" if error else "statistical_insufficiency"))
        val_icir = self._icir(expr, self.is_end, self.val_end)

        # 提取思路（rationale = 分析+变异）
        rationale = ""
        for line in text.split("\n"):
            line = line.strip()
            if line.startswith(("- Alpha1 解读:", "- Alpha2 解读:", "- 思路:", "- 变异:")):
                rationale += line[1:].strip() + "; "

        return EvolvedCandidate(
            expression=expr,
            rationale=rationale or "LLM 进化",
            parents=[parent_a, parent_b],
            is_icir=is_icir,
            val_icir=val_icir,
            navigation_binding=binding,
            valid=True)

    def run(self, max_retries_per_slot: int = 3) -> list[EvolvedCandidate]:
        """主循环：初始种群 → 每轮进化（LLM 语义交叉/变异）→ 选优。

        与 GeneSpliceSearch.run() 对齐的接口。
        """
        # 初始种群：种子因子
        population: list[EvolvedCandidate] = []
        for s in self.seed_factors:
            from .trial_ledger import increment, append_observation
            seed_trial = increment(label=s["expression"], event_type="evolution_seed",
                                   protocol_hash=self.protocol_id, seed=self.seed)
            ic = self._icir(s["expression"], pd.Timestamp("1970-01-01"), self.is_end)
            if not np.isfinite(ic):
                with (self.audit_dir / "attempts.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"trial_id": seed_trial, "stage": "seed_evaluation",
                        "expression": s["expression"], "reason": self._evaluation_error or "statistical_insufficiency",
                        "scope": self.scope, "valid": False}, ensure_ascii=False) + "\n")
                continue
            val = _nan0(self._icir(s["expression"], self.is_end, self.val_end))
            append_observation("seed_" + str(seed_trial), ic, trial_id=seed_trial,
                               protocol_hash=self.protocol_id, seed=self.seed)
            population.append(EvolvedCandidate(
                expression=s["expression"],
                rationale=s.get("rationale", "种子"),
                parents=[],
                is_icir=ic,
                val_icir=val))

        # 补全到种群大小
        pool = [c for c in population]
        best_val, stale = -np.inf, 0
        if not pool:
            return []

        for gen in range(self.n_gen):
            # 按 IS ICIR 排序
            pool.sort(key=lambda c: -c.is_icir)
            elites = pool[:max(2, self.pop // 4)]
            children: list[EvolvedCandidate] = []

            # 从精英中随机选父对
            n_children = self.pop - len(elites)
            for _ in range(n_children):
                if len(elites) < 2:
                    break
                a = elites[self.rng.integers(len(elites))]
                b = elites[self.rng.integers(len(elites))]
                if a.expression == b.expression:
                    continue

                candidate = None
                repair_feedback = []
                parent_trial_id = None
                for retry in range(max_retries_per_slot):
                    from .trial_ledger import increment, append_observation
                    trial_id = increment(label="LLM evolution", event_type="evolution_attempt",
                                         parent_trial_id=parent_trial_id, seed=self.seed,
                                         protocol_hash=self.protocol_id,
                                         trial_kind="retry" if retry else "exploration", is_retry=bool(retry))
                    c = self._evolve_one(a.expression, b.expression, gen, repair_feedback)
                    feedback = ResearchFeedback(str(trial_id), c.expression,
                        stage=c.failure_stage or "evaluation", failure_type=c.failure_type or c.failure_stage,
                        research_hypothesis=self.research_hypothesis, error_location=c.error_location,
                        operator_usage=[line for line in OPERATOR_CHEATSHEET.splitlines() if "(" in line and line.split("(")[0].strip() in c.expression],
                        implementation_status="passed" if c.valid else "failed",
                        research_status="exploration_observed" if c.valid else "not_evaluated",
                        reason=c.reject_reason, partition="implementation" if not c.valid else "exploration",
                        metrics={"icir": c.is_icir}, scope=self.scope)
                    # Audit every result even if its scope is not prompt-eligible.
                    record = {"candidate_id": feedback.candidate_id, "expression": c.expression,
                              "stage": feedback.stage, "failure_type": feedback.failure_type,
                              "reason": feedback.reason, "scope": self.scope,
                              "research_hypothesis": self.research_hypothesis, "error_location": c.error_location,
                              "candidate_id": hashlib.sha256(c.expression.encode()).hexdigest(),
                              "change_class": "new_candidate" if not repair_feedback or repair_feedback[-1].expression != c.expression else "same_expression_retry",
                              "implementation_status": feedback.implementation_status,
                              "research_status": feedback.research_status,
                              "partition": feedback.partition,
                              "observed_metrics": {"icir": float(c.is_icir)} if np.isfinite(c.is_icir) else {}}
                    record.update(trial_id=trial_id, parent_trial_id=parent_trial_id,
                                  navigation_binding=c.navigation_binding,
                                  parents=[a.expression, b.expression], generation=gen, retry=retry)
                    self.attempts.append(record)
                    with (self.audit_dir / "attempts.jsonl").open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    if c.valid:
                        append_observation(str(trial_id), c.is_icir, trial_id=trial_id,
                                           protocol_hash=self.protocol_id, seed=self.seed)
                    parent_trial_id = trial_id
                    repair_feedback.append(feedback)
                    if c.valid:
                        candidate = c
                        break
                    # 重试
                if candidate is None:
                    continue
                children.append(candidate)

            pool = elites + children
            # 评估所有新候选
            for c in pool:
                if not np.isfinite(c.is_icir):
                    c.is_icir = _nan0(self._icir(
                        c.expression, pd.Timestamp("1970-01-01"), self.is_end))
                if not np.isfinite(c.val_icir):
                    c.val_icir = _nan0(self._icir(
                        c.expression, self.is_end, self.val_end))

            # VAL 用于早停，因此属于自适应探索数据，不是独立终审集
            top = max(pool, key=lambda c: c.is_icir)
            self.history.append({
                "gen": gen,
                "best_is_icir": top.is_icir,
                "top_val_icir": top.val_icir,
                "n_children": len(children),
                "n_valid": sum(1 for c in children if c.valid),
            })

            if top.val_icir > best_val + 1e-4:
                best_val, stale = top.val_icir, 0
            else:
                stale += 1
                if stale >= self.patience:
                    break

        pool.sort(key=lambda c: -c.is_icir)
        out: list[EvolvedCandidate] = []
        seen: set[str] = set()
        for c in pool:
            if c.expression in seen:
                continue
            seen.add(c.expression)
            out.append(c)
            if len(out) >= 5:
                break
        return out


# ---------------------------------------------------------------------------
# Alpha-GPT 式想法打磨 (Idea Polisher)
# ---------------------------------------------------------------------------

_IDEA_POLISH_SYSTEM = """你是一位量化交易策略研究员。用户会给你一个粗交易想法，
你需要把它打磨成结构化的因子假设。

输出 JSON 格式:
{
  "hypothesis": "<一句话假设，如'动量效应在A股短期失效'>",
  "economic_rationale": "<经济学逻辑，100-200字>",
  "direction": "positive|negative|neutral",
  "suggested_operators": ["ts_mean", "ts_delta", ...],
  "suggested_fields": ["close", "volume", ...]
}
""" + response_style.FACTOR_FIELDS


def polish_idea(client: Any, raw_idea: str) -> dict:
    """Alpha-GPT 式想法打磨：粗想法 → 结构化因子假设。"""
    user = f"请打磨以下交易想法：\n\n{raw_idea}"
    try:
        raw = client.chat(_IDEA_POLISH_SYSTEM, user)
        if isinstance(raw, dict):
            text = raw.get("text", raw.get("content", str(raw)))
        else:
            text = str(raw)
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        return {"hypothesis": raw_idea, "economic_rationale": "", "direction": "neutral"}
    except Exception as e:
        return {"hypothesis": raw_idea, "economic_rationale": f"解析失败: {e}", "direction": "neutral"}


# ---------------------------------------------------------------------------
# Alpha-GPT 式表达式解释 (Knowledge Decompiler)
# ---------------------------------------------------------------------------

_EXPLAIN_SYSTEM = """你是一位量化研究员。给定一个 Alpha 因子表达式，
请用自然语言解释其金融含义、信号逻辑、以及可能的适用场景。

输出格式：一段 3-5 句话的中文解释。
""" + response_style.PLAIN


def explain_expression(client: Any, expression: str) -> str:
    """Alpha-GPT 式 Knowledge Decompiler：表达式 → 自然语言金融解释。"""
    user = f"请解释以下 Alpha 因子表达式：\n\n{expression}"
    try:
        raw = client.chat(_EXPLAIN_SYSTEM, user)
        if isinstance(raw, dict):
            text = raw.get("text", raw.get("content", str(raw)))
        else:
            text = str(raw)
        return text.strip()
    except Exception as e:
        return f"解释失败: {e}"


# ---------------------------------------------------------------------------
# EvoAlpha 5 种子因子映射（DSL 翻译）
# 原始 EvoAlpha DSL（UPPER） → certalpha DSL（snake_case）
# 注: 原始 $amount/$turn 映射为 amount（数据已含），$open 映射为 open
# ---------------------------------------------------------------------------

EVOALPHA_SEEDS = [
    {
        "name": "rel_low_volume_reversal",
        "expression": "-(ts_rank((volume/ts_mean(volume,20)) * "
                       "((close - ts_min(low,20)) / "
                       "((ts_max(high,20) - ts_min(low,20)) + 0.001)), 20))",
        "rationale": "低量反转: 相对低量+价格低位反弹, 取负号做反转",
    },
    {
        "name": "alpha_127_variant",
        "expression": "-(((high-open)/open) / (amount/ts_mean(amount,10)) * "
                       "((high-close)/high))",
        "rationale": "量价背离: 上影线占比/成交额变化, 高位放量上影线看跌",
    },
    {
        "name": "skew_turn_divergence",
        "expression": "-(ts_rank(((ts_mean(close,20) - ts_min(close,20)) / "
                       "((ts_max(close,20) - ts_min(close,20)) + 0.001)) / "
                       "(amount / ts_mean(amount,20)), 20))",
        "rationale": "偏度换手背离: 价格位置相对高度/成交额相对变化, 高位放量看跌",
    },
    {
        "name": "intraday_price_rejection",
        "expression": "((high - (open + close + abs(open-close)) / 2) / "
                       "(high - low + 0.001)) * "
                       "((close - low) / (high - low + 0.001)) * "
                       "(volume / ts_mean(volume,10))",
        "rationale": "日内价格拒绝: 上影线+下影线+放量, 捕捉日内反转信号",
    },
]
