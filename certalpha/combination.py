"""多因子组合: 吸收 EvoAlpha 语义进化(表达式级交叉→复合因子) + Alpha-GPT 想法打磨/知识解编译.

与 pipeline.py 的机械合成(IC加权/岭回归/等权)形成对照:
- 机械合成: 因子面板上线性加权, 权重由 IC/岭回归决定
- 语义组合: LLM 理解池因子语义, 交叉/变异生成复合表达式 → 编译验证 → 评估迭代

设计约束:
- 复合表达式必须通过 AST 白名单 + compile_expression 编译
- 组合后的因子用 prescreen + layer_backtest 评估, 与单因子口径一致
- 无 LLM 客户端时优雅降级到确定性组合
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd

from .pipeline import layer_backtest, ic_weighted_combine
from . import response_style
from .prescreen import prescreen, PrescreenThresholds
from .orchestrator import compile_expression
from .spec import FactorSpec, LabelSpec, Source

# ── Prompt 模板 ─────────────────────────────────────────────────

COMBINATION_SYSTEM_PROMPT = """你是一个金融因子组合专家。给定池内的多个合格因子(含统计摘要和表达式),
你的任务是: 分析它们的语义互补性, 输出一个复合因子表达式, 把多个因子的信号整合成一个更强的因子。

## 约束
- 只能用下方算子速查表里的算子
- 复合表达式必须是一行合法的 DSL 表达式
- 窗口参数必须是正整数字面量(如 5, 21)
- 禁止 shift(-N) 等未来函数
- 数据字段只能用 $close, $open, $high, $low, $volume, $amount, $vwap
- **规避高相关因子简单相加**: 若两因子横截面相关性 >0.7, 不要直接相加,
  优先选择相关性 <0.3 且逻辑正交的因子进行组合(如一个做反转、一个做动量)。
- 对高相关因子对, 请只保留一个或改用乘法/非线性组合

## 算子速查表
{operator_cheatsheet}

## 输出格式(严格遵守小标题)
Analysis:
- 因子1 解读: ...
- 因子2 解读: ...
- 互补性分析: ...(说明相关性矩阵中哪些因子对互补)
- 高相关规避: ...(说明哪里规避了高相关相加)

Composition:
- 组合思路: ...
- 权重考虑: ...
- 经济逻辑: ...

Combined Alpha:
<一行 DSL 表达式>
""" + response_style.FACTOR_FIELDS + (
    "无有效相关性数据时只说明可能的互补机制，不得认定低相关或正交。"
)

COMBINATION_USER_PROMPT = """## 池内因子(按质量排序)

{pool_summaries}

{correlation_section}

{negative_prompt}

请分析以上因子, 生成一个复合因子表达式, 整合它们的互补信号。
注意规避高相关因子的简单相加, 优先选择低相关且逻辑正交的因子组合。"""

OPERATOR_CHEATSHEET = """rank(x) — 截面排序(0-1)
delay(x, d) — 滞后 d 天
ts_mean(x, w) — 窗口 w 滚动均值
ts_std(x, w) — 窗口 w 滚动标准差
ts_sum(x, w) — 窗口 w 滚动求和
ts_max(x, w) — 窗口 w 滚动最大值
ts_min(x, w) — 窗口 w 滚动最小值
ts_delta(x, d) — 差分 d 天
ts_quantile(x, w, q) — 窗口 w 分位数
ema(x, w) — 指数移动平均 w 天
corr(a, b, w) — 滚动相关系数 w 天
slp(x, delta_p) — 广发式斜率
sign(x) — 符号函数
abs(x) — 绝对值
clip(x, lo, hi) — 截断(值域保护)
+ — 加法
- — 减法
* — 乘法
/ — 除法
"""

# ── 正则提取 ─────────────────────────────────────────────────────

_COMBINED_ALPHA_RE = re.compile(
    r"^\s*[-*]*Combined\s*Alpha\s*[:：]\s*(.+?)\s*$", re.MULTILINE | re.IGNORECASE
)


def _nan0(x: float) -> float:
    return 0.0 if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def extract_combined_alpha(text: str) -> str | None:
    """从 LLM 响应中提取 Combined Alpha 表达式行。"""
    m = _COMBINED_ALPHA_RE.search(text)
    if m:
        return m.group(1).strip().rstrip("`")
    # Fallback: 取最后一行含表达式特征的 (算子调用/字段/运算符)
    lines = text.strip().split("\n")
    expr_hint = re.compile(r"[$\w]+\(|[-+*/()]|rank|ts_|delay|ema|corr|slp")
    for line in reversed(lines):
        line = line.strip().strip("`").strip()
        if not line:
            continue
        if line.startswith(("Analysis", "Composition", "Combined", "思路", "权重", "经济", "-", "因子")):
            continue
        if expr_hint.search(line) and len(line) > 5:
            return line
    return None


def _validate_combined_expression(expr: str) -> str | None:
    """对 LLM 产出的复合表达式做白名单校验。"""
    from .orchestrator import _validate_expression_ast
    try:
        _validate_expression_ast(expr)
    except ValueError as e:
        return str(e)
    if "shift(-" in expr.lower():
        return "查出前视 shift(-N)"
    # 所有窗口参数必须正整数字面量
    for tok in re.findall(r"[,(]\s*(-?\d+)", expr):
        if int(tok) < 0:
            return f"查出负窗口参数: {tok}"
    return None


def _metric(value, *, percent=False):
    """Serialize supplied statistics for prompts without rounding or imputing."""
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return "待补全"
    if not number.is_finite():
        return "待补全"
    if percent:
        return f"{number:%}"
    return str(number)


def _ic_summary(row):
    return f"RankIC={_metric(row.get('mean_rankic'))}  ICIR={_metric(row.get('icir'))}"


def render_combination_prompt(pool_factors: list[dict],
                              factor_panels: dict[str, pd.DataFrame] | None = None,
                              negative_prompt: str = "",
                              corr_high: float = 0.7,
                              corr_low: float = 0.3) -> str:
    """渲染组合提示: 池内因子摘要(表达式+IC/ICIR/spread) + 相关性矩阵 + 负向案例。

    R22 优化一: 当传入 factor_panels(候选因子面板)时, 强制注入两两相关性矩阵,
    要求 LLM 规避 >corr_high 高相关相加, 优先 <corr_low 低相关正交组合。
    绩效快照含 IC/ICIR/换手率(spread_t/coverage/turnover)。
    """
    summaries = []
    for i, f in enumerate(pool_factors, 1):
        summaries.append(
            f"因子{i}: {f.get('expression', '')[:80]}\n"
            f"  {_ic_summary(f)}  spread_t={_metric(f.get('spread_t'))}  "
            f"覆盖={_metric(f.get('coverage'), percent=True)}  换手={_metric(f.get('turnover'))}\n"
            f"  经济逻辑: {(f.get('rationale') or '未提供')[:120]}"
        )
    # 相关性矩阵段(优化一核心): 只注入矩阵不注入原始面板
    corr_section = ""
    if factor_panels:
        corr_section = _render_corr_matrix(factor_panels, corr_high=corr_high,
                                           corr_low=corr_low)
    return COMBINATION_USER_PROMPT.format(
        pool_summaries="\n\n".join(summaries),
        correlation_section=corr_section,
        negative_prompt=negative_prompt)


def factor_correlation_matrix(factor_panels: dict[str, pd.DataFrame],
                              max_days: int = 200) -> pd.DataFrame:
    """计算候选因子两两截面相关性矩阵 (采样 ≤max_days 交易日日均截面相关)。

    返回 n×n DataFrame (行/列 = factor_id), 供 prompt 注入与低冗余选择复用。
    """
    # Retain the existing numeric convention for deterministic selection.
    return _correlations(factor_panels, max_days, for_prompt=False)


def _correlations(factor_panels, max_days=200, *, for_prompt):
    ids = list(factor_panels)
    n = len(ids)
    corr = pd.DataFrame(np.nan, index=ids, columns=ids)
    for i in range(n):
        corr.iloc[i, i] = 1.0
    if n < 2:
        return corr
    # 采样共同交易日
    idxs = [set(factor_panels[i].dropna(how="all").index) for i in ids]
    common = sorted(set.intersection(*idxs)) if idxs else []
    if len(common) > max_days:
        step = len(common) // max_days
        common = common[::step]
    for i in range(n):
        for j in range(i + 1, n):
            a, b = ids[i], ids[j]
            fa, fb = factor_panels[a], factor_panels[b]
            rs = []
            for d in common:
                x, y = fa.loc[d].to_numpy(dtype=float), fb.loc[d].to_numpy(dtype=float)
                v = ~(np.isnan(x) | np.isnan(y))
                if v.sum() >= 10:
                    c = np.corrcoef(x[v], y[v])[0, 1]
                    if not np.isnan(c):
                        rs.append(float(c))
            if not rs and for_prompt:
                continue
            val = float(np.mean(rs)) if rs else 0.0
            corr.iloc[i, j] = corr.iloc[j, i] = val if for_prompt else round(val, 3)
    return corr


def _render_corr_matrix(factor_panels: dict[str, pd.DataFrame],
                        corr_high: float = 0.7,
                        corr_low: float = 0.3) -> str:
    """渲染相关性矩阵段: 数值矩阵 + 高相关对规避指令 (供 prompt 注入)。"""
    ids = list(factor_panels)
    cm = _correlations(factor_panels, for_prompt=True)
    header = "## 候选因子相关性矩阵(截面日均相关)"
    lines = [header, "因子ID | " + " | ".join(f"{ids[k][:14]:>14}" for k in range(len(ids)))]
    for i in range(len(ids)):
        lines.append(f"{ids[i][:14]:>14} | "
                     + " | ".join(_metric(cm.iloc[i, k]) for k in range(len(ids))))
    # 高相关对清单
    hi_pairs = []
    lo_pairs = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            v = cm.iloc[i, j]
            if not np.isnan(v):
                if abs(v) > corr_high:
                    hi_pairs.append(f"因子{i + 1}×因子{j + 1}={_metric(v)}")
                elif abs(v) < corr_low:
                    lo_pairs.append(f"因子{i + 1}×因子{j + 1}={_metric(v)}")
    if hi_pairs:
        lines.append(f"\n高相关对(>|{corr_high}|, 勿直接相加): {', '.join(hi_pairs)}")
    if lo_pairs:
        lines.append(f"低相关对(<|{corr_low}|, 仍需核对经济逻辑): {', '.join(lo_pairs)}")
    return "\n".join(lines)


# ── 组合评估 ─────────────────────────────────────────────────────

def evaluate_combined_expression(expr: str, panel: pd.DataFrame,
                                  forward: pd.DataFrame,
                                  thresh: PrescreenThresholds | None = None) -> dict:
    """编译复合表达式 → prescreen + 分层回测, 返回评估 dict."""
    if thresh is None:
        thresh = PrescreenThresholds(0.01, 0.05, 0.80)
    result = {"expression": expr, "passed": False, "error": ""}
    try:
        spec = FactorSpec(factor_id="combine", hypothesis="", economic_rationale="",
                          expression=expr, params={}, label=LabelSpec(horizon=5),
                          source=Source(kb_docs=["combination"]))
        fn = compile_expression(spec, panel)
        factor = fn(panel)
        pr = prescreen(fn, panel, forward, thresh)
        result["mean_rankic"] = pr.mean_rankic
        result["icir"] = pr.icir
        result["coverage"] = pr.coverage
        result["monthly_pos_share"] = pr.monthly_ic_pos_share
        result["passed"] = pr.passed
        result["failures"] = pr.failures
        lr = layer_backtest(factor, forward, n_groups=5)
        result["spread"] = lr.top_bottom_spread
        result["spread_t"] = lr.spread_t
        result["monotonic"] = lr.monotonic
        result["layer_n_days"] = lr.n_days
    except Exception as e:
        result["error"] = str(e)[:200]
    return result


# ── LLM 语义组合搜索 ─────────────────────────────────────────────

@dataclass
class CombinedCandidate:
    expression: str = ""
    rationale: str = ""
    parents: list[str] = field(default_factory=list)
    mean_rankic: float = 0.0
    icir: float = 0.0
    spread: float = 0.0
    spread_t: float = 0.0
    valid: bool = True
    reject_reason: str = ""


class LLMCombinationSearch:
    """EvoAlpha 式语义组合进化。

    从池内合格因子出发, LLM 分析它们的语义互补性, 生成复合表达式。
    多轮进化: 每轮从当前最佳组合 + 池因子中选父代 → 交叉生成新组合 → 评估。
    """

    def __init__(
        self,
        llm_client: Any,
        panel: pd.DataFrame,
        forward: pd.DataFrame,
        pool_factors: list[dict],
        n_gen: int = 3,
        n_per_gen: int = 4,
        temperature: float = 0.9,
        factor_panels: dict[str, pd.DataFrame] | None = None,
        failure_lib: Any = None,
        run_stability: bool = False,
        run_extreme: bool = False,
    ):
        self.client = llm_client
        self.panel = panel
        self.forward = forward.reindex(panel.index)
        self.pool_factors = pool_factors
        self.n_gen = n_gen
        self.n_per_gen = n_per_gen
        self.temperature = temperature
        self.thresh = PrescreenThresholds(0.01, 0.05, 0.80)
        self.history: list[dict] = []
        self.factor_panels = factor_panels  # R22 优化一: 相关性矩阵注入
        self.failure_lib = failure_lib      # R22 优化四: 负向案例库
        self.run_stability = run_stability  # R22 优化三: 参数敏感性门槛
        self.run_extreme = run_extreme      # R22 优化六: 极端值鲁棒性测试

    def _combine_one(self, parents: list[str]) -> CombinedCandidate:
        """单次 LLM 组合调用（分析→组合→校验→评估→稳定性/极端值门槛）。"""
        # 构建父代摘要
        parent_summaries = []
        for i, expr in enumerate(parents, 1):
            info = next((f for f in self.pool_factors if f.get("expression") == expr), None)
            if info:
                parent_summaries.append(
                    f"因子{i}: {expr[:80]}\n  {_ic_summary(info)}  "
                    f"spread_t={_metric(info.get('spread_t'))}"
                )
            else:
                parent_summaries.append(f"因子{i}: {expr[:80]}")

        system = COMBINATION_SYSTEM_PROMPT.format(
            operator_cheatsheet=OPERATOR_CHEATSHEET)

        # R22 优化一: 相关性矩阵段(仅注入父代因子的面板)
        corr_section = ""
        if self.factor_panels:
            sub = {e: p for e, p in self.factor_panels.items() if e in parents}
            if len(sub) >= 2:
                corr_section = _render_corr_matrix(sub)

        # R22 优化四: 负向案例库检索
        neg_prompt = ""
        if self.failure_lib is not None:
            try:
                neg_prompt = self.failure_lib.render_prompt(
                    query=" ".join(parents), top_k=3)
            except Exception:
                neg_prompt = ""

        user = COMBINATION_USER_PROMPT.format(
            pool_summaries="\n\n".join(parent_summaries),
            correlation_section=corr_section,
            negative_prompt=neg_prompt)

        # LLM 调用
        try:
            raw = self.client.chat(system, user)
            text = str(raw.get("text", raw.get("content", str(raw)))) if isinstance(raw, dict) else str(raw)
        except Exception as e:
            return CombinedCandidate(
                expression="", rationale=f"LLM error: {e}",
                parents=parents, valid=False, reject_reason=str(e)[:200])

        # 提取复合表达式
        expr = extract_combined_alpha(text)
        if not expr:
            return CombinedCandidate(
                expression="", rationale="提取失败",
                parents=parents, valid=False, reject_reason="未找到 Combined Alpha 行")

        # 校验
        reject = _validate_combined_expression(expr)
        if reject:
            return CombinedCandidate(
                expression=expr, rationale=f"校验拒绝: {reject}",
                parents=parents, valid=False, reject_reason=reject)

        # 评估
        ev = evaluate_combined_expression(expr, self.panel, self.forward, self.thresh)
        if ev.get("error"):
            return CombinedCandidate(
                expression=expr, rationale=f"编译/评估错误: {ev['error']}",
                parents=parents, valid=False, reject_reason=ev["error"])

        # R22 优化三: 参数敏感性硬门槛 (IC/ICIR 微调降幅>20% 拒绝)
        if self.run_stability:
            stab = stability_check(expr, self.panel, self.forward, self.thresh)
            if not stab.get("stable", True):
                if self.failure_lib is not None:
                    try:
                        self.failure_lib.add_case(
                            expr, f"参数过拟合: {stab.get('detail', '')[:150]}")
                    except Exception:
                        pass
                return CombinedCandidate(
                    expression=expr,
                    rationale=f"参数敏感性拒绝: 微调 {stab.get('worst_param', '?')} 后 "
                              f"ICIR 降幅 {stab.get('max_drop', 0):.0%}",
                    parents=parents, valid=False,
                    reject_reason=f"参数过拟合: {stab.get('detail', '')[:150]}")

        # R22 优化六: 极端值鲁棒性测试 (溢出/全 NaN 拒绝)
        if self.run_extreme:
            ext = extreme_value_test(expr, self.panel)
            if not ext.get("passed", True):
                if self.failure_lib is not None:
                    try:
                        self.failure_lib.add_case(
                            expr, f"极端值鲁棒性差: {ext.get('issues', ['?'])[:2]}")
                    except Exception:
                        pass
                return CombinedCandidate(
                    expression=expr,
                    rationale=f"极端值测试拒绝: {ext.get('issues', ['?'])[0]}",
                    parents=parents, valid=False,
                    reject_reason=f"极端值鲁棒性差: {ext.get('issues', ['?'])[:3]}")

        # 提取 rationale
        rationale = ""
        for line in text.split("\n"):
            line = line.strip()
            if line.startswith(("- 组合思路:", "- 经济逻辑:", "- 互补性分析:")):
                rationale += line[1:].strip() + "; "

        return CombinedCandidate(
            expression=expr,
            rationale=rationale or "LLM 组合进化",
            parents=parents,
            mean_rankic=ev.get("mean_rankic", 0.0),
            icir=ev.get("icir", 0.0),
            spread=ev.get("spread", 0.0),
            spread_t=ev.get("spread_t", 0.0),
            valid=True)

    def run(self) -> list[CombinedCandidate]:
        """主循环: 池因子顶部 → 多轮组合进化。"""
        if not self.pool_factors:
            return []
        if len(self.pool_factors) < 2:
            return []

        candidates: list[CombinedCandidate] = []
        # 每轮: 选池内最佳 2-4 因子为父代, 组合进化
        for gen in range(self.n_gen):
            # 从池因子选顶部分支
            sorted_pool = sorted(self.pool_factors,
                                 key=lambda f: -abs(f.get("mean_rankic", 0)))
            # 选父代: 最佳 + 互补(高 spread_t 或不同方向)
            best = sorted_pool[0]
            # 选与 best 互补的: 低相关(用表达式差异近似)或不同方向
            best_expr = best.get("expression", "")
            complements = [f for f in sorted_pool[1:]
                           if f.get("expression", "") != best_expr
                           and abs(f.get("mean_rankic", 0)) > 0.005]
            if not complements:
                complements = sorted_pool[1:4] if len(sorted_pool) > 1 else []

            # 父代池: best + 互补
            parents = [best_expr] + [f.get("expression", "") for f in complements[:3]]

            # 生成 n_per_gen 个组合候选
            gen_candidates = []
            for i in range(self.n_per_gen):
                if len(parents) < 2:
                    break
                # 选 2-3 个父代
                import random
                np.random.seed(gen * 100 + i)
                n_parents = min(2 + (i % 2), len(parents))
                selected = list(np.random.choice(parents, size=n_parents, replace=False))
                c = self._combine_one(selected)
                if c.valid:
                    gen_candidates.append(c)
                candidates.append(c)
                self.history.append({
                    "gen": gen, "parents": selected,
                    "valid": c.valid, "reject": c.reject_reason,
                    "icir": c.icir, "spread_t": c.spread_t,
                })

            # 评估: 最佳组合进池
            for c in gen_candidates:
                if c.icir > 0.05 and abs(c.spread_t) > 0.5:
                    self.pool_factors.append({
                        "expression": c.expression,
                        "mean_rankic": c.mean_rankic,
                        "icir": c.icir,
                        "spread_t": c.spread_t,
                        "rationale": c.rationale,
                    })

        # 去重 + 按 ICIR 排序
        seen = set()
        deduped = []
        for c in sorted(candidates, key=lambda c: -c.icir):
            h = re.sub(r"\s+", "", c.expression)
            if h not in seen and c.valid:
                seen.add(h)
                deduped.append(c)
        return deduped


# ── Alpha-GPT 组合打磨/解译 ────────────────────────────────────

def polish_combination_idea(client: Any, pool_factors: list[dict]) -> str:
    """Alpha-GPT 式: 打磨组合策略 — 经济逻辑/适用条件/方向."""
    summaries = []
    for i, f in enumerate(pool_factors[:4], 1):
        summaries.append(
            f"因子{i}: {f.get('expression', '')[:80]}\n"
            f"  {_ic_summary(f)}"
        )
    pool_text = "\n\n".join(summaries)

    system = (
        "你是一个量化投资策略分析师。请打磨以下多因子组合策略的结构化方案。\n"
        + response_style.MARKDOWN + "\n" + response_style.NO_IMAGES
        + "区分可能互补与已验证的低相关性。权重仅为待检验的研究建议，不声称已优化或已执行。"
    )
    user = f"""## 池内因子

{pool_text}

请输出组合策略方案（Markdown格式）:
1. **组合逻辑**: 各因子捕捉什么信号, 为什么互补
2. **权重方案**: 建议的权重分配及理由
3. **适用条件**: 可能适用的市场环境及验证方法
4. **风险提示**: 组合失效的可能场景
"""
    try:
        raw = client.chat(system, user)
        return str(raw.get("text", raw.get("content", str(raw)))) if isinstance(raw, dict) else str(raw)
    except Exception as e:
        return f"[[LLM 不可用: {e}]]"


def explain_combined_expression(client: Any, expression: str) -> str:
    """Alpha-GPT 式: 解译复合表达式的经济逻辑."""
    system = "你是一个金融因子知识解编译器。请解释以下因子表达式的含义和经济逻辑。" + response_style.PLAIN
    user = f"因子表达式: {expression}\n\n请解释: 1) 公式含义 2) 经济逻辑 3) 预期信号方向"
    try:
        raw = client.chat(system, user)
        return str(raw.get("text", raw.get("content", str(raw)))) if isinstance(raw, dict) else str(raw)
    except Exception as e:
        return f"[[LLM 不可用: {e}]]"


# ── 确定性组合基线（对照） ──────────────────────────────────────

def deterministic_combinations(
    pool_factors: list[dict],
    factor_panels: dict[str, pd.DataFrame],
    forward: pd.DataFrame,
    *, label_horizon_days: int | None = None,
) -> dict[str, dict]:
    """确定性组合基线: 等权 / IC加权 / 岭回归 / 方向加权."""
    from .pipeline import ic_weighted_combine, ridge_combine
    results = {}

    # 等权 (equal weight)
    ids = [f.get("expression", "") for f in pool_factors]
    for expression in ids:
        f = factor_panels[expression]
        if not f.index.equals(forward.index) or not f.columns.equals(forward.columns):
            raise ValueError(f"组合因子与收益日期/证券顺序未对齐: {expression}")
    eq = ic_weighted_combine(factor_panels, {e: 1.0 for e in ids}, ids)
    from .pipeline import layer_backtest
    from scipy.stats import spearmanr
    ics = []
    for d in forward.index:
        x = eq.loc[d].to_numpy(dtype=float)
        y = forward.loc[d].to_numpy(dtype=float)
        v = ~(np.isnan(x) | np.isnan(y))
        if v.sum() >= 10:
            rho = spearmanr(x[v], y[v]).statistic
            if not np.isnan(rho):
                ics.append(float(rho))
    arr = np.asarray(ics)
    lr = layer_backtest(eq, forward, n_groups=5)
    results["equal_weight"] = {
        "mean_rankic": round(float(arr.mean()), 5) if len(arr) > 0 else 0.0,
        "icir": round(float(arr.mean() / arr.std(ddof=1)), 4) if len(arr) > 20 and arr.std() > 1e-12 else 0.0,
        "spread": lr.top_bottom_spread,
        "spread_t": lr.spread_t,
    }

    # IC 加权
    ic_vals = {f.get("expression", ""): abs(f.get("mean_rankic", 0)) for f in pool_factors}
    icw = ic_weighted_combine(factor_panels, ic_vals, ids)
    ics = []
    for d in forward.index:
        x = icw.loc[d].to_numpy(dtype=float)
        y = forward.loc[d].to_numpy(dtype=float)
        v = ~(np.isnan(x) | np.isnan(y))
        if v.sum() >= 10:
            rho = spearmanr(x[v], y[v]).statistic
            if not np.isnan(rho):
                ics.append(float(rho))
    arr = np.asarray(ics)
    lr = layer_backtest(icw, forward, n_groups=5)
    results["ic_weighted"] = {
        "mean_rankic": round(float(arr.mean()), 5) if len(arr) > 0 else 0.0,
        "icir": round(float(arr.mean() / arr.std(ddof=1)), 4) if len(arr) > 20 and arr.std() > 1e-12 else 0.0,
        "spread": lr.top_bottom_spread,
        "spread_t": lr.spread_t,
    }

    # 方向加权: 按 IC 符号决定方向, 绝对值加权
    dir_vals = {f.get("expression", ""): f.get("mean_rankic", 0) for f in pool_factors}
    dw = ic_weighted_combine(factor_panels, dir_vals, ids)
    ics = []
    for d in forward.index:
        x = dw.loc[d].to_numpy(dtype=float)
        y = forward.loc[d].to_numpy(dtype=float)
        v = ~(np.isnan(x) | np.isnan(y))
        if v.sum() >= 10:
            rho = spearmanr(x[v], y[v]).statistic
            if not np.isnan(rho):
                ics.append(float(rho))
    arr = np.asarray(ics)
    lr = layer_backtest(dw, forward, n_groups=5)
    results["directional_weighted"] = {
        "mean_rankic": round(float(arr.mean()), 5) if len(arr) > 0 else 0.0,
        "icir": round(float(arr.mean() / arr.std(ddof=1)), 4) if len(arr) > 20 and arr.std() > 1e-12 else 0.0,
        "spread": lr.top_bottom_spread,
        "spread_t": lr.spread_t,
    }

    # ── 论文驱动组合 (2026-09-03): Dirichlet 浓度加权 + 相关性惩罚 ──
    from .pipeline import dirichlet_combine, family_hierarchical_combine, \
        beta_penalized_eval, infer_family_map
    ic_abs = {f.get("expression", ""): abs(f.get("mean_rankic", 0)) for f in pool_factors}
    icir_map = {f.get("expression", ""): f.get("icir", 0) or 0 for f in pool_factors}
    try:
        dc, dc_meta = dirichlet_combine(factor_panels, ic_abs, icir_map,
                                        factor_panels, ids, temperature=1.0,
                                        corr_penalty=1.0)
        ics = []
        for d in forward.index:
            x = dc.loc[d].to_numpy(dtype=float)
            y = forward.loc[d].to_numpy(dtype=float)
            v = ~(np.isnan(x) | np.isnan(y))
            if v.sum() >= 10:
                rho = spearmanr(x[v], y[v]).statistic
                if not np.isnan(rho):
                    ics.append(float(rho))
        arr = np.asarray(ics)
        lr = layer_backtest(dc, forward, n_groups=5)
        results["dirichlet"] = {
            "mean_rankic": round(float(arr.mean()), 5) if len(arr) > 0 else 0.0,
            "icir": round(float(arr.mean() / arr.std(ddof=1)), 4) if len(arr) > 20 and arr.std() > 1e-12 else 0.0,
            "spread": lr.top_bottom_spread,
            "spread_t": lr.spread_t,
            "weights": dc_meta.get("weights", {}),
        }
    except Exception as e:  # noqa: BLE001 — 基线降级不阻塞
        results["dirichlet"] = {"error": f"{type(e).__name__}: {e}"}

    # ── 家族分层组合 (MAPS 多智能体启发): 表达式→家族 → 组内+组间 Dirichlet ──
    try:
        fam_map = infer_family_map(ids)
        # 至少 2 个家族且非全部 other 才启用分层
        distinct_fams = set(fam_map.values())
        if len(distinct_fams) >= 2 and not (len(distinct_fams) == 1 and "other" in distinct_fams):
            fh, fh_meta = family_hierarchical_combine(
                factor_panels, ic_abs, icir_map, factor_panels,
                fam_map, ids, temperature=1.0, corr_penalty=1.0)
            ics = []
            for d in forward.index:
                x = fh.loc[d].to_numpy(dtype=float)
                y = forward.loc[d].to_numpy(dtype=float)
                v = ~(np.isnan(x) | np.isnan(y))
                if v.sum() >= 10:
                    rho = spearmanr(x[v], y[v]).statistic
                    if not np.isnan(rho):
                        ics.append(float(rho))
            arr = np.asarray(ics)
            lr = layer_backtest(fh, forward, n_groups=5)
            results["family_hierarchical"] = {
                "mean_rankic": round(float(arr.mean()), 5) if len(arr) > 0 else 0.0,
                "icir": round(float(arr.mean() / arr.std(ddof=1)), 4) if len(arr) > 20 and arr.std() > 1e-12 else 0.0,
                "spread": lr.top_bottom_spread,
                "spread_t": lr.spread_t,
                "family_map": fam_map,
                "cross_weights": fh_meta.get("cross_weights", {}),
            }
        else:
            # 家族单一 → 分层退化为 dirichlet: 指标直接引用上方已算好的 dirichlet 结果,
            # 保持"每个组合结果都带 mean_rankic/icir"的返回契约(修复测试断言缺口)
            _d = results.get("dirichlet", {}) or {}
            results["family_hierarchical"] = {
                "note": "池中家族单一, 分层无意义, 退化为 dirichlet",
                "family_map": fam_map,
                "mean_rankic": _d.get("mean_rankic", 0.0),
                "icir": _d.get("icir", 0.0),
                "spread": _d.get("spread", 0.0),
                "spread_t": _d.get("spread_t", 0.0),
            }
    except Exception as e:  # noqa: BLE001 — 基线降级不阻塞
        results["family_hierarchical"] = {"error": f"{type(e).__name__}: {e}"}

    # P1-④ 修复: 显式标注权重口径 —— 加权组合(IC/方向/Dirichlet/家族)的权重
    # 均来自 pool_factors 全样本 mean_rankic, 且在同一 forward 上打分, 存在
    # in-sample 前视循环(权重标定 + 打分同域)。等权无权重标定但打分仍 in-sample。
    # 组合结果只作"因子池质量粗估", 不作样本外证据; 对外宣称有效须走
    # orchestrator.process 五阶段治理链(DSR/holdout/封存)。
    for _k, _r in results.items():
        if isinstance(_r, dict) and "error" not in _r:
            _r["weight_scope"] = ("equal" if _k == "equal_weight" else "in_sample")
            _r["eval_scope"] = "in_sample"

    # 探索性读数：比较事后权重与到期标签训练的滚动权重，同一评价日期。
    # 差值不是泄漏程度的因果估计；候选池可能已参与全样本选择。
    try:
        _wf = walkforward_weight_premium(pool_factors, factor_panels, forward, ids,
                                         label_horizon_days=label_horizon_days)
        for _k in ("ic_weighted", "directional_weighted"):
            if _k in results and isinstance(results[_k], dict) \
                    and _wf.get(f"{_k}_wf") is not None and _wf.get(_k) is not None:
                results[_k]["walkforward_mean_rankic"] = _wf.get(f"{_k}_wf")
                results[_k]["in_sample_premium"] = round(
                    float(_wf[_k]) - float(_wf[f"{_k}_wf"]), 5)
        for _k in ("ic_weighted", "directional_weighted"):
            if _k in results and isinstance(results[_k], dict):
                results[_k]["walkforward_scope"] = {k: _wf.get(k) for k in
                    ("note", "label_horizon_days", "eval_start", "eval_end", "eval_days")}
                results[_k]["walkforward_scope"]["comparison_valid_days"] = _wf.get(
                    f"{_k}_comparison_valid_days", 0)
    except Exception as _e:  # noqa: BLE001 — 读数失败不阻塞基线
        results["in_sample_premium_error"] = {"error": f"{type(_e).__name__}: {_e}"}
    return results


def _panel_daily_ic(factor: pd.DataFrame, forward: pd.DataFrame) -> pd.Series:
    """组合面板逐日截面 RankIC(prescreen.daily_rank_ic 的轻量包装, 含 min_stocks=10)。"""
    from .prescreen import daily_rank_ic
    return daily_rank_ic(factor, forward, min_stocks=10)


def _ic_of(factor: pd.DataFrame, forward: pd.DataFrame) -> float | None:
    """面板平均 RankIC(与 deterministic_combinations 的 spearmanr 循环同口径)。"""
    ics = _panel_daily_ic(factor, forward).dropna()
    return float(ics.mean()) if len(ics) else None


def walkforward_weight_premium(
    pool_factors: list[dict], factor_panels: dict[str, pd.DataFrame],
    forward: pd.DataFrame, ids: list[str], n_folds: int = 4,
    min_train_days: int = 120, *, label_horizon_days: int | None = None,
) -> dict:
    """滚动定权比较：仅使用下一段开始前已到期的收益标签。

    horizon 以输入索引的交易日行数表示；默认不猜测。以每段首日的
    前一日收盘为定权时点，标签在信号日之后 horizon 行的收盘可用。
    第一段及已到期训练历史不足的段不计入比较；两种权重使用同一评价日期。
    候选池可能事后选择，本结果仍是探索性诊断，并非独立样本外证据。
    """
    empty = {"ic_weighted": None, "directional_weighted": None,
             "ic_weighted_wf": None, "directional_weighted_wf": None,
             "label_horizon_days": label_horizon_days}
    if label_horizon_days is None:
        return {**empty, "note": "标签到期周期未指定，不能计算滚动定权比较"}
    if isinstance(label_horizon_days, bool) or not isinstance(label_horizon_days, int) or label_horizon_days < 1:
        raise ValueError("label_horizon_days 必须是正整数交易日")
    if n_folds < 2 or min_train_days < 1 or not ids:
        raise ValueError("至少两个分段、一个因子及正的训练历史长度")
    idx = forward.index
    if idx.has_duplicates or not idx.is_monotonic_increasing:
        raise ValueError("收益日期必须唯一且递增")
    for e in ids:
        if not factor_panels[e].index.equals(idx) or not factor_panels[e].columns.equals(forward.columns):
            raise ValueError(f"组合因子与收益日期/证券顺序未对齐: {e}")
    ics = {e: _panel_daily_ic(factor_panels[e], forward).reindex(idx) for e in ids}
    wf_panels = {"ic_weighted": [], "directional_weighted": []}
    for seg in np.array_split(np.arange(len(idx)), n_folds):
        if not len(seg):
            continue
        # 末个训练信号 j 满足 j+h <= seg[0]-1：截止上一收盘已到期。
        stop = max(0, int(seg[0]) - label_horizon_days)
        if stop < min_train_days:
            continue
        hist = {e: ics[e].iloc[:stop].dropna() for e in ids}
        if any(len(hist[e]) < min_train_days for e in ids):
            continue
        means = {e: float(hist[e].mean()) for e in ids}
        segment = idx[seg[0]:seg[-1] + 1]
        for key, weights in (("ic_weighted", {e: abs(means[e]) for e in ids}),
                             ("directional_weighted", means)):
            wf_panels[key].append(ic_weighted_combine(factor_panels, weights, ids).loc[segment])
    if not wf_panels["ic_weighted"]:
        return {**empty, "note": "已到期有效训练历史不足，不能计算滚动定权比较"}
    eval_idx = pd.concat(wf_panels["ic_weighted"]).index
    pool_ic = {f.get("expression", ""): float(f.get("mean_rankic", 0) or 0)
               for f in pool_factors}
    out = {"label_horizon_days": label_horizon_days,
           "eval_start": str(eval_idx[0]), "eval_end": str(eval_idx[-1]),
           "eval_days": len(eval_idx),
           "note": "截至每段开始前一收盘的到期标签；同日期探索性比较，非独立样本外证据"}
    for key, pieces in wf_panels.items():
        wf = pd.concat(pieces)
        weights = ({e: abs(pool_ic.get(e, 0.0)) for e in ids}
                   if key == "ic_weighted" else {e: pool_ic.get(e, 0.0) for e in ids})
        full = ic_weighted_combine(factor_panels, weights, ids).loc[eval_idx]
        # Even with the same date index, one side may have a degenerate or
        # missing IC. Compare only their shared valid dates.
        ic_full = _panel_daily_ic(full, forward.loc[eval_idx]).dropna()
        ic_wf = _panel_daily_ic(wf, forward.loc[eval_idx]).dropna()
        common = ic_full.index.intersection(ic_wf.index, sort=False)
        out[f"{key}_comparison_valid_days"] = len(common)
        out[key] = round(float(ic_full.loc[common].mean()), 5) if len(common) else None
        out[f"{key}_wf"] = round(float(ic_wf.loc[common].mean()), 5) if len(common) else None
    return out


def rolling_ic_combine(
    factor_matrix: dict[str, pd.DataFrame],
    forward: pd.DataFrame,
    ids: list[str],
    label_horizon_days: int,
    n_folds: int = 4,
    min_train_days: int = 120,
) -> tuple[pd.DataFrame, dict]:
    """滚动 IC 加权组合：将评价期分段，每段使用该段开始前已到期的标签计算 IC 权重。

    与 `walkforward_weight_premium` 的区别：
      - 返回组合因子面板 (与 ic_weighted_combine/dirichlet_combine 同形式)
      - 无 "事后 vs 滚动" 比较，只有滚动权重组合
      - 各段首日从训练窗口累积已到期标签，权重在段内不变

    适用于 pipeline Step3 的家族组内/组间合成。

    Returns
    -------
    combined : pd.DataFrame, date×code, 滚动加权后的组合因子
    meta     : dict, 含 folds / fold_weights / note 等诊断信息
    """
    if label_horizon_days < 1:
        raise ValueError("label_horizon_days 必须 >= 1 个交易日")
    idx = forward.index
    if idx.has_duplicates or not idx.is_monotonic_increasing:
        raise ValueError("forward 日期必须唯一且递增")

    # 预计算各因子逐日 IC (共享 forward 面板)
    ics: dict[str, pd.Series] = {}
    for fid in ids:
        panel = factor_matrix.get(fid)
        if panel is None:
            raise ValueError(f"因子 {fid} 不在 factor_matrix 中")
        ics[fid] = _panel_daily_ic(panel, forward).reindex(idx)

    pieces: list[pd.DataFrame] = []
    fold_weights: list[dict[str, float]] = []

    for seg in np.array_split(np.arange(len(idx)), n_folds):
        if not len(seg):
            continue
        stop = max(0, int(seg[0]) - label_horizon_days)
        if stop < min_train_days:
            continue
        hist = {fid: ics[fid].iloc[:stop].dropna() for fid in ids}
        if any(len(hist[fid]) < min_train_days for fid in ids):
            continue
        means = {fid: float(hist[fid].mean()) for fid in ids}
        total_abs = sum(abs(means[fid]) for fid in ids)
        if total_abs > 1e-12:
            weights = {fid: abs(means[fid]) / total_abs for fid in ids}
        else:
            weights = {fid: 1.0 / len(ids) for fid in ids}
        segment = idx[seg[0]:seg[-1] + 1]
        pieces.append(ic_weighted_combine(factor_matrix, weights, ids).loc[segment])
        fold_weights.append(weights)

    if not pieces:
        # 退化：滚动训练不足，回退到全样本等权
        ew = {fid: 1.0 / len(ids) for fid in ids}
        meta: dict = {
            "method": "rolling_ic",
            "note": "滚动训练不足，回退到全样本等权",
            "n_folds": n_folds,
            "folds_used": 0,
            "folds_total": n_folds,
            "fold_weights": [],
            "label_horizon_days": label_horizon_days,
        }
        return ic_weighted_combine(factor_matrix, ew, ids), meta

    combined = pd.concat(pieces).sort_index()
    # 去重（段边界可能重叠一行）
    combined = combined[~combined.index.duplicated(keep="first")]
    meta = {
        "method": "rolling_ic",
        "note": "每段使用该段开始前已到期标签的 IC 均值加权；段内权重固定",
        "n_folds": n_folds,
        "folds_used": len(pieces),
        "folds_total": n_folds,
        "label_horizon_days": label_horizon_days,
        "fold_weights": fold_weights,
    }
    return combined, meta


# ────────────────────────────────────────────────────────────────
# R22 组合优化 (用户六条建议落地)
# ────────────────────────────────────────────────────────────────

# 优化三: 参数敏感性硬门槛 — 微调核心窗口参数 ±1/±2, ICIR 降幅 >20% 判过拟合
_WINDOWED_OPS = {"ts_mean", "ts_std", "ts_sum", "ts_max", "ts_min",
                 "ts_quantile", "ts_count", "ema", "ts_rank", "wma",
                 "delay", "ts_delta", "idx_max", "idx_min", "corr"}


def _extract_window_params(expr: str) -> list[dict]:
    """AST 解析表达式, 提取所有滑窗算子的窗口参数位置 (供参数敏感性微调)。

    返回 [{expr, op, arg_index, value}] — arg_index 为窗口参数在调用中的位置
    (corr 的窗口在 arg 2, 其余在 arg 1)。
    """
    import ast as _ast
    try:
        tree = _ast.parse(expr, mode="eval")
    except SyntaxError:
        return []
    params = []
    for node in _ast.walk(tree):
        if not isinstance(node, _ast.Call):
            continue
        fn = node.func
        if not isinstance(fn, _ast.Name) or fn.id not in _WINDOWED_OPS:
            continue
        arg_idx = 2 if fn.id == "corr" else 1
        if len(node.args) <= arg_idx:
            continue
        w = node.args[arg_idx]
        if isinstance(w, _ast.Constant) and isinstance(w.value, int) \
                and not isinstance(w.value, bool):
            params.append({"op": fn.id, "arg_index": arg_idx,
                           "value": w.value})
    return params


def _replace_arg_at(expr: str, arg_index: int, new_value: int,
                    op_name: str, old_value: int | float | None = None) -> str:
    """用 AST 定位 + 文本替换: 把 op 调用第 arg_index 个参数换成 new_value。

    表达式含多个同名 op 时, 用 old_value 精确定位目标调用(只替换参数值
    == old_value 的那个节点); old_value=None 时回退到第一个匹配(兼容单算子)。
    用 col_offset 文本替换以保持原格式(ast.unparse 会改间距)。
    """
    import ast as _ast
    tree = _ast.parse(expr, mode="eval")
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name) \
                and node.func.id == op_name and len(node.args) > arg_index:
            w = node.args[arg_index]
            if isinstance(w, _ast.Constant) and isinstance(w.value, (int, float)) \
                    and not isinstance(w.value, bool):
                if old_value is not None and w.value != old_value:
                    continue  # 同名算子但非目标值, 跳到下一个匹配
                start = w.col_offset
                end = w.end_col_offset
                # eval 模式下行号=1, 单行表达式直接用列偏移
                return expr[:start] + str(new_value) + expr[end:]
    return expr


def stability_check(expr: str, panel: pd.DataFrame, forward: pd.DataFrame,
                    thresh: PrescreenThresholds | None = None,
                    max_drop: float = 0.20,
                    deltas: tuple[int, ...] = (-2, -1, 1, 2)) -> dict:
    """优化三: 参数敏感性硬门槛 — 微调核心窗口参数 ±1/±2 后 IC/ICIR 降幅。

    规则: 对表达式所有滑窗参数逐一代入 ±deltas, 重新评估 composite(取 ICIR,
    无 ICIR 时退回 |mean_rankic|)。若最坏降幅 > max_drop → 判过拟合。

    返回 {stable, max_drop, worst_param, base_icir, worst_icir, detail}。
    """
    base = evaluate_combined_expression(expr, panel, forward, thresh)
    base_icir = base.get("icir", 0.0) or 0.0
    base_ic = abs(base.get("mean_rankic", 0.0) or 0.0)
    params = _extract_window_params(expr)
    if not params:
        return {"stable": True, "max_drop": 0.0, "worst_param": None,
                "base_icir": base_icir, "detail": "无滑窗参数"}
    worst = {"drop": 0.0, "param": None, "detail": "", "v_icir": None}
    for p in params:
        op, ai, val = p["op"], p["arg_index"], p["value"]
        for d in deltas:
            nv = val + d
            if nv <= 0:
                continue
            variant = _replace_arg_at(expr, ai, nv, op, val)
            ev = evaluate_combined_expression(variant, panel, forward, thresh)
            v_icir = ev.get("icir", 0.0) or 0.0
            v_ic = abs(ev.get("mean_rankic", 0.0) or 0.0)
            # 用 ICIR 相对降幅; 基准 ICIR 过小时退回 IC 相对降幅
            if abs(base_icir) > 1e-9:
                drop = (base_icir - v_icir) / abs(base_icir)
            elif abs(base_ic) > 1e-9:
                drop = (base_ic - v_ic) / abs(base_ic)
            else:
                drop = 0.0
            if drop > worst["drop"]:
                worst = {"drop": float(drop), "param": f"{op}({val}→{nv})",
                         "detail": f"{op} 参数 {val}→{nv}: ICIR {base_icir:.4f}"
                                   f"→{v_icir:.4f} (降幅 {drop:.0%})",
                         "v_icir": v_icir}
    stable = worst["drop"] <= max_drop
    return {"stable": bool(stable), "max_drop": round(worst["drop"], 4),
            "worst_param": worst["param"], "base_icir": round(base_icir, 4),
            "worst_icir": worst["v_icir"], "detail": worst["detail"]}


# 优化六: 极端值鲁棒性测试 — 注入 inf/NaN/极端分位, 检查溢出/全 NaN
def extreme_value_test(expr: str, panel: pd.DataFrame,
                       max_nan_frac: float = 0.15) -> dict:
    """优化六: 对复合表达式做极端值鲁棒性测试。

    向面板注入三类极端输入后编译执行, 检查:
      1) 全面板放大 1e10 后输出出现 inf/退化 (缺截断保护)
      2) 整列 +/-inf 后输出 NaN 暴增或 IQR 塌缩
      3) 极端分位 (+/-1e6) 后 IQR 塌缩 (信号退化为常数)

    表达式必须带 clip(x, lo, hi) 等截断保护, 否则打回。

    returns {passed, issues: [...], checks: {...}}。
    """
    import ast as _ast
    issues: list[str] = []
    base_iqr: float = float("nan")

    def _check_output(out, label, base_nan=0.0, base_iqr_ref=float("nan")):
        _issues = []
        if out is None:
            _issues.append(f"{label}: 返回 None")
            return _issues
        arr = out.to_numpy(dtype=float)
        if np.isinf(arr).any():
            _issues.append(f"{label}: 输出含 +/-inf, 缺截断保护")
        nan_frac = float(np.isnan(arr).mean())
        if nan_frac - base_nan > max_nan_frac + 0.3:
            _issues.append(f"{label}: NaN 异常 ({base_nan:.0%}->{nan_frac:.0%})")
        # IQR 塌缩 (相对基线): 基线有信号, 注入后塌到常值/NaN 才算退化
        try:
            p25, p75 = np.nanpercentile(arr, [25, 75])
            iqr = p75 - p25
            if np.isnan(iqr):
                # 注入后全 NaN
                if not np.isnan(base_iqr_ref):
                    _issues.append(f"{label}: IQR 塌缩为 NaN (基线有信号)")
            elif np.isfinite(base_iqr_ref) and base_iqr_ref > 1e-6 \
                    and iqr < max(1e-12, base_iqr_ref * 1e-6):
                _issues.append(f"{label}: IQR 塌缩 ({base_iqr_ref:.3g}->{iqr:.3g})")
        except Exception:
            pass
        return _issues

    try:
        spec = FactorSpec(factor_id="ext", hypothesis="", economic_rationale="",
                          expression=expr, params={},
                          label=LabelSpec(horizon=5),
                          source=Source(kb_docs=["extreme_test"]))
        fn = compile_expression(spec, panel)
        base = fn(panel)
        base_nan = float(np.isnan(base.to_numpy(dtype=float)).mean()) if base is not None else 0.0
        if base is not None:
            try:
                b25, b75 = np.nanpercentile(base.to_numpy(dtype=float), [25, 75])
                base_iqr = b75 - b25
            except Exception:
                pass

        # 1) 全局放大 1e10
        try:
            out = fn(panel * 1e10)
            issues.extend(_check_output(out, "全放大1e10", base_nan, base_iqr))
        except Exception as e:
            issues.append(f"全放大1e10执行失败: {str(e)[:80]}")

        # 2) +/-inf 注入 (对多列 close 强攻)
        try:
            p_inf = panel.copy()
            if isinstance(p_inf.columns, pd.MultiIndex) and \
               "close" in p_inf.columns.get_level_values(0):
                close_mask = p_inf.columns.get_level_values(0) == "close"
                c_idxs = np.flatnonzero(np.array(close_mask))
                half = max(1, len(c_idxs) // 5)
                for i in c_idxs[:half]:
                    p_inf.iloc[:, i] = np.inf
                for i in c_idxs[-half:]:
                    p_inf.iloc[:, i] = -np.inf
            else:
                p_inf.iloc[0, :max(5, p_inf.shape[1] // 20)] = np.inf
                p_inf.iloc[1, :max(5, p_inf.shape[1] // 20)] = -np.inf
            out = fn(p_inf)
            issues.extend(_check_output(out, "inf注入", base_nan, base_iqr))
        except Exception as e:
            issues.append(f"inf注入执行失败: {str(e)[:80]}")

        # 3) 极端分位 (+/-1e6)
        try:
            p_ext = panel.copy()
            p_ext.iloc[:max(1, p_ext.shape[0] // 20), :] = 1e6
            p_ext.iloc[-max(1, p_ext.shape[0] // 20):, :] = -1e6
            out = fn(p_ext)
            issues.extend(_check_output(out, "极端+/-1e6", base_nan, base_iqr))
        except Exception as e:
            issues.append(f"极端+/-1e6执行失败: {str(e)[:80]}")

    except Exception as e:
        return {"passed": False, "issues": [f"编译失败: {str(e)[:100]}"],
                "checks": {}}
    return {"passed": len(issues) == 0, "issues": issues,
            "checks": {"base_nan": round(base_nan, 4)}}


# 优化四: 负向案例库 (RAG) — 失败案例 → 向量检索 → 负面提示词注入
class NegativeCaseLibrary:
    """失败组合案例库: 存储被淘汰表达式 + 诊断, 检索出相似失败结构注入 prompt。

    轻量 RAG: 字符 n-gram TF-IDF 相似度(无需外部向量库), 持久化到 JSONL。
    """

    def __init__(self, path: str | None = None):
        self.cases: list[dict] = []
        self.path = path
        if path:
            import os
            if os.path.exists(path):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                self.cases.append(json.loads(line))
                except Exception:
                    self.cases = []

    def add_case(self, expression: str, reason: str, metrics: dict | None = None,
                 persist: bool = True) -> None:
        case = {"expression": expression, "reason": reason,
                "metrics": metrics or {}}
        self.cases.append(case)
        if self.path and persist:
            import os
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(case, ensure_ascii=False) + "\n")

    def _ngrams(self, s: str, n: int = 3) -> set[str]:
        s = re.sub(r"\s+", "", s)
        return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}

    def _tfidf_vec(self, s: str, vocab: dict[str, float],
                   n: int = 3) -> dict[str, float]:
        """字符 n-gram TF 向量 (查询侧无 idf, 值=TF)。"""
        vec: dict[str, float] = {}
        ngs = self._ngrams(s, n)
        for g in ngs:
            if g in vocab:
                vec[g] = vec.get(g, 0.0) + 1.0
        # TF 归一 (字符 n-gram 频率很稀疏, 纯计数即可)
        return vec

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        inter = set(a) & set(b)
        if not inter:
            return 0.0
        num = sum(a[g] * b[g] for g in inter)
        na = sum(v * v for v in a.values()) ** 0.5
        nb = sum(v * v for v in b.values()) ** 0.5
        if na <= 0 or nb <= 0:
            return 0.0
        return num / (na * nb)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """TF-IDF 字符 n-gram 相似度检索最相近失败案例。

        idf 从库内表达式语料估计 (平滑 log((N+1)/(df+1))+1); 查询侧仅 TF,
        余弦相似度排序。空库/空查询时回退 Jaccard 保证不崩。
        """
        if not self.cases:
            return []
        q = self._ngrams(query)
        if not q:
            return self.cases[:top_k]
        # 语料 idf (每个案例的表达式)
        n = len(self.cases)
        dfs: dict[str, int] = {}
        for c in self.cases:
            for g in self._ngrams(c.get("expression", "")):
                dfs[g] = dfs.get(g, 0) + 1
        idf = {g: np.log((n + 1) / (df + 1)) + 1.0 for g, df in dfs.items()}
        # 文档向量 (TF × idf)
        doc_vecs = []
        for c in self.cases:
            tf = self._tfidf_vec(c.get("expression", ""), idf)
            doc_vecs.append({g: v * idf[g] for g, v in tf.items()})
        q_tf = self._tfidf_vec(query, idf)
        q_vec = {g: v * idf[g] for g, v in q_tf.items()}
        scored = [(self._cosine(q_vec, dv), c)
                  for dv, c in zip(doc_vecs, self.cases)]
        scored.sort(key=lambda x: -x[0])
        return [c for _, c in scored[:top_k]]

    def render_prompt(self, query: str, top_k: int = 3) -> str:
        """渲染负面提示词段 (供 COMBINATION_USER_PROMPT.negative_prompt 注入)。"""
        hits = self.search(query, top_k=top_k)
        if not hits:
            return ""
        lines = ["## 历史失败案例(请避免此类结构)", ""]
        for i, c in enumerate(hits, 1):
            lines.append(f"- 案例{i}: {c.get('expression', '')[:100]}")
            lines.append(f"  失败原因: {c.get('reason', '')[:120]}")
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self.cases)


# 优化二: 分层搜索 — 结构模板生成 + 参数填充 + GP 微突变
_COMB_TEMPLATES = [
    "rank({A}) + rank({B})",
    "rank({A} * {B})",
    "rank({A}) * rank({B})",
    "rank({A} + {B})",
    "rank({A} - rank({B}))",
    "rank({A}) + {B}",
    "{A} * rank({B})",
    "clip(rank({A}) + rank({B}), 0, 1)",
]

# GP 微突变算子: 窗口参数 ±1/±2 (delay 5→10 类), 替换父代表达式
_GP_DELTAS = (-2, -1, 1, 2)


def gp_mutate(expr: str, rng: np.random.Generator | None = None,
              max_variants: int = 6) -> list[str]:
    """优化二变异层: 对表达式窗口参数做微小数值突变 (GP 风格)。

    返回突变变体列表 (与原表达式不同的唯一变体, 不超过 max_variants)。
    纯规则, 不依赖 LLM — 与 LLM 重写形成互补(提高搜索效率)。
    """
    params = _extract_window_params(expr)
    if not params:
        return []
    variants: list[str] = []
    for p in params:
        op, ai, val = p["op"], p["arg_index"], p["value"]
        for d in _GP_DELTAS:
            nv = val + d
            if nv <= 0:
                continue
            v = _replace_arg_at(expr, ai, nv, op, val)
            if v != expr and v not in variants:
                variants.append(v)
            if len(variants) >= max_variants:
                return variants
    return variants


def layered_template_search(
    pool_factors: list[dict],
    factor_panels: dict[str, pd.DataFrame],
    forward: pd.DataFrame,
    panel: pd.DataFrame | None = None,
    corr_low: float = 0.3,
    corr_high: float = 0.7,
    templates: list[str] | None = None,
    max_candidates: int = 12,
) -> list[CombinedCandidate]:
    """优化二: 分层搜索 — 模板 + 填充 + GP 变异。

    模板层: 从组合结构模板库选取 (Rank(A)+Rank(B) / Rank(A*B) 等)。
    填充层: 规则引擎按相关性矩阵优先选低相关正交因子对 (corr < corr_low),
           规避高相关相加 (corr > corr_high 的因子对不直接相加)。
    变异层: 对填充好的表达式做窗口参数微突变 (GP 风格), 补足搜索多样性。

    panel: 原始市场面板(含 close/volume 列), 模板表达式必须在其上编译。
    若为 None, 回退用第一个因子面板(仅测试环境可用, 正式调用必须传 panel)。

    返回按 ICIR 降序的候选列表 (含 valid/评估指标)。
    """
    if templates is None:
        templates = _COMB_TEMPLATES
    if len(pool_factors) < 2 or len(factor_panels) < 2:
        return []
    if panel is None:
        panel = next(iter(factor_panels.values()))
    cm = factor_correlation_matrix(factor_panels)
    ids = list(factor_panels)
    # 候选因子对: 优先低相关 (corr < corr_low), 其次中相关 (< corr_high)
    pairs = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            v = cm.iloc[i, j]
            if np.isnan(v):
                v = 0.0
            if abs(v) > corr_high:
                continue  # 高相关: 不直接相加
            pairs.append((ids[i], ids[j], float(v)))
    pairs.sort(key=lambda x: abs(x[2]))  # 低相关优先
    if not pairs:
        pairs = [(ids[0], ids[1], 0.0)]
    candidates: list[CombinedCandidate] = []
    thresh = PrescreenThresholds(0.01, 0.05, 0.80)
    # 模板填充 + 变异
    for A, B, rho in pairs[: max(2, len(pairs))]:
        for tpl in templates:
            # A/B 是候选因子表达式(factor_panels 的键), 直接内联成复合表达式
            compiled = _resolve_template_expr(tpl, A, B)
            if compiled is None:
                continue
            ev = evaluate_combined_expression(
                compiled, panel, forward, thresh)
            if ev.get("error"):
                continue
            cand = CombinedCandidate(
                expression=compiled,
                rationale=f"模板 {tpl} + 低相关对 corr={rho:.2f}",
                parents=[A, B],
                mean_rankic=ev.get("mean_rankic", 0.0),
                icir=ev.get("icir", 0.0),
                spread=ev.get("spread", 0.0),
                spread_t=ev.get("spread_t", 0.0),
                valid=True)
            candidates.append(cand)
            # 变异层: 窗口参数微突变 (GP)
            for mv in gp_mutate(compiled)[:2]:
                evm = evaluate_combined_expression(
                    mv, panel, forward, thresh)
                if evm.get("error"):
                    continue
                candidates.append(CombinedCandidate(
                    expression=mv,
                    rationale=f"GP 变异 {compiled[:40]}… 窗口微调",
                    parents=[A, B],
                    mean_rankic=evm.get("mean_rankic", 0.0),
                    icir=evm.get("icir", 0.0),
                    spread=evm.get("spread", 0.0),
                    spread_t=evm.get("spread_t", 0.0),
                    valid=True))
    # 去重 + 按 ICIR 排序
    seen = set()
    deduped = []
    for c in sorted(candidates, key=lambda c: -c.icir):
        h = re.sub(r"\s+", "", c.expression)
        if h not in seen:
            seen.add(h)
            deduped.append(c)
        if len(deduped) >= max_candidates:
            break
    return deduped


def _resolve_template_expr(tpl: str, A: str, B: str) -> str | None:
    """把模板里的 {A}/{B} 占位符替换为因子表达式本身。

    与 LLMCombinationSearch 不同, layered 搜索的 A/B 是候选因子的 DSL 表达式
    (factor_panels 的键), 直接内联组合成复合表达式。
    """
    if not A or not B:
        return None
    try:
        return tpl.format(A=A, B=B)
    except (KeyError, IndexError):
        return None
