"""混合因子挖掘 — 表达式空间 LLM增强遗传搜索 + 函数空间 LLM函数生成 (R17).

两条路线 (优化意见#7 的推广, 对标 gf04"深度学习2.0"再挖掘范式与 M05 GP双控):

路线A「可控表达式搜索」: LLM 提供金融逻辑与**子表达式基因**(gene bank),
  遗传算法在基因拼接空间做高强度搜索。与 data/exp_c_gp_mining.py 的纯随机
  初始种群不同, 初始种群与变异素材来自 LLM 的金融先验; 与 agent_loop 的
  纯 LLM 提案不同, 搜索由算法而非模型完成——LLM 出假设, GA 出算力。
  个体 = 基因经白名单算子拼接的表达式, 用既有 compile_expression 沙箱求值。

路线B「开放函数式生成」: LLM 直接写可运行的 pandas/numpy 因子函数
  (合约: factor(data: dict[str, DataFrame]) -> DataFrame 宽表),
  经 AST 安全审查 + 沙箱执行 + RankIC 评测 + 行为去重(|corr|>0.6, 与
  FactorPool 同阈值), 幸存函数沉淀进**工具函数库**, 其代码作为下一轮提示词
  的可复用工具; 每轮的评测指标与淘汰原因作为**历史反馈**注入提示词——
  假设→生成→评测→反馈→沉淀 的完整链条。

诚实边界:
* 路线A是"基因级"遗传搜索(拼接/交换/变异发生在子表达式粒度), 不是子树级GP;
  好处是每个个体天然携带基因来源(金融逻辑可溯源), 代价是搜索空间小于树GP。
* 两路线的候选只产出候选证书/工件, **不自动入池**——仍走既有闸门链
  (prescreen/fullcheck/holdout/PBO), 本模块不缩短任何一道闸。
* OOS 封存纪律: 搜索与适配全程只接触 IS+VAL 段, OOS 由调用方持有。
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import random
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from .prescreen import daily_rank_ic, coverage_of
from . import response_style

# 与 FactorPool 一致的行为去重硬闸 (formulaic-alpha-mining 第5步)
CORR_HARD_LIMIT = 0.6
# 函数空间合约: 生成的函数名固定, 入参是字段宽表字典, 返回宽表因子面板
FACTOR_FUNC_NAME = "factor"
_FORBIDDEN_CALLS = {"eval", "exec", "open", "__import__", "compile",
                    "getattr", "setattr", "delattr", "globals", "locals",
                    "vars", "input", "breakpoint"}
_FORBIDDEN_MODULES = {"os", "sys", "subprocess", "pathlib", "shutil",
                      "socket", "requests", "urllib", "importlib",
                      "pickle", "builtins"}


# ---------------------------------------------------------------------------
# 路线A: LLM 基因库 + 基因级遗传搜索
# ---------------------------------------------------------------------------

@dataclass
class GACandidate:
    """遗传搜索产出的候选(带金融逻辑溯源, 但不自动入池)。"""
    expression: str
    rationale: str                      # 基因来源拼接(可溯放到 LLM seed)
    genes_used: list[str]
    is_icir: float = float("nan")       # 搜索适应度(IS段)
    val_icir: float = float("nan")      # 收敛观察(VAL段, 不参与选择)

    def to_dict(self) -> dict:
        return asdict(self)


class LLMGeneBank:
    """LLM 产出种子表达式 + 子表达式基因库(带金融逻辑)。"""

    def __init__(self, seeds: list[dict]):
        self.seeds = seeds                       # [{expression, rationale, genes}]
        self.genes: list[tuple[str, str]] = []   # [(基因表达式, 来源rationale)]
        for s in seeds:
            for g in s.get("genes", []):
                if g and g not in [x[0] for x in self.genes]:
                    self.genes.append((g, s.get("rationale", "")))

    @classmethod
    def build(cls, client: Any, query: str) -> "LLMGeneBank":
        """client.chat(system,user) -> JSON {"seeds":[{expression,rationale,genes[]}]}"""
        system = ("你是量化因子研究员。输出严格JSON: "
                  '{"seeds":[{"expression":"<白名单DSL表达式>",'
                  '"rationale":"<金融逻辑一句话>","genes":["<子表达式1>", ...]}]}。'
                  "变量只有 close/volume/high/low(宽表); 算子: rank/delay/ts_mean/"
                  "ts_std/ts_delta/corr/slp/abs 及 R18 扩展包(ts_sum/ts_max/ts_min/"
                  "ts_quantile/ts_count/ema/wma/ts_rank/idx_max/idx_min/resi/rsquare/"
                  "sign)与四则运算。genes 是可独立复用的子表达式。"
                  + response_style.FACTOR_FIELDS)
        user = f"研究问题: {query}\n请给出4个种子表达式, 每个带2-3个基因。"
        raw = client.chat(system, user)
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            raise ValueError("LLMGeneBank: LLM 响应中未找到 JSON")
        j = json.loads(m.group(0))
        seeds = j.get("seeds") or []
        if not seeds:
            raise ValueError("LLMGeneBank: seeds 为空")
        return cls(seeds)

    # 基因拼接的合法包装: 一元/二元白名单算子模板
    _TEMPLATES = ["{g}", "rank({g})", "abs({g})", "-({g})",
                  "({a})+({b})", "({a})-({b})", "({a})*({b})",
                  "rank(({a})/({b}))"]

    def random_individual(self, rng: random.Random) -> tuple[str, list[str]]:
        t = rng.choice(self._TEMPLATES)
        g1, r1 = rng.choice(self.genes)
        if "{b}" in t or "{a})" in t and "{b}" in t:
            g2, r2 = rng.choice(self.genes)
            expr = t.format(a=g1, b=g2, g=g1)
            used, rat = sorted({g1, g2}), f"{r1}; {self._rat_of(g2)}"
        else:
            expr = t.format(a=g1, b=g1, g=g1)
            used, rat = [g1], r1
        return expr, f"基因{used} | {rat}".strip(" |")

    def _rat_of(self, g: str) -> str:
        for ge, r in self.genes:
            if ge == g:
                return r
        return ""

    def crossover(self, e1: str, e2: str, rng: random.Random) -> str:
        """基因级交叉: 用另一父本的基因替换其中的一个基因子串(存在则替换)。"""
        for ge, _ in self.genes:
            if ge in e2 and ge in e1 and rng.random() < 0.5:
                other = rng.choice([g for g, _ in self.genes])
                return e1.replace(ge, f"({other})", 1)
        return e1

    def mutate(self, expr: str, rng: random.Random) -> str:
        g_new, _ = rng.choice(self.genes)
        for g_old, _ in self.genes:
            if g_old in expr:
                return expr.replace(g_old, f"({g_new})", 1)
        wrap = rng.choice(["rank({})", "abs({})", "-({})"])
        return wrap.format(expr)


class GeneSpliceSearch:
    """基因级遗传搜索。IS 段选优, VAL 段只做收敛观察(patience 早停), OOS 不接触。

    M05 GP双控锚点: 适应度=IS ICIR; 验证集适应度曲线只用于早停观察,
    不回填选择; 提前停代数与最终 VAL 读数如实写入产物(防搜索过拟合的证据)。
    """

    def __init__(self, bank: LLMGeneBank, panel: pd.DataFrame,
                 forward: pd.DataFrame, is_end: Any, val_end: Any,
                 pop: int = 24, n_gen: int = 12, patience: int = 4,
                 seed: int = 42):
        self.bank, self.panel, self.forward = bank, panel, forward
        self.is_end, self.val_end = pd.Timestamp(is_end), pd.Timestamp(val_end)
        self.pop, self.n_gen, self.patience = pop, n_gen, patience
        self.rng = random.Random(seed)
        self.history: list[dict] = []

    # -- 评估: 只切 IS / VAL 段, OOS 数据在结构上进不了本类 --
    def _icir(self, expr: str, lo: pd.Timestamp, hi: pd.Timestamp) -> float:
        from .orchestrator import compile_expression
        from .spec import FactorSpec
        try:
            fn = compile_expression(FactorSpec(
                factor_id="ga", hypothesis="ga", economic_rationale="ga",
                expression=expr, params={}), self.panel)
            fac = fn(self.panel).reindex(self.panel.index)
        except Exception:
            return float("nan")
        mask = (fac.index > lo) & (fac.index <= hi)
        if mask.sum() < 20:
            return float("nan")
        ic = daily_rank_ic(fac[mask], self.forward.reindex(fac.index)[mask])
        ic = ic.dropna()
        if len(ic) < 10 or ic.std() == 0:
            return float("nan")
        return float(ic.mean() / ic.std())

    def run(self) -> list[GACandidate]:
        rng = self.rng
        # 初始种群: LLM 种子 + 基因随机拼接
        population: list[tuple[str, str]] = [
            (s["expression"], s.get("rationale", "")) for s in self.bank.seeds]
        while len(population) < self.pop:
            population.append(self.bank.random_individual(rng))
        scored: list[tuple[float, str, str]] = []
        for expr, rat in population:
            scored.append((_nan0(self._icir(expr, pd.Timestamp("1970-01-01"),
                                            self.is_end)), expr, rat))
        best_val, stale = -np.inf, 0
        for gen in range(self.n_gen):
            scored.sort(key=lambda t: -t[0])
            elites = scored[:max(2, self.pop // 4)]
            # 锦标赛选择 + 交叉/变异
            children: list[tuple[str, str]] = []
            while len(children) < self.pop - len(elites):
                c1 = min(rng.sample(scored, k=min(4, len(scored))),
                         key=lambda t: -t[0])
                c2 = min(rng.sample(scored, k=min(4, len(scored))),
                         key=lambda t: -t[0])
                expr = self.bank.crossover(c1[1], c2[1], rng)
                if rng.random() < 0.4:
                    expr = self.bank.mutate(expr, rng)
                children.append((expr, c1[2]))
            pool = elites + [(0.0, e, r) for e, r in children]
            scored = [(_nan0(self._icir(e, pd.Timestamp("1970-01-01"),
                                        self.is_end)), e, r) for _, e, r in pool]
            # VAL 收敛观察(不参与选择)
            top_expr = max(scored, key=lambda t: t[0])[1]
            val_now = _nan0(self._icir(top_expr, self.is_end, self.val_end))
            self.history.append({"gen": gen, "best_is_icir": scored[0][0],
                                 "top_val_icir": val_now})
            if val_now > best_val + 1e-4:
                best_val, stale = val_now, 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        scored.sort(key=lambda t: -t[0])
        out: list[GACandidate] = []
        seen_expr: set[str] = set()
        for fit, expr, rat in scored:
            if expr in seen_expr:
                continue
            seen_expr.add(expr)
            used = [g for g, _ in self.bank.genes if g in expr]
            out.append(GACandidate(expression=expr, rationale=rat,
                                   genes_used=used, is_icir=fit,
                                   val_icir=self._icir(expr, self.is_end,
                                                       self.val_end)))
            if len(out) >= 5:
                break
        return out


def _nan0(x: float) -> float:
    return 0.0 if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


# ---------------------------------------------------------------------------
# 路线B: LLM 函数空间生成 + 工具函数库 + 历史反馈
# ---------------------------------------------------------------------------

@dataclass
class FactorFunction:
    factor_id: str
    hypothesis: str
    rationale: str
    code: str
    navigation_binding: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


_ATTR_BLOCKLIST = {   # R14-安全: pd.io.common.os.system 类属性链逃逸的根名 (任意位置即拒)
    "io", "os", "sys", "subprocess", "pathlib", "shutil", "common", "socket",
    "ctypes", "pty", "spawn", "popen", "system", "execv", "readline",
    "read_csv", "read_parquet", "read_excel", "read_pickle", "read_json",
    "to_csv", "to_parquet", "to_pickle", "to_excel", "to_json",
    "urlopen", "Request", "Connection", "Session"}


def validate_function_code(code: str) -> None:
    """AST 安全审查: 白名单式拒绝越界代码(与表达式沙箱同纪律, 面向函数体)。

    命名空间已内置 np/pd, 故一律禁止 import——合约写进提示词, 审查兜底。
    R14 审计修复: 仅禁 dunder 不够——pd.io.common.os.system 全链无 dunder。
    追加属性名黑名单 (链上任一段命中即拒) 与文件系统读函数禁用。
    ⚠ 定位=纵深防御非真沙箱: 生产运行 LLM 代码须走进程/容器隔离 (挂账 R14)。
    """
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("函数代码禁止 import(命名空间已内置 np/pd)")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                raise ValueError(f"函数代码禁止 dunder 属性: {node.attr}")
            if node.attr in _ATTR_BLOCKLIST:
                raise ValueError(f"函数代码禁止属性: {node.attr}")
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in _FORBIDDEN_CALLS:
                raise ValueError(f"函数代码禁止调用: {f.id}")
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_CALLS:
            raise ValueError(f"函数代码禁止引用: {node.id}")
    if FACTOR_FUNC_NAME not in code:
        raise ValueError(f"函数代码必须定义 {FACTOR_FUNC_NAME}()")


def safe_exec_function(code: str, *, _fixture: bool = False) -> Callable[[dict], pd.DataFrame]:
    """审查后执行: 命名空间只暴露 np/pd, builtins 清空。

    【fixture-only — 审计2026-10-11 P1】AST 审查 + 空 builtins 不是可信沙箱
    (挡不住无限循环/巨型分配/极端递归/审查遗漏的库级能力链)。本函数默认拒绝
    任何调用; 只有测试 fixture 显式传 ``_fixture=True`` 才放行。生产/入口路径
    不允许也不会传该参数 — hybrid_mine 主入口已永久封锁 (复审 D), 正式挖掘
    路径只走受限 DSL。子进程沙箱 (CPU/内存/wall-time/禁网) 仍为登记待办。
    """
    if not _fixture:
        raise RuntimeError(
            "safe_exec_function 已限 fixture-only (审计2026-10-11 P1): AST 审查+空 "
            "builtins 非可信沙箱; 测试请显式 _fixture=True, 生产路径用受限 DSL")
    validate_function_code(code)
    ns: dict = {"np": np, "pd": pd, "__builtins__": {}}
    exec(compile(code, "<factor_function>", "exec"), ns)  # noqa: S102
    fn = ns.get(FACTOR_FUNC_NAME)
    if not callable(fn):
        raise ValueError("factor() 未定义或不可调用")
    return fn


def evaluate_function(fn: Callable, data: dict[str, pd.DataFrame],
                      forward: pd.DataFrame, *, navigation=None) -> dict:
    """RankIC 口径评测(IC/ICIR/coverage), 失败如实记 error 不抛。"""
    if navigation is not None:
        navigation.reserve('evaluations', 'function_evaluation')
        navigation.verify_panel(pd.concat(data,axis=1))
    try:
        fac = fn(data)
        if not isinstance(fac, pd.DataFrame):
            return {"error": "factor() 返回的不是 DataFrame"}
        fac = fac.reindex(forward.index)
        ic = daily_rank_ic(fac, forward).dropna()
        if len(ic) < 10:
            return {"error": f"有效IC样本不足({len(ic)})"}
        return {"rankic_mean": float(ic.mean()), "rankic_std": float(ic.std()),
                "icir": float(ic.mean() / ic.std()) if ic.std() else None,
                "coverage": coverage_of(fac), "n_days": int(len(ic))}
    except Exception as e:                                  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


class FunctionLibrary:
    """工具函数库: 幸存函数落盘(.py + manifest + IC序列), 行为去重,
    并渲染成下一轮提示词的可复用工具与历史反馈。"""

    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.manifest_path = os.path.join(root, "library_manifest.json")
        if os.path.exists(self.manifest_path):
            self.manifest = json.load(open(self.manifest_path, encoding="utf-8"))
        else:
            self.manifest = {"entries": []}

    def _code_path(self, factor_id: str) -> str:
        return os.path.join(self.root, f"{factor_id}.py")

    def admit(self, fn_rec: FactorFunction, ic: pd.Series,
              metrics: dict) -> tuple[bool, str]:
        """行为去重(|corr|>0.6 与库内任一) + 代码指纹去重 + 质量门槛;
        通过则落盘。"""
        # 修复: 无信号函数不入库——此前只查重不查质量, 真实数据上
        # RankIC=-0.0015/ICIR=-0.008 的函数也被 admitted, 库被垃圾污染。
        # 门槛与预筛契约同口径(|RankIC|>=0.01 或 |ICIR|>=0.1, 探索轨放宽档)。
        m = metrics or {}
        rk = m.get("rankic_mean")
        icr = m.get("icir")
        if rk is None or icr is None:
            return False, f"评测缺指标(rankic={rk}, icir={icr})"
        if abs(float(rk)) < 0.01 and abs(float(icr)) < 0.1:
            return False, (f"信号过弱不入库: |RankIC|={abs(float(rk)):.4f} "
                           f"|ICIR|={abs(float(icr)):.3f} (门槛 |RankIC|>=0.01 或 |ICIR|>=0.1)")
        sha = hashlib.sha1(fn_rec.code.encode()).hexdigest()[:12]
        ic_str = ic.copy()
        ic_str.index = ic_str.index.astype(str)
        for e in self.manifest["entries"]:
            if e["sha1"] == sha:
                return False, f"代码指纹重复(与 {e['factor_id']})"
        for e in self.manifest["entries"]:
            if e.get("ic") and len(ic) > 0:
                old = pd.Series(e["ic"])          # index 已转为 str 日期
                joined = pd.concat([old, ic_str], axis=1, join="inner").dropna()
                if len(joined) > 30:
                    c = float(joined.corr().iloc[0, 1])
                    if abs(c) > CORR_HARD_LIMIT:
                        return False, f"与 {e['factor_id']} RankIC相关{c:.2f}>0.6"
        with open(self._code_path(fn_rec.factor_id), "w", encoding="utf-8") as f:
            f.write(fn_rec.code)
        self.manifest["entries"].append({
            "factor_id": fn_rec.factor_id,
            "hypothesis": fn_rec.hypothesis, "rationale": fn_rec.rationale,
            "code_file": os.path.basename(self._code_path(fn_rec.factor_id)),
            "sha1": sha, "metrics": metrics,
            "ic": {k: (None if (isinstance(v, float) and np.isnan(v)) else v)
                   for k, v in ic_str.items()},
            "accepted_at": str(ic.index[-1].date()) if len(ic) else "",
        })
        self._save()
        return True, "admitted"

    def _save(self) -> None:
        json.dump(self.manifest, open(self.manifest_path, "w",
                                      encoding="utf-8"),
                  ensure_ascii=False, indent=1)

    def tools_text(self, max_chars: int = 2200) -> str:
        """幸存函数代码渲染为提示词工具区(可复用经验沉淀的读侧)。"""
        parts = []
        for e in self.manifest["entries"][-4:]:
            p = os.path.join(self.root, e["code_file"])
            if os.path.exists(p):
                code = open(p, encoding="utf-8").read()
                parts.append(f"# 已入库: {e['factor_id']} (IC均值="
                             f"{e['metrics'].get('rankic_mean')})\n{code}")
        return "\n\n".join(parts)[-max_chars:]

    def feedback_text(self, last_evals: list[dict]) -> str:
        """历史反馈: 上轮各候选的指标与淘汰原因(诚实反馈, 含失败)。"""
        from .research_feedback import ResearchFeedback, render_feedback
        records = []
        for ev in last_evals:
            supplied = ev.get('research_feedback')
            if isinstance(supplied, ResearchFeedback):
                records.append(supplied); continue
            if isinstance(supplied, dict):
                from dataclasses import fields
                try:
                    records.append(ResearchFeedback(**{f.name:supplied[f.name] for f in fields(ResearchFeedback) if f.name in supplied}))
                except (TypeError, ValueError):
                    pass
                continue
            metrics = ev.get("metrics", {})
            records.append(ResearchFeedback(
                candidate_id=ev.get("factor_id", ""), stage="function_evaluation",
                partition=ev.get("partition", "unknown"), metrics=metrics,
                reason=metrics.get("error") or ev.get("reason", ""),
                failure_type="execution" if "error" in metrics else "",
                scope=ev.get("scope", {})))
        return "上一轮函数评测反馈 (RankIC均值=rankic_mean；已入库仅指工具库):\n" + render_feedback(records)



class FunctionFactory:
    """路线B 生成端: 提示词 = 研究问题 + 历史反馈 + 工具函数库。"""

    @staticmethod
    def generate(client: Any, query: str, feedback: str = "",
                 tools: str = "", navigation=None) -> FactorFunction:
        system = (
            "你是量化因子研究员, 直接写可运行的 pandas/numpy 因子函数。"
            "严格输出JSON: {\"factor_id\":\"f_xxx\",\"hypothesis\":\"...\","
            "\"rationale\":\"<金融逻辑>\",\"code\":\"<python源码>\"}。"
            "合约: def factor(data: dict[str, pd.DataFrame]) -> pd.DataFrame, "
            "data 含 'close'/'volume' 宽表(date×code), 返回同形状因子面板。"
            "命名空间只有 np/pd; 禁止 import/文件/dunder。"
            "优先向量化(rolling/rank/shift), 不要显式循环。")
        user = f"研究问题: {query}\n\n{feedback}\n\n可复用工具函数库:\n{tools}"
        if navigation is not None:
            navigation.begin_candidate('function_generation')
            user += navigation.prompt() + '\n此次函数 JSON 另含 params.navigation_plan；代码差异必须在 difference 中说明。'
            client = navigation.client(client)
        raw = client.chat(system, user)
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            raise ValueError("FunctionFactory: LLM 响应中未找到 JSON")
        j = json.loads(m.group(0))
        binding = navigation.validate_proposal('', j.get('params') or {}) if navigation is not None else {}
        return FactorFunction(factor_id=j["factor_id"],
                              hypothesis=j.get("hypothesis", ""),
                              rationale=j.get("rationale", ""),
                              code=j["code"], navigation_binding=binding)
