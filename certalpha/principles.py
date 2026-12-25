"""经济金融/数学原理闸门 — 随机生成因子必须过原理关.

两层:
  1. 确定性数学检查 math_check(expression) — 零网络, 硬闸:
     * 窗口字面量 1..250 (交易频率合法性)
     * 嵌套深度/算子数上限 (复杂度正则, 防 AlphaAgent 指出的表达式过拟合)
     * 截面可比性: 禁价格水平因子 — 裸 close 的线性组合在不同价股间不可比,
       必须含 rank/比值/ts_std/ts_delta/corr/slp 等无量纲化成分
  2. LLM 经济批判 (仅真 API 客户端时启用; Scripted/Mock 离线轨跳过):
     假设-表达式对齐度 + 经济机制明确性 + 数学合理性 打分, 不合格回喂修订

结论只做"生成端质量关", 不替下游回测闸门(DSR/PBO/holdout)做任何判断;
批判报告留痕 spec.params["principle"], 进 ledger 可审计。
"""
from __future__ import annotations

import ast
from . import response_style
from dataclasses import dataclass, field

# 字段/家族唯一事实源 (用户贴文方案 2026-10-06): 白名单此前在
# principles/orchestrator/research_chat/llm_adapter/export_jq 五处复制, 已漂移。
from .factor_contract import (  # noqa: E402
    FUNDAMENTAL_FIELDS, PRICE_FIELDS, compile_whitelist,
    expression_names as _contract_expression_names,
)

# ---------------------------------------------------------------------------
# 经济机制归类 — 生成端必须能把假设归入其中一类(否则是"数字游戏")
# ---------------------------------------------------------------------------

MECHANISM_TAXONOMY: dict[str, str] = {
    "风险溢价": "高波动/高特质风险股票要求补偿 → 低波动/低贝塔溢价",
    "信息扩散": "信息缓慢扩散产生可预测的漂移 → 动量/分析师/关注度异象",
    "流动性溢价": "低流动性/高交易成本资产要求补偿 → 非流动性/换手率异象",
    "行为偏差": "过度反应/反应不足/锚定 → 反转/乖离回归/隔夜收益异象",
    "动量与均值回归": "趋势延续与超跌修复的时变结构 → 均线/突破/反转",
    "量价关系": "量能确认或背离揭示趋势强度 → 量价背离/缩量企稳",
    "微观结构": "订单流/冲击成本/知情交易 → 聪明钱/龙虎榜/日内形态",
    # 第8类(用户贴文方案 2026-10-06): 基本面族需要自己的经济解释,
    # 否则 rank(roe) 只能勉强塞进"风险溢价/信息扩散", 经济归因失真。
    "基本面定价": ("盈利能力、投资强度、资产质量和现金流影响未来现金流预期、"
                   "财务风险与市场定价修正"),
}

_WINDOW_MIN, _WINDOW_MAX = 1, 250
_MAX_DEPTH = 6          # AST 嵌套深度上限
_MAX_OPERATORS = 12     # 算子调用数上限(复杂度正则)
# R18: 扩展包中天然无量纲/截面可比的算子一并纳入
# (ts_rank/rsquare/sign 输出为比值·单位无关; idx_max/idx_min/ts_count 单位=天)
_SCALE_FREE_OPS = {"rank", "ts_std", "ts_delta", "corr", "slp",
                   "ts_rank", "rsquare", "sign", "idx_max", "idx_min",
                   "ts_count"}
# 编译白名单: 直接取 orchestrator._OPERATOR_VARS(其本身由 factor_contract 组合),
# 零复制。数据源是否真挂载由编译预检按能力合同二次判定。
_ALLOWED_VARS = set(compile_whitelist())
# 与 orchestrator.make_operator_env 编译白名单一致(22 个算子, 含 clip)。
# 维度/无量纲检查由 _SCALE_FREE_OPS + 价格水平检查负责, 函数白名单只拦编译不存在的函数
# (修复: 此前仅 8 个算子, 与 R18 扩展的 ts_rank/rsquare/sign/idx_max 等脱节 → 误拦)。
_ALLOWED_FUNCS = {"rank", "delay", "ts_mean", "ts_std", "ts_delta",
                  "corr", "slp", "abs", "ts_sum", "ts_max", "ts_min",
                  "ts_quantile", "ts_count", "ema", "sign", "ts_rank",
                  "idx_max", "idx_min", "resi", "rsquare", "wma", "clip"}
# 注: clip(low, high) 为 R22 优化六极端值截断算子, orchestrator 已支持,
# LLM 生成的表达式可用 clip(-5,5) 作极端值保护——此前 _ALLOWED_FUNCS 漏列
# clip, 导致原理闸门误拒(白名单外函数), 与编译沙箱口径分叉。


def _walk_depth(node: ast.AST, depth: int = 0) -> tuple[int, int]:
    """返回 (最大嵌套深度, 函数调用数)。"""
    max_d, calls = depth, 0
    for child in ast.iter_child_nodes(node):
        d, c = _walk_depth(child, depth + 1)
        max_d = max(max_d, d)
        calls += c
    if isinstance(node, ast.Call):
        calls += 1
    return max_d, calls


def math_check(expression: str) -> list[str]:
    """确定性数学原理检查。返回违规列表(空=通过)。不查前视(下游有检测器)。"""
    issues: list[str] = []
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        return [f"表达式语法错误: {e}"]

    depth, n_calls = _walk_depth(tree)
    if depth > _MAX_DEPTH:
        issues.append(
            f"嵌套深度 {depth} 超上限 {_MAX_DEPTH}(复杂度正则: 防表达式过拟合)。"
            f"请减少一层函数嵌套, 删除或拆分一个算子——例如把 `ts_mean(close,5)/ts_std(close,5)`"
            f" 拆成 `ts_mean(close,5)` 或 `ts_std(close,5)` 单独使用,"
            f"或用单层 `rank(close/delay(close,n))` 扁平结构替换多层嵌套。"
            f"参考: `rank(-close/delay(close,5)+1)` = depth 6 刚好压线 (已含rank+delay两个算子,"
            f"再加ts_mean就超7)。请砍到 depth ≤ 6。")
    if n_calls > _MAX_OPERATORS:
        issues.append(f"算子调用数 {n_calls} 超上限 {_MAX_OPERATORS}(复杂度正则)")

    # 窗口字面量: Call 的 int 位置参数一律视为窗口(与 DSL 约定一致)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for a in node.args:
                if isinstance(a, ast.Constant) and type(a.value) is int:
                    if not (_WINDOW_MIN <= a.value <= _WINDOW_MAX):
                        issues.append(
                            f"窗口字面量 {a.value} 越界 [{_WINDOW_MIN},{_WINDOW_MAX}]"
                            f"(交易日频率合法性)")
                elif isinstance(a, ast.Constant) and isinstance(a.value, float) \
                        and not (0.0 < a.value <= _WINDOW_MAX):
                    issues.append(f"数值字面量 {a.value} 越界(疑似非法窗口/系数)")

    # 数据源合法性: 表达式只能引用日线面板存在的字段。盘口挂单(buy1_volume/
    # sell1_volume)/L2/财务等字段不存在 —— 在调用 LLM 批判前确定性拦截, 避免无效修订。
    # 注意: 函数名(rank/delay...)也是 ast.Name 节点, 须排除 Call.func 自身。
    func_node_ids = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    seen_bad_vars: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and id(node) not in func_node_ids \
                and node.id not in _ALLOWED_VARS and node.id not in seen_bad_vars:
            seen_bad_vars.add(node.id)
            issues.append(
                f"使用了数据面板不存在的变量 {node.id!r}"
                f"(表达式仅允许 close/volume/high/low/open/amount 及已挂载的估值/预期/财务变量 pe_ttm/pb/eps_now/roe 等; "
                f"盘口挂单/L2/其他财务字段不可入表达式, "
                f"须改用日线价量与已挂载字段构造)")

    # 函数白名单: ts_sum/ts_max/min 等白名单外算子在此确定性拦截(与编译器
    # make_operator_env 暴露面一致), 不再浪费一轮修订到编译失败。
    seen_bad_funcs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id not in _ALLOWED_FUNCS \
                and node.func.id not in seen_bad_funcs:
            seen_bad_funcs.add(node.func.id)
            issues.append(
                f"使用了白名单外的函数 {node.func.id!r}"
                f"(仅允许编译白名单算子: rank/delay/ts_mean/ts_std/ts_delta/"
                f"corr/slp/abs/ts_sum/ts_max/ts_min/ts_quantile/ts_count/ema/"
                f"sign/ts_rank/idx_max/idx_min/resi/rsquare/wma)")

    # 截面可比性: 裸价格水平量不可比。表达式必须含 rank 或除法(比值)或
    # ts_std/ts_delta/corr/slp 等无量纲化成分; 减法/加法不构成无量纲化
    # (close-5 仍是价格水平量, 高低价股间不可比)。
    has_scale = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                    and n.func.id in _SCALE_FREE_OPS for n in ast.walk(tree))
    has_ratio = isinstance(tree.body, ast.BinOp) and \
        isinstance(tree.body.op, ast.Div)
    has_rank = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id == "rank" for n in ast.walk(tree))
    if not (has_scale or has_ratio or has_rank):
        issues.append(
            "价格水平因子不可截面比较: 需含 rank/除法(比值)/ts_std/ts_delta/"
            "corr/slp 等无量纲化成分(如 `rank(close - delay(close,1))`, "
            "而非 `close - 5`)")
    return issues


# ---------------------------------------------------------------------------
# 三维原理讲解 — 数学/经济/金融文本(AI 生成后给实验室展示)
# ---------------------------------------------------------------------------

EXPLAIN_SYSTEM = """你是量化研究方法论讲师。给定因子假设与表达式, 用中文输出三个维度的原理讲解,
只输出 JSON(每段 60-140 字, 面向评审, 不写套话):
{"math": "数学原理: 表达式的统计结构、无量纲化如何保证截面可比、信号构造的数学含义",
 "econ": "经济学原理: 信息/行为/流动性等机制为何产生可预测的截面收益差",
 "finance": "金融学原理: 定价含义、风险溢价或错误定价的来源、组合构建方向与代价"}
公式书写硬性规范(必须遵守):
1. 凡出现公式一律用 LaTeX 包裹: 行内公式 \\( ... \\)、独立公式 \\[ ... \\];
2. 只用标准 LaTeX 命令: 求和 \\sum_{k=1}^{20}(上下限用 \\sum 非 Unicode Σ)、
   希腊字母 \\lambda \\mu \\sigma(非 λ μ σ)、分数 \\frac{分子}{分母}、上标 ^{} 下标 _{};
3. 禁止 Unicode 数学符号(Σλμαβ)直接出现在正文, 禁止半 LaTeX 如 Σ_{k=1}^{20}。""" + response_style.FIELDS


def explain_principles(spec, client) -> dict:
    """三维原理讲解。离线/失败 → 模板兜底(诚实标注 source), 不编造论文引用。"""
    offline = client is None or type(client).__name__ in ("ScriptedClient", "MockClient")
    if not offline:
        try:
            from .llm_adapter import _extract_json
            raw = client.chat(EXPLAIN_SYSTEM, (
                f"[因子]\n假设: {spec.hypothesis}\n经济逻辑: {spec.economic_rationale}\n"
                f"表达式: {spec.expression}\n机制: {spec.params.get('mechanism', '')}\n"
                f"请输出 JSON。"))
            try:
                d = _extract_json(raw)
            except ValueError:
                if getattr(client, 'task', None):
                    client.stage = 'principles_json_repair'
                raw = client.chat('你是JSON语法校正器。只输出包含math、econ、finance的合法JSON对象。'
                    '保持原有含义，公式改成中文文字说明，避免使用任何反斜杠。', raw)
                d = _extract_json(raw)
            if all(d.get(k) for k in ("math", "econ", "finance")):
                return {"math": str(d["math"])[:400], "econ": str(d["econ"])[:400],
                        "finance": str(d["finance"])[:400], "source": "llm"}
        except Exception:  # noqa: BLE001
            if getattr(client, 'task', None):
                raise
            pass
    mech = str(spec.params.get("mechanism", ""))
    mech_text = MECHANISM_TAXONOMY.get(mech, "机制归类待定: 建议对照八类经济机制说明预测力来源")
    return {
        "math": (f"表达式 {spec.expression} 仅用工程白名单算子构造: rank 保证截面可比(无量纲), "
                 f"ts_* 算子刻画时序结构; 已通过窗口范围(1-250)与复杂度上限检查。"),
        "econ": f"经济机制: {mech or '(待归类)'}。{mech_text}。该结构把机制映射为可交易的截面信号。",
        "finance": ("金融含义: 按表达式方向构建 Top-N 等权多头组合, 超额收益来源为上述机制的"
                    "系统性定价偏差; 须经预筛与 DSR/PBO/holdout 验证后方可持续, 历史回测不代表未来收益。"),
        "source": "offline_template",
    }


def explain_for_expression(expression: str, mechanism: str, rationale: str) -> dict:
    """无 LLM 的确定性讲解(内置候选用, 与 explain_principles 模板同口径)。"""
    class _S:  # 轻量 duck-type
        hypothesis = rationale
        economic_rationale = rationale
        expression = expression
        params = {"mechanism": mechanism}
    return explain_principles(_S(), None)


# ---------------------------------------------------------------------------
# LLM 经济批判 — 假设-表达式对齐(AlphaAgent Eq.7 思路) + 机制归类
# ---------------------------------------------------------------------------

CRITIC_SYSTEM = """你是量化研究方法论的批判者。给定一个因子假设(假设/经济逻辑/
表达式), 按经济金融与数学原理打分, 只输出 JSON:
{
  "mechanism": "八类之一: 风险溢价/信息扩散/流动性溢价/行为偏差/动量与均值回归/量价关系/微观结构/基本面定价",
  "alignment": <0-5 整数, 表达式是否忠实实现了所述经济逻辑>,
  "math_sanity": <0-5 整数, 数学形式合理性(无量纲化/窗口合理/结构非退化)>,
  "verdict": "pass" 或 "revise",
  "issues": ["具体问题(如: 假设说反转但表达式是动量方向; 未做无量纲化)"]
}
标准: alignment>=3 且 math_sanity>=3 且能明确归入八类机制之一 → pass。
verdict=revise 时 issues 必须给出可操作的修改方向。只输出 JSON。""" + response_style.FIELDS


def critic_user_prompt(spec) -> str:
    return (
        f"[因子假设]\n假设: {spec.hypothesis}\n"
        f"经济逻辑: {spec.economic_rationale}\n"
        f"表达式: {spec.expression}\n"
        f"族: {spec.params.get('family', '?')}\n\n"
        f"数据边界(判违规依据): 表达式变量只允许编译白名单内字段(价量6项 + "
        f"估值/预期/财务字段, 完整清单由 factor_contract 能力合同按数据源给出); "
        f"当前数据源未挂载的变量由编译预检在编译期拒绝, 属正常数据边界而非表达式违规; "
        f"family=fundamental 时表达式必须至少引用一个基本面字段(roe/pe_ttm/净利等)。\n"
        f"参考机制归类表:\n" +
        "\n".join(f"- {k}: {v}" for k, v in MECHANISM_TAXONOMY.items()) +
        "\n\n请批判性评估并输出 JSON。")


@dataclass
class PrincipleReport:
    math_issues: list[str] = field(default_factory=list)
    mechanism: str = ""
    alignment: int | None = None
    math_sanity: int | None = None
    verdict: str = "pending"
    issues: list[str] = field(default_factory=list)
    critic_used: bool = False      # LLM 批判是否实际执行(离线轨=False)

    def to_dict(self) -> dict:
        return {"math_issues": self.math_issues, "mechanism": self.mechanism,
                "alignment": self.alignment, "math_sanity": self.math_sanity,
                "verdict": self.verdict, "issues": self.issues,
                "critic_used": self.critic_used}

    @property
    def ok(self) -> bool:
        if self.math_issues:
            return False
        if self.critic_used:
            return self.verdict == "pass"
        return True    # 离线轨: 数学检查通过即放行(LLM 批判不可用, 不假装)

    def revise_hints(self) -> str:
        parts = [f"数学检查: {'; '.join(self.math_issues)}" if self.math_issues else ""]
        parts += [f"批判问题: {i}" for i in self.issues]
        return "\n".join(p for p in parts if p)


class PrincipleGate:
    """生成端原理闸门。client 为 None 或离线客户端时只跑数学检查。"""

    OFFLINE_CLIENTS = ("ScriptedClient", "MockClient")

    def __init__(self, min_alignment: int = 3, min_math_sanity: int = 3):
        self.min_alignment = min_alignment
        self.min_math_sanity = min_math_sanity

    def _is_offline(self, client) -> bool:
        return client is None or type(client).__name__ in self.OFFLINE_CLIENTS

    @staticmethod
    def _family_field_check(spec, rep: PrincipleReport) -> None:
        """家族-字段一致性确定性硬闸 (用户贴文 G6/G7, 2026-10-06)。

        G6: family=fundamental 却不引用任何基本面字段 → 确定性拒绝
            (防 `rank(-idx_max(close,250))` 冒充基本面)。
        G7: family≠fundamental 却只引用基本面字段 → 提示(不拒绝)。
        离线轨同样生效(确定性检查, 不依赖 LLM)。
        """
        family = str((getattr(spec, "params", None) or {}).get("family", "")).lower()
        used = set(_contract_expression_names(spec.expression))
        if not used:
            return
        fund = set(FUNDAMENTAL_FIELDS)
        if family == "fundamental" and not (used & fund):
            rep.math_issues.append(
                "family=fundamental 但表达式未引用任何基本面字段(实际只用: "
                f"{', '.join(sorted(used))}) —— 必须至少引用一个基本面字段"
                "(如 roe/debt_ratio/gross_margin/bps/pe_ttm/net_profit)")
        elif family and family != "fundamental" and (used & fund) and not (used & set(PRICE_FIELDS)):
            rep.issues.append(
                f"分类提示: 表达式只引用基本面字段({', '.join(sorted(used))})却标 "
                f"family={family} —— 建议改 family=fundamental")

    def check(self, spec, client=None) -> PrincipleReport:
        rep = PrincipleReport(math_issues=math_check(spec.expression))
        try:
            self._family_field_check(spec, rep)
        except Exception:  # noqa: BLE001 — 硬闸自身故障不阻断(留痕降级)
            rep.issues.append("家族-字段一致性检查不可用(降级跳过)")
        if rep.math_issues:
            rep.verdict = "revise"
            return rep
        if self._is_offline(client):
            rep.verdict = "pass_offline"
            return rep
        try:
            from .llm_adapter import _extract_json
            client.stage = 'hypothesis_critic'
            raw = client.chat(CRITIC_SYSTEM, critic_user_prompt(spec))
            d = _extract_json(raw)
            rep.mechanism = str(d.get("mechanism", ""))
            rep.alignment = int(d.get("alignment", 0))
            rep.math_sanity = int(d.get("math_sanity", 0))
            rep.issues.extend([str(i) for i in (d.get("issues") or [])][:6])
            rep.critic_used = True
            mech_ok = rep.mechanism in MECHANISM_TAXONOMY
            score_ok = (rep.alignment >= self.min_alignment
                        and rep.math_sanity >= self.min_math_sanity)
            rep.verdict = "pass" if (mech_ok and score_ok) else "revise"
            if not mech_ok:
                rep.issues.append(
                    f"机制归类 {rep.mechanism!r} 不在八类经济机制内")
        except Exception as e:  # noqa: BLE001
            if getattr(client, 'task', None):
                raise
            rep.issues.append(f"LLM 批判不可用({type(e).__name__}: {e}), 降级放行")
            rep.verdict = "pass_offline"
        return rep
