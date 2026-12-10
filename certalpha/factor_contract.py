# -*- coding: utf-8 -*-
"""字段与家族能力合同 — 全工程唯一事实源 (single source of truth)。

动机(用户贴文方案, 2026-10-06): 白名单/家族枚举此前复制在 5+ 个文件
(llm_adapter / principles / orchestrator / research_chat / export_jq), 已产生漂移:
"对话允许、自动生成禁止、编译器部分支持、导出器又拒绝"。
本模块把【字段分组 / 数据源能力 / 异象家族】统一定义, 其余模块一律从这里导入。

字段集为**实测事实**(2026-10-06 `_real_panel` 探测, 非推断):
- static 实挂 35 = 6价量 + 8估值 + 2预期(rating_num/rpt_cnt_3m) + 19财务
  (注: fund_loader 定义的 eps_now/eps_chg 实际未挂上 —— 东财历史行缺 EPS 预测,
   全 NaN 列不在面板中, 故不进合同)
- demo  实测与 static 完全同集(35), 非仅价量
- csmar  挂载 35 = 6价量 + 24财务原生 + 5派生比率; **无估值/预期字段**
  (csmar+pe_ttm 已实测被编译预检明确拒绝)

分层语义(贴文核心):
  DATA_SOURCE_FIELDS  = 该数据源真正挂载的字段(数据层事实)
  GENERATABLE_FIELDS  = 挂载 ∩ 编译白名单  → AI 只能生成后者
  未挂载 → 编译预检在编译期明确拒绝(orchestrator.compile_expression)
"""
from __future__ import annotations

import hashlib

# ---------------------------------------------------------------------------
# 1. 字段分组 (数据层事实)
# ---------------------------------------------------------------------------
PRICE_FIELDS: frozenset[str] = frozenset(
    {"open", "high", "low", "close", "volume", "amount"})

# fund_cache/value 估值 8 项 (static 实测非空率 0.935)
VALUE_FIELDS: frozenset[str] = frozenset(
    {"pe_ttm", "pe_static", "pb", "ps", "pcf", "peg", "total_mv", "float_mv"})

# 预期 —— 仅实挂的 2 项; eps_now/eps_chg 在 fund_loader 有定义但面板实际缺失
ESTIMATE_FIELDS: frozenset[str] = frozenset({"rating_num", "rpt_cnt_3m"})
# loader 定义全集(保留供装载器/测试参照, 不代表已挂载)
ESTIMATE_FIELDS_DEFINED: frozenset[str] = frozenset(
    {"eps_now", "eps_chg", "rating_num", "rpt_cnt_3m"})

# static 财务 19 项 = fund_loader.FINANCE_FIELDS 的 value 全集 (实测全部挂载)
STATIC_FINANCE_FIELDS: frozenset[str] = frozenset({
    "roe", "net_profit", "adj_net_profit", "revenue", "op_cost",
    "debt_ratio", "gross_margin", "net_margin", "bps", "ocf", "cfps",
    "roa", "roe_adj", "equity_multiplier", "debt_equity",
    "asset_turnover", "rev_growth", "np_growth", "ocf_to_np",
})

# csmar 财务原生 24 项 = csmar_loader.FIN_CSMAR_FIELDS 的 key 全集
CSMAR_FINANCE_FIELDS: frozenset[str] = frozenset({
    "net_profit", "revenue", "op_cost", "income_tax", "ocf", "capex",
    "total_assets", "total_liab", "equity", "equity_parent", "minority_eq",
    "goodwill", "rd_exp", "cash", "inventory", "receiv", "intangible",
    "defer_tax_ast", "short_loan", "long_loan", "contract_liab",
    "lease_liab", "right_assets", "shares",
})

# csmar 派生 5 项 (方案D 用户裁定 2026-10-06; 与 static 同名同语义方向)
CSMAR_DERIVED_FIELDS: frozenset[str] = frozenset(
    {"roe", "debt_ratio", "gross_margin", "bps", "roa"})

# ---------------------------------------------------------------------------
# 2. 数据源能力 (挂载事实)
# ---------------------------------------------------------------------------
DATA_SOURCE_FIELDS: dict[str, frozenset[str]] = {
    "static": PRICE_FIELDS | VALUE_FIELDS | ESTIMATE_FIELDS | STATIC_FINANCE_FIELDS,
    "demo":   PRICE_FIELDS | VALUE_FIELDS | ESTIMATE_FIELDS | STATIC_FINANCE_FIELDS,
    "csmar":   PRICE_FIELDS | CSMAR_FINANCE_FIELDS | CSMAR_DERIVED_FIELDS,
}

DATA_SOURCES: tuple[str, ...] = ("static", "demo", "csmar")

#: 基本面相关字段全集 (家族一致性硬闸用): 估值 + 预期 + 任何财务字段
FUNDAMENTAL_FIELDS: frozenset[str] = (
    VALUE_FIELDS | ESTIMATE_FIELDS | STATIC_FINANCE_FIELDS
    | CSMAR_FINANCE_FIELDS | CSMAR_DERIVED_FIELDS)

#: 价量字段(用于 G6/G7 反向检查: family=momentum 却只引用财务字段 → 提示)
NON_FUNDAMENTAL_CORE: frozenset[str] = PRICE_FIELDS


# ---------------------------------------------------------------------------
# 3. 异象家族 (七族 → 八族, 新增 fundamental)
# ---------------------------------------------------------------------------
FAMILIES: tuple[str, ...] = (
    "lowvol", "reversal", "momentum", "volume",
    "price_volume", "liquidity", "event", "fundamental")

FAMILY_LABELS: dict[str, str] = {
    "lowvol": "低波/波动率族",
    "reversal": "反转族",
    "momentum": "动量族",
    "volume": "缩量/量能族",
    "price_volume": "量价关系族",
    "liquidity": "流动性族",
    "event": "事件/形态族",
    "fundamental": "基本面族",
}

#: fundamental 族的子类 (贴文 P0-2)
FUNDAMENTAL_SUBFAMILIES: tuple[str, ...] = (
    "auto", "value", "quality", "growth", "earnings",
    "balance", "cashflow", "investment")

FUNDAMENTAL_SUBFAMILY_LABELS: dict[str, str] = {
    "value": "估值",
    "quality": "盈利质量",
    "growth": "成长",
    "earnings": "盈利与预期",
    "balance": "资产负债表质量",
    "cashflow": "现金流质量",
    "investment": "投资与资本开支",
}


# ---------------------------------------------------------------------------
# 4. 能力查询 (供提示词 / 闸门 / 前端 / 导出器)
# ---------------------------------------------------------------------------
def fields_for_source(data_source: str) -> frozenset[str]:
    """该数据源实际挂载的字段。未知数据源按最保守(仅价量)处理。"""
    return DATA_SOURCE_FIELDS.get(data_source, PRICE_FIELDS)


def compile_whitelist() -> frozenset[str]:
    """编译器全局白名单(挂载 ∩ 可编译的交集基础), 从 orchestrator 取唯一定义。

    延迟导入避免循环依赖(orchestrator 会 import 本模块)。
    """
    from .orchestrator import _OPERATOR_VARS  # noqa: PLC0415
    return frozenset(_OPERATOR_VARS)


def generatable_fields(data_source: str) -> frozenset[str]:
    """AI/对话可生成字段 = 数据源挂载 ∩ 编译白名单 (贴文核心语义)。"""
    return fields_for_source(data_source) & compile_whitelist()


def missing_from_compile(data_source: str) -> frozenset[str]:
    """已挂载但尚未进编译白名单的字段(如 static 的 11 个扩展财务)。

    用于如实提示"数据有但暂不可生成", 不进入生成集合。
    """
    return fields_for_source(data_source) - compile_whitelist()


def is_fundamental_family(family: str) -> bool:
    return family == "fundamental"


def fundamental_fields_for(data_source: str) -> frozenset[str]:
    """该数据源下、属于基本面族且可生成的字段(一致性硬闸判据)。"""
    return generatable_fields(data_source) & FUNDAMENTAL_FIELDS


def expression_names(expression: str) -> frozenset[str]:
    """表达式中的裸变量名(与 orchestrator._expression_names 同源语义)。"""
    from .orchestrator import _expression_names  # noqa: PLC0415
    return frozenset(_expression_names(expression))


def contract_violations(expression: str, data_source: str) -> list[str]:
    """两步预检的第1步(贴文): 无需真实面板, 按能力合同判定字段是否可生成。

    返回违规字段清单(空 = 通过)。算子名(rank/ts_mean/...)不计入字段。
    返回 ["__unparsable__"] 表达式无法解析。
    """
    from .orchestrator import _OPERATOR_FUNCS  # noqa: PLC0415
    names = set(expression_names(expression))
    if not names:
        return ["__unparsable__"]
    gen = generatable_fields(data_source)
    return sorted(names - set(_OPERATOR_FUNCS) - gen)


def capability_hash(data_source: str) -> str:
    """能力合同指纹(生成 → 回测全程校验用, 防数据源静默漂移)。"""
    payload = "|".join(sorted(generatable_fields(data_source)))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def capability_text(data_source: str) -> str:
    """给 LLM 的能力说明(数据源感知): 能用什么 / 不能用什么 / 缺什么。"""
    mounted = fields_for_source(data_source)
    gen = generatable_fields(data_source)
    absent = sorted(mounted - FUNDAMENTAL_FIELDS)  # 不用于基本面判定, 仅展示
    fund_gen = sorted(gen & FUNDAMENTAL_FIELDS)
    no_fund = sorted(FUNDAMENTAL_FIELDS - mounted)
    lines = [
        f"【数据源 {data_source} 的能力合同】",
        f"- 价量字段: {', '.join(sorted(mounted & PRICE_FIELDS))}",
        f"- 基本面可生成字段: {', '.join(fund_gen) if fund_gen else '(无)'}",
        f"- 该数据源没有(引用即被拒绝): {', '.join(no_fund) if no_fund else '(无)'}",
    ]
    held = sorted(missing_from_compile(data_source))
    if held:
        lines.append(f"- 数据已有但暂未开放生成(勿用): {', '.join(held)}")
    if absent:  # 保持变量被使用, 供排障
        lines.append(f"- 其他非基本面字段 {len(absent)} 项: 见字段清单")
    return "\n".join(lines)


def field_manifest() -> dict:
    """结构化能力清单(前端展示 / 审计 / 测试断言用)。"""
    return {
        "sources": {ds: sorted(v) for ds, v in DATA_SOURCE_FIELDS.items()},
        "generatable": {ds: sorted(generatable_fields(ds)) for ds in DATA_SOURCES},
        "held_back": {ds: sorted(missing_from_compile(ds)) for ds in DATA_SOURCES},
        "families": list(FAMILIES),
        "fundamental_subfamilies": list(FUNDAMENTAL_SUBFAMILIES),
        "capability_hash": {ds: capability_hash(ds) for ds in DATA_SOURCES},
    }
