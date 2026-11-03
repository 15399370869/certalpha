"""FactorSpec — 闭环五环节（假设→代码→回测→审查→台账）的唯一数据合同.

设计要点
--------
1. economic_rationale 必填：LLM 不许只交纯数学表达式（去过拟合的一道闸）。
2. oos.pbo 允许为 null：单因子无参数族时 PBO 无定义（范畴正确性），
   只有当 params 扫描出参数族时才允许计算 PBO。
3. source 带引用溯源：知识库 RAG 的每条假设必须能回溯到研报出处。
4. verdict 状态机: pending -> screened -> passed / rejected / needs_revision。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Optional


# ---------------------------------------------------------------------------
# 子结构
# ---------------------------------------------------------------------------

@dataclass
class Source:
    """知识库引用溯源（grounded-citations 协议）。"""

    kb_docs: list[str] = field(default_factory=list)      # e.g. ["华泰AI92", "广发25"]
    citations: list[str] = field(default_factory=list)    # 具体段落/页码/URL


@dataclass
class LabelSpec:
    """标签定义：类型 + 防泄漏参数。"""

    type: str = "next_5d_ret_rank"     # 标签种类
    horizon: int = 5                   # 预测期(bar 数)
    purge: int = 5                     # purge 条数(防训练/测试标签重叠)
    embargo: int = 1                   # embargo 条数


@dataclass
class ICMetrics:
    """因子级口径指标(仅 IC 系——禁止放组合级指标)。"""

    mean_rankic: Optional[float] = None
    icir: Optional[float] = None       # IC均值/IC标准差
    coverage: Optional[float] = None   # 截面覆盖率
    decay_halflife_days: Optional[float] = None
    turnover: Optional[float] = None


@dataclass
class OOSMetrics:
    """样本外复核结果。pbo 仅当存在参数族时非空。"""

    walk_forward_icir: Optional[float] = None
    dsr: Optional[float] = None        # Deflated Sharpe(主闸门, 多假设多重检验修正)
    pbo: Optional[float] = None        # 仅当 param_family 存在时才有定义
    param_family_size: int = 0         # 参数族大小; >1 时 pbo 才应被计算


# LLM 提案 JSON 的字段合同(A4 治理: 未知字段必须拒绝, 不得静默忽略 —
# 静默丢弃会让模型幻觉出的控制字段如 auto_trade/leverage 无声消失,
# 审计时无法区分"模型没提"和"模型提了被吞")。
LLM_PAYLOAD_ALLOWED_KEYS = frozenset({
    "hypothesis", "economic_rationale", "expression", "kb_docs",
    "params", "mechanism", "family", "factor_id", "directions",
})


def validate_llm_payload(d: dict,
                         allowed: frozenset | None = None) -> list[str]:
    """校验 LLM 返回 JSON 的字段集合。返回问题列表(空=合法)。"""
    alw = allowed or LLM_PAYLOAD_ALLOWED_KEYS
    problems: list[str] = []
    if not isinstance(d, dict):
        return [f"LLM 输出不是 JSON 对象: {type(d).__name__}"]
    unknown = sorted(set(d.keys()) - alw)
    if unknown:
        problems.append(f"未知字段被 schema 拒绝: {unknown} "
                        f"(允许: {sorted(alw)})")
    return problems


@dataclass
class FactorSpec:
    """一个因子的全生命周期记录。"""

    factor_id: str
    hypothesis: str                                    # 因子假设一句话
    economic_rationale: str                            # 经济学逻辑(必填非空)
    expression: str                                    # pandas 可执行表达式体
    operator_whitelist: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    label: LabelSpec = field(default_factory=LabelSpec)
    lookahead_checked: bool = False                    # 前视检测器通过标记
    ic: ICMetrics = field(default_factory=ICMetrics)
    oos: OOSMetrics = field(default_factory=OOSMetrics)
    verdict: str = "pending"   # pending|screened|passed|rejected|needs_revision
    reject_reason: Optional[str] = None
    created: str = field(default_factory=lambda: date.today().isoformat())
    source: Source = field(default_factory=Source)
    # 数据合同一等字段(修补: 幸存者偏差显式标注)
    # F4: 命名与 panel_loader/orchestrator 统一 —— snapshot_padded=当前成分快照
    # (幸存者偏差), point_in_time=真 PIT 成分, snapshot=历史兼容别名。
    universe_type: str = "snapshot_padded"
    data_source: str = "price_volume"  # price_volume | price_volume_lhb | fundamental_pit | ...
    # 双轨门禁引用(2026-10-17 裁定 07): 指向 hyp_registry 的冻结合同.
    # 确证入池必带; None = 未登记 → pool.try_admit fail-closed 拒绝晋升.
    # (空缺不进 validate(): 入池资格由 dual_track.promotion_gate 判, 审查关语义不变)
    hyp_id: Optional[str] = None
    contract_sha256: Optional[str] = None

    # ------------------------------------------------------------------
    def validate(self) -> list[str]:
        """提交审查前的合同校验，返回问题列表(空列表=合法)。"""
        problems: list[str] = []
        if not self.hypothesis.strip():
            problems.append("hypothesis 为空")
        if not self.economic_rationale.strip():
            problems.append("economic_rationale 为空(经济学逻辑必填)")
        if not self.expression.strip():
            problems.append("expression 为空")
        if not self.lookahead_checked:
            problems.append("lookahead_checked=False: 未过前视检测器不得进入评估")
        if 'trading_design' in self.params:
            from .trading_design import validate_design
            try:
                d = validate_design(self.params['trading_design'])
                if d['label_horizon_days'] != self.label.horizon: problems.append('label horizon differs from trading design')
            except (ValueError, TypeError, KeyError) as exc: problems.append(str(exc))
        # 范畴检查: 有 PBO 数字却没参数族 -> 范畴错误
        if self.oos.pbo is not None and self.oos.param_family_size < 2:
            problems.append(
                "oos.pbo 非 null 但 param_family_size<2: 单因子无参数族,"
                "PBO 无定义(应改用 DSR 作主闸门)"
            )
        if self.verdict not in {"pending", "screened", "passed", "rejected", "needs_revision"}:
            problems.append(f"verdict 非法: {self.verdict}")
        if self.universe_type not in {"snapshot", "snapshot_padded", "point_in_time"}:
            problems.append(f"universe_type 非法: {self.universe_type} "
                            "(须 snapshot|snapshot_padded|point_in_time)")
        return problems

    # ------------------------------------------------------------------
    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "FactorSpec":
        """反序列化并重建嵌套 dataclass(否则 oos/ic/label/source 会退化成 dict)。"""
        d = json.loads(text)
        if isinstance(d.get("source"), dict):
            d["source"] = Source(**d["source"])
        if isinstance(d.get("label"), dict):
            d["label"] = LabelSpec(**d["label"])
        if isinstance(d.get("ic"), dict):
            d["ic"] = ICMetrics(**d["ic"])
        if isinstance(d.get("oos"), dict):
            d["oos"] = OOSMetrics(**d["oos"])
        return cls(**d)


# ---------------------------------------------------------------------------
# rejection_log — 当数据管理而非指令管理(防选择偏移)
# ---------------------------------------------------------------------------

def summarize_rejections(rejection_log: list[dict], top_k: int = 5) -> dict:
    """把逐条淘汰故事压缩成统计摘要。

    ① 假设生成 Agent 只允许读到这里的输出(带时间窗口的统计),
    不允许读逐条失败叙事——防止 LLM 从淘汰史里学到"最近什么能过"
    造成的选择偏移。家族计数是描述性统计, 不是回避指令。
    """
    total = len(rejection_log)
    if total == 0:
        return {"total": 0}
    by_family: dict[str, int] = {}
    by_reason: dict[str, int] = {}
    for r in rejection_log:
        fam = str(r.get("family", "unknown"))
        rsn = str(r.get("reason_code", "unknown"))
        by_family[fam] = by_family.get(fam, 0) + 1
        by_reason[rsn] = by_reason.get(rsn, 0) + 1

    def _top(d: dict[str, int]) -> list[tuple[str, float]]:
        ranked = sorted(d.items(), key=lambda kv: -kv[1])[:top_k]
        return [(k, round(v / total, 3)) for k, v in ranked]

    return {
        "total": total,
        "family_share_top": _top(by_family),
        "reject_reason_share_top": _top(by_reason),
        # 提示语: 这是历史频率描述, 不是对未来有效性的判断
        "caveat": "历史淘汰频率≠未来有效性; 家族被高频淘汰可能只是尝试量大",
    }
