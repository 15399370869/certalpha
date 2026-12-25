"""Evidence-linked paper designs for research chat. Never reads returns or authorizes a trial."""

from __future__ import annotations

import ast
import re

from .factor_contract import DATA_SOURCES, generatable_fields
from .factor_search.canonicalize import canonicalize
from .formula_validation import ARITIES, validate_formula
from .intent_probe import chat_source, check_signal_inputs
from .knowledge_model import expression_node_inventory
from .paper_formula_review import compare_formula


PROMPT = """
[论文因子设计] 先还原论文，再独立推导，最后检查新增信息。正文七节只写基准，不列其他 DSL。
系统会按审查结果追加分层候选。禁止把扩展写成论文结论。禁止先写熟悉的因子再配故事。
1. 读原文定义、组合构建、经济机制、样本与结果。用 locate_paper_quotes 或 read_paper_section
取得同一论文的准确页码和连续引文。变量、排序（分位、筛选、权重）、机制、样本（区间、
频率、市场）分别写入 knowledge_model.claims 的 claim_text，类型 PAPER_EXPLICIT，
角色依次为 METHOD_SPECIFICATION、METHOD_SPECIFICATION、ECONOMIC_MECHANISM、DATA_SCOPE。
摘录须包含原始变量名或筛选短语。不可补造原文，找不到就标 NOT_STATED。没有可映射变量就只报缺口。
合同 expression 是最接近原文的最小基准。分开写组合形成与收益评价。适配不是复现。核对公布时点。
2. 围绕原机制分别考虑边界条件、替代解释和观测方式。先提出基准与新假设预测不同的情形，
再选最简公式。优先构造一个用原论文信号或筛选变量的机制推导，再独立考虑一个 AI 探索。
引入原文外特征只能归 AI 探索。每个扩展都要保留基准的核心信号子式，说明为什么删除新增节点会改变预测，
给出对照和否证条件。只改变样本的实验标 scope_change，沿用基准式。相同排序、倒转方向、
只换参数、嵌套排名或套经典因子不能充作独立构造。不足以构造时在 gaps 中解释，禁止凑数。
3. 在现有 contract 内写 data_source 和 paper_design（不是额外 action）。anchors 值引用上面的
claim_id。signals 的键恰好是基准 DSL 输入，值为 variables 逐字原文短语；filters 的键是筛选字段，
值为排序或样本原文片段。无筛选写 {}。why 用相对基准新增的节点键，逐个说明理由，含四则和方向。
示意结构（替换占位符，不能照抄）：
{"anchors":{"variables":"编号","sorting":"编号","mechanism":"编号","sample":"编号"},
"signals":{"字段":"原文变量短语"},"filters":{},"adaptation":"字段、时点和频率差异",
"candidates":[{"layer":"derived 或 exploration","hypothesis":"条件与预测方向",
"expression":"单个DSL","change":"机制链中改变哪一环及为何","why":{"field:字段":"必要性",
"operator:算子":"必要性","arithmetic:mul":"必要性"},"test":"同样本同成本的对照或消融",
"reject":"哪种结果推翻假设"}],"gaps":{}}
不要在理由和缺口中嵌入其他公式。基准以外最多五项。若用户只要求原式或一条，遵从数量限制，其余层用 gaps.derived 或
gaps.exploration 说明未展开的原因。未执行 NLI 时如实标 NOT_CHECKED、PENDING，不自行审批。
非论文主张的 page_number 用 null、quote_offsets 用 []，其他来源字段为空字符串。
"""

_ANCHORS = {
    "variables": ("原始变量", "METHOD_SPECIFICATION"),
    "sorting": ("排序与分组", "METHOD_SPECIFICATION"),
    "mechanism": ("经济逻辑", "ECONOMIC_MECHANISM"),
    "sample": ("样本与频率", "DATA_SCOPE"),
}
_LAYERS = {"derived": "机制推导", "exploration": "AI 探索"}
_RELATIONS = {
    "exact": "重复",
    "algebraic": "代数等价",
    "same_order": "截面等序",
    "opposite_order": "反向同源",
    "window_only": "仅改窗口",
    "parameter_only": "仅改参数",
}


def inspired_request(text, paper_design):
    """Route hypothesis generation and exploratory tests separately from paper audits."""
    if not (paper_design or re.search(r"论文|原文|文献|文章|paper\b", text, re.I)):
        return False
    if not re.search(r"启发|借鉴|灵感|探索|迁移|延伸|不(?:是|必|用|要|需要|做|求).{0,6}复现", text):
        return False
    if not re.search(r"因子|表达式|经济假设|信号|候选|回测|预筛", text):
        return False
    positive = re.sub(r"(?:不(?:是|必|用|要|需要|做|求)|无需|并非).{0,6}复现", "", text)
    return not re.search(r"复现|逐页|精读|逐字|原文引文|下载原文|下载全文", positive)


def requested(text, *, followup, has_paper, candidate, hypothesis):
    """Keep plain reviews and unrelated turns out of the paper generation path."""
    paper = re.search(r"论文|文献|原文|文章|arxiv\.org|doi\.org|paper\b|literature", text, re.I)
    if not (paper or hypothesis or (followup and has_paper)):
        return False
    clauses = re.split(r"[，。；！？\n,;]", text)
    for clause in clauses:
        if re.search(
            r"(?:不要|无需|不必|不要求|先别|禁止).{0,8}(?:生成|提出|构造|挖掘|给出|设计)", clause
        ):
            continue
        if re.search(
            r"(?:解释|评价|评估|审读|分析|为什么).{0,26}(?:提出的|生成的|因子构造|因子设计)", clause
        ):
            continue
        if re.search(
            r"(?:给出|给我|提出|生成|构造|构建|设计|提炼|转化|推导|挖掘|开发|改写|写出|还原|复现|衍生)"
            r".{0,42}(?:因子|表达式|公式|异象|假设|候选)|(?:因子|表达式).{0,8}(?:生成|构造|推导|挖掘)",
            clause,
        ):
            return True
    return candidate and not re.search(r"不要|无需|不必|不要求|先别|禁止|审读|解释|评价", text)


_CALL = re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(ARITIES) + r")\s*\(", re.I)


def contains_dsl(text, primary=""):
    """Also catch unfenced formulas embedded in prose, outside reply_expressions."""
    if primary:
        # Remove only the contracted spelling, allowing whitespace. An unrelated
        # outer call is still detectable after removal.
        text = "".join(text.split()).replace("".join(primary.split()), "")
    return bool(_CALL.search(text))


def _text(value):
    if not isinstance(value, str) or value.strip() in ("", "…", "...", "NOT_STATED", "待补充"):
        return ""
    if contains_dsl(value):
        raise ValueError("说明文字中不能夹带未经审查的公式")
    return " ".join(value.split())


def _frequencies(text):
    return {
        k
        for k, pattern in (
            ("日频", r"日频|每日收益|日度|daily"),
            ("周频", r"周频|每周收益|周度|weekly"),
            ("月频", r"月频|每月收益|月度|monthly"),
            ("季频", r"季频|季度|quarterly"),
        )
        if re.search(pattern, text, re.I)
    }


def _anchors(contract, design, knowledge, ledger):
    """Only the server's existing quote verification report can establish location."""
    anchors = design.get("anchors")
    if not isinstance(anchors, dict):
        raise ValueError("缺少原文出处 anchors")
    claims = (contract.get("knowledge_model") or {}).get("claims")
    reports = knowledge.get("claim_reports", [])
    if not isinstance(claims, list) or len(claims) != len(reports):
        raise ValueError("缺少可核对的论文主张")
    pairs = {r["claim_id"]: (c, r) for c, r in zip(claims, reports) if isinstance(c, dict)}
    if len(pairs) != len(claims):
        raise ValueError("主张编号重复或无效")
    source_urls = {s.get("url") for s in contract.get("sources", []) if isinstance(s, dict)}
    found, lines, pending = {}, [], []
    paper = None
    for key, (name, role) in _ANCHORS.items():
        cid = anchors.get(key)
        if cid == "NOT_STATED" and key != "variables":
            pending.append(name + "未定位")
            lines.append(f"- {name}未定位，不能假定与候选一致。")
            continue
        if not isinstance(cid, str) or cid not in pairs:
            raise ValueError(f"{name}缺少已登记主张编号")
        claim, report = pairs[cid]
        if (
            report["claim_type"] != "PAPER_EXPLICIT"
            or report["claim_role"] != role
            or not report.get("quote_verified")
            or not _text(claim.get("claim_text"))
        ):
            raise ValueError(f"{name}须绑定 {role} 原文主张，核对页码与精确引文")
        if (report.get("financial_nli") or {}).get("final_label") in ("TASK_DRIFT", "CONTRADICTED"):
            raise ValueError(name + "有任务偏离或反证")
        if report.get("human_review_status") == "HUMAN_REJECTED":
            raise ValueError(name + "已被人工驳回")
        if key == "sample":
            quoted, stated = _frequencies(claim["quote"]), _frequencies(claim["claim_text"])
            if quoted and stated and quoted.isdisjoint(stated):
                raise ValueError("原文频率与样本说明不一致。频率变化须单列为新假设。")
        pid = claim.get("paper_id")
        if paper is None:
            paper = next(
                (
                    s
                    for s in ledger
                    if s.get("paper_id") == pid == "pdf:" + str(s.get("pdf_sha256"))
                    and s.get("pdf_verified")
                    and s.get("url") in source_urls
                    and s.get("library_status") != "RECYCLED"
                ),
                None,
            )
        if not paper or pid != paper["paper_id"] or claim.get("pdf_sha256") != paper["pdf_sha256"]:
            raise ValueError("原文变量、方法、机制与样本须来自合同引用的同一份已校验 PDF")
        if not (report.get("ok") and report.get("human_approval_trusted")):
            pending.append(name + "待复核")
        found[key] = claim
        lines.append(f"- {name}（第 {claim['page_number']} 页）　{_text(claim['claim_text'])}")
    return found, lines, pending, paper


def _components(expr):
    return {n["node_key"] for n in expression_node_inventory(expr) if n["node_kind"] != "literal"}


_KNOWN_FIELDS = (
    (
        r"账面市值比|账市比|市净率|book[- ]to[- ]market|B/M",
        {"pb", "equity", "equity_parent", "bps", "close", "total_mv"},
    ),
    (r"流通市值", {"float_mv"}),
    (r"市值|规模|market cap|\bsize\b", {"total_mv", "float_mv"}),
    (r"净资产收益率|return on equity|\broe\b", {"roe"}),
    (r"成交额|trading amount", {"amount"}),
    (r"成交量|trading volume", {"volume"}),
)


def _mapping(design, anchors, source, base):
    signals, filters = design.get("signals"), design.get("filters")
    if (
        not isinstance(signals, dict)
        or set(signals) != set(base["fields"])
        or not isinstance(filters, dict)
    ):
        raise ValueError("signals 应与基准输入一一对应，股票池筛选另列 filters")
    missing = (set(signals) | set(filters)) - generatable_fields(source)
    if missing:
        raise ValueError(f"{source} 未挂载 " + ", ".join(sorted(missing)))
    lines = []
    for mapping, keys, title in [
        (signals, ("variables",), "信号"),
        (filters, ("sorting", "sample"), "筛选"),
    ]:
        for field, phrase in mapping.items():
            phrase = _text(phrase)
            if len(phrase) < 2 or not any(
                phrase in " ".join(anchors[k]["quote"].split()) for k in keys if k in anchors
            ):
                raise ValueError(f"{field} 缺少对应{title}原文短语")
            for pattern, allowed in _KNOWN_FIELDS:
                if re.search(pattern, phrase, re.I):
                    if field not in allowed:
                        raise ValueError(f"{field} 与原文{title}「{phrase}」的变量含义冲突")
                    break
            lines.append(f"{title}「{phrase}」→ `{field}`")
    check_signal_inputs(
        dict(
            expression=base["expression"], data_source=source, research_intent=" ".join(signals.values())
        )
    )
    return "，".join(lines)


def _retains_signal(base, expr):
    """Require the baseline characteristic, not just one shared price column."""
    root = ast.parse(base, mode="eval").body
    if isinstance(root, ast.Call) and root.func.id == "rank":
        root = root.args[0]
    key = canonicalize(ast.unparse(root))
    return any(
        canonicalize(ast.unparse(n)) == key
        for n in ast.walk(ast.parse(expr, mode="eval"))
        if type(n) is type(root)
    )


def _extension(row, base, design, source, refs, number):
    layer = row.get("layer")
    if layer not in _LAYERS:
        raise ValueError("须区分机制推导和 AI 探索")
    for key, name in [
        ("hypothesis", "预测方向"),
        ("change", "机制差异"),
        ("test", "对照检验"),
        ("reject", "反证条件"),
    ]:
        if not _text(row.get(key)):
            raise ValueError("缺少" + name)
    checked = validate_formula(row.get("expression") or "")
    expr = checked["expression"]
    comparison = compare_formula(expr, refs)
    fields = set(checked["fields"])
    missing = fields - generatable_fields(source)
    if missing:
        raise ValueError(f"{source} 未挂载 " + ", ".join(sorted(missing)))
    if not fields.intersection(base["fields"]):
        raise ValueError("偏离原机制，未保留任何核心信号字段")
    check_signal_inputs(dict(expression=expr, data_source=source, hypothesis=row["hypothesis"]))
    outside = fields - set(base["fields"]) - set(design["filters"])
    if layer == "derived" and outside:
        raise ValueError("使用原文映射外变量 " + ", ".join(sorted(outside)) + "，应归 AI 探索")
    kind = comparison["kind"]
    scope = _text(row.get("scope_change"))
    control = bool(scope and kind == "exact" and comparison["match"] == "基准")
    if kind != "distinct" and not control:
        raise ValueError("与" + comparison["match"] + "相比" + _RELATIONS[kind] + "，不计为独立构造")
    if comparison["redundancy"]:
        raise ValueError("冗余操作，" + "、".join(comparison["redundancy"]))
    if comparison["classic"] and not control:
        raise ValueError("匹配经典模板「" + comparison["classic"] + "」，可作对照，不能当新构造")
    if not _retains_signal(base["expression"], expr):
        raise ValueError("偏离原机制，虽有相同字段，却未保留基准信号子式")
    added = _components(expr) - _components(base["expression"])
    why = row.get("why", {})
    if not isinstance(why, dict):
        raise ValueError("新增节点理由 why 格式无效")
    absent = [k for k in sorted(added) if not _text(why.get(k))]
    if absent:
        raise ValueError("需逐项解释新增节点的必要性 " + ", ".join(absent))
    label = "候选" + str(number)
    body = [f"**{label}**　{_text(row['hypothesis'])}"]
    if control:
        body.append(f"条件对照，沿用基准式，不计为新公式。{scope}")
    else:
        body.append(f"`{expr}`")
        refs[label] = expr
    body.append("相对基准，" + _text(row["change"]))
    reasons = []
    for key in sorted(added):
        node = {
            "arithmetic:mul": "乘法",
            "arithmetic:div": "除法",
            "arithmetic:add": "加法",
            "arithmetic:sub": "减法",
            "direction:negative": "取负",
        }.get(key, key.split(":")[1])
        reasons.append(f"- {node}　{_text(why[key])}")
    if reasons:
        body.append("\n".join(reasons))
    body.extend(["对照检验　" + _text(row["test"]), "反证条件　" + _text(row["reject"])])
    return "\n\n".join(body)


def review_design(contract, knowledge, ledger, user_text):
    """Return displayable draft and bounded repair feedback. Invalid baselines fail closed."""
    design = contract.get("paper_design")
    if not isinstance(design, dict) or not _text(design.get("adaptation")):
        raise ValueError("补全 paper_design 与基准适配说明 adaptation")
    source = chat_source(user_text, contract.get("data_source"))
    if source not in DATA_SOURCES:
        raise ValueError("须指定单一适用数据源 data_source")
    anchors, evidence, pending, paper = _anchors(contract, design, knowledge, ledger)
    base = validate_formula(contract["expression"], required_fields=contract["observable_fields"])
    mapping = _mapping(design, anchors, source, base)
    info = compare_formula(base["expression"], {})
    if info["redundancy"]:
        raise ValueError("请简化基准，" + "、".join(info["redundancy"]))
    refs = {"基准": base["expression"]}
    issues = []
    sections = {key: [] for key in _LAYERS}
    candidates = design.get("candidates")
    if not isinstance(candidates, list) or len(candidates) > 5:
        raise ValueError("paper_design.candidates 应为最多五项的列表")
    for i, row in enumerate(candidates, 1):
        try:
            if not isinstance(row, dict):
                raise ValueError("缺少结构化候选")
            if row.get("layer") == "derived" and "mechanism" not in anchors:
                raise ValueError("原文机制未定位，无法归入机制推导")
            body = _extension(row, base, design, source, refs, i)
            sections[row["layer"]].append(body)
        except (ValueError, TypeError, SyntaxError, ArithmeticError, RecursionError) as exc:
            issues.append(f"候选{i}未列入，{str(exc)[:180]}")
    result = ["### 一、原文方法与基准映射"]
    if str(paper.get("url")).startswith(("https://", "http://")):
        result.append(f"[{paper.get('title') or '论文来源'}]({paper['url']})")
    result.append("\n".join(evidence))
    if pending:
        result.append("页码与引文定位不代表已通过语义复核。未核实的映射仅作草稿。")
    result.append(f"**本地基准**（{source}） `{base['expression']}`\n\n{mapping}")
    result.append("适配说明　" + _text(design["adaptation"]))
    if info["classic"]:
        result.append("与经典模板「" + info["classic"] + "」匹配，保留作基准，不计创新。")
    for key, header in [
        ("derived", "### 二、机制推导（待检验）"),
        ("exploration", "### 三、AI 探索（独立验证）"),
    ]:
        result.append(header)
        if not sections[key]:
            gaps = design.get("gaps")
            gap = _text(gaps.get(key)) if isinstance(gaps, dict) else ""
            if not gap and not any(isinstance(x, dict) and x.get("layer") == key for x in candidates):
                issues.append("缺少" + _LAYERS[key] + "或无法构造的具体原因")
            result.append(gap or "本层没有可交付候选。")
        result.extend(sections[key])
    result.append(
        "**静态审查**　仅比较本轮基准、候选与内置经典模板。结构差异不证明经济增量，未执行收益检验。"
    )
    result.extend(issues)
    return "\n\n".join(result), issues
