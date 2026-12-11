"""Freeze explicit single-window revision requests before model generation."""
import ast
import re

from .branch_memory import window_argument, window_edit
from .intent_probe import _number

_NUMBER = r"(?:[0-9]+|[零一二两三四五六七八九十百]+)"
_WINDOW = r"(?:窗口|回看期|回溯期|lookback)"
_ONLY = r"(?<!不)(?:只(?:能|需|需要)?|仅(?:仅|需|限)?|单独)"
_CHANGE_TO = r"(?:(?:修改|更改|改)(?:为|成|到|至)|调(?:整)?(?:为|成|至|到)|设(?:置)?为|换(?:成|为)|变(?:为|成)|扩大到|缩短到|缩至|延长到|为|至|→|->)"
_EXCLUSIVE = re.compile(_ONLY + r"(?:允许|对|想|要|把|将|做)?[^，。；\n]{0,24}?" + _WINDOW, re.I)
_KEEP = re.compile(r"(?:其他|其余|其它|其餘)(?:部分|字段|参数|内容|逻辑|条件|结构)?(?:均|都|保持|一律)?(?:不变|不动|不改)")
_FORMULA = re.compile(r"[a-zA-Z_]\w*\s*\(")


def _inline_parent(text):
    """Read one explicitly supplied DSL formula (including nested calls)."""
    quoted = re.findall(r"`([^`\n]+)`", text)
    if len(quoted) == 1 and _FORMULA.search(quoted[0]):
        return quoted[0].strip()
    found = _FORMULA.search(text)
    if found:
        depth = 1
        for i in range(found.end(), len(text)):
            depth += (text[i] == "(") - (text[i] == ")")
            if not depth:
                # A bare call may be just one leg of a compound expression.
                end = text[i+1:].lstrip()
                before = text[:found.start()].rstrip()
                if end[:1] in set("+-*/") or before[-1:] in set("+-*/"):
                    break
                return text[found.start():i+1]
    return ""


def freeze_revision(goal, parent):
    """The same full requirement is persisted and sent to the developer."""
    if len(goal) > 120_000:
        raise ValueError("修订要求超过 120,000 字符，请缩短后重试。")
    revision = {"goal":goal}
    # Recognise a window instruction within a clause, so unrelated numbers in
    # background or holding-period requirements cannot become target windows.
    clauses = re.split(r"[。；;\n，]", goal)
    directives = []
    simple_window = re.fullmatch(
        r"\s*(?:请)?(?:把|将)?(?:回看)?" + _WINDOW + r"[^，。；;\n]*" + _CHANGE_TO
        + r"\s*" + _NUMBER + r"(?:个?交易日|日|天|期)?[。！]?\s*", goal, re.I)

    for i, clause in enumerate(clauses):
        window = re.search(_WINDOW, clause, re.I)
        if not window:
            continue
        if not (_EXCLUSIVE.search(clause) or _KEEP.search(goal) or simple_window):
            continue
        if re.search(r"(?:不要|不能|不应|禁止|别)只", clause):
            continue
        tail = clause[window.end():].strip()
        if not tail and i + 1 < len(clauses) and re.match(r"从|由|" + _CHANGE_TO, clauses[i+1].strip()):
            tail = clauses[i+1].strip()
        directives.append((clause[:window.start()], tail))
    formula = _inline_parent(goal)
    direct = None
    if not directives and formula:
        # An isolated request to change an explicit formula to a day count.
        direct = re.fullmatch(r"\s*(?:请)?(?:只|仅)?(?:把|将)?\s*`?" + re.escape(formula)
                              + r"`?\s*(" + _CHANGE_TO + _NUMBER + r"(?:个?交易日|日|天))\s*[。！]?\s*", goal)
        if direct:
            directives.append(("", direct[1]))
    if not directives:
        return revision
    if len(directives) != 1:
        raise ValueError("单窗口修订需要一个明确目标。")
    prefix, directive = directives[0]
    unit = r"(?:个?交易日|日|天|期)?"
    origin = re.search(r"(?:从|由)\s*(" + _NUMBER + r")", directive)
    leading_value = re.match(r"\s*(" + _NUMBER + r")\s*" + unit + r"\s*" + _CHANGE_TO, directive)
    if not origin:
        origin = leading_value
    if not origin:
        origin = re.search(r"(" + _NUMBER + r")\s*" + unit + r"\s*$", prefix)
    targets = re.findall(_CHANGE_TO + r"\s*(" + _NUMBER + r")", directive)
    if len(targets) > 1 or (not targets and re.search(_NUMBER + "|" + _CHANGE_TO, directive)):
        raise ValueError("未能唯一确定目标窗口，请写明“只把窗口从 20 改为 40”。")
    old = _number(origin[1]) if origin else None
    new = _number(targets[0]) if targets else None
    if targets and len(re.findall(_NUMBER, directive)) > 1 + bool(leading_value or re.search(r"从|由", directive)):
        raise ValueError("目标窗口须为一个正整数。")
    if targets and not re.search(_CHANGE_TO + r"\s*" + re.escape(targets[0]) + r"(?![.\d至到或~～-])",
                                 directive):
        raise ValueError("目标窗口须为一个正整数。")
    if new is not None and new < 1:
        raise ValueError("目标窗口必须是正整数。")
    if direct or not parent:
        parent = formula or parent
    elif formula and formula != parent and formula not in parent:
        raise ValueError("消息所含公式与本轮原公式不同，请明确要修改哪一版。")
    if not parent:
        raise ValueError("单窗口修订需要原公式，请在问题中提供。")
    try:
        tree = ast.parse(parent, mode="eval")
    except SyntaxError as exc:
        raise ValueError("原公式无法解析，请用反引号标出完整原公式。") from exc
    windows = [(call.func.id, arg.value) for call in ast.walk(tree)
               if (arg := window_argument(call)) is not None]
    candidates = [(op, n) for op, n in windows if old is None or n == old]
    from .orchestrator import DSL_WINDOW_ARGS
    named = DSL_WINDOW_ARGS.keys() & set(re.findall(r"[a-zA-Z_][a-zA-Z_0-9]*", prefix))
    if named:
        candidates = [(op, n) for op, n in candidates if op in named]
    if len(candidates) != 1:
        raise ValueError("原公式中无法唯一定位待改窗口，请核对原窗口值和公式。")
    op, old = candidates[0]
    if new == old:
        raise ValueError("目标值与原窗口相同。")
    revision["window"] = {"parent":parent, "operator":op, "from":old, "to":new}
    return revision


def check_window(contract, expression):
    try:
        change = window_edit(contract["parent"], expression)
    except (SyntaxError, ValueError):
        return {"ok":False, "reason":"仅允许修改原公式的一个窗口，须保留字段、算子和其他参数。"}
    if (change["operator"], change["from"]) != (contract["operator"], contract["from"]):
        return {"ok":False, "reason":"改动位置与指定的原窗口不符。"}
    if contract["to"] is not None and change["to"] != contract["to"]:
        return {"ok":False, "reason":f"目标窗口应为 {contract['to']}，实际为 {change['to']}。"}
    return {"ok":True, "window_edit":change,
            "reason":f"{change['operator']} 的窗口由 {change['from']} 改为 {change['to']}，其余公式结构一致。"}
