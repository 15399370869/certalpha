"""V2.6/2.7. Deterministic links between observations, admissible edits and outcomes."""
from dataclasses import asdict
import math
import re
import unicodedata

from .bounded_factor_research import Policy
from .factor_repair import WINDOWS
from .search_evidence_journal import digest

VERSION = "v2.7"
GATE = Policy()
MIN_DAYS = 20
FALSIFIER = (f"相对父式与根式的五日平均净增量均须达到 {GATE.min_net_gain*10000:g} bp，"
             f"单式及合成 IC 均须为正，较两者损失均不得超过 {GATE.max_ic_loss:g}。"
             "配对不足时不作结论。")


class Rejected(ValueError):
    """Only predefined reason codes reach the journal. Never serialize raw provider errors."""


def change(parent, child, edit):
    before, after = asdict(parent), asdict(child)
    before.setdefault("mechanism", "base")
    after.setdefault("mechanism", "base")
    fields = [k for k in before if before[k] != after[k]]
    if len(fields) != 1 or fields[0] == "family":
        raise Rejected("not_single_edit")
    key = fields[0]
    old, new = before[key], after[key]
    if edit != f"{key}={new}" or parent.identity == child.identity:
        raise Rejected("edit_code_mismatch")
    direction = ("increase" if new > old else "decrease") if type(old) is int else "replace"
    return dict(field=key, before=old, after=new, direction=direction)


def check_words(text, diff):
    """Direction check for prior prose and new mechanism text. Structured fields remain authoritative."""
    if not isinstance(text, str) or not 5 <= len(text.strip()) <= 500:
        raise Rejected("invalid_mechanism")
    words = unicodedata.normalize("NFKC", text).lower()
    up = r"延长|加长|拉长|扩大|增大|调长|加大|lengthen|extend|longer|increase"
    down = r"缩短|缩小|减小|调短|减少|shorten|shorter|reduce|decrease"
    field = r"窗口|回看|周期|平滑期|均线|window|lookback"
    if diff["direction"] != "replace":
        opposite = down if diff["direction"] == "increase" else up
        # Do not interpret “减少短期噪声” in the next clause as a change to the lookback.
        if re.search(rf"(?:{opposite})[^,。;！!?]{{0,24}}?(?:{field}|\d+\s*[日天])"
                     rf"|(?:{field})(?:从|由|\s|\d|日|天|期|至|为|was|is){{0,18}}(?:{opposite})", words):
            raise Rejected("direction_conflict")


def mechanism(text, diff):
    check_words(text, diff)
    words = unicodedata.normalize("NFKC", text).lower()
    # Values, edits and metric claims are rendered from the contract, never copied from free prose.
    if (not re.search(r"[a-z\u4e00-\u9fff]", words)
            or re.search(r"\d|[<>=\n\r|]|窗口|回看期|延长|缩短|放大权重|降低权重|修改为|改为|调至|替换|"
                         r"\b(window|lookback|smooth|condition|curve|increase|decrease|shorten|lengthen)\b", words)):
        raise Rejected("mechanism_contains_instruction")
    return text.strip()


def _valid(metric):
    return (isinstance(metric, dict) and type(metric.get("days")) is int and metric["days"] >= MIN_DAYS
            and type(metric.get("mean")) in (float, int) and math.isfinite(metric["mean"])
            and abs(metric["mean"]) <= 1)


def recommendations(diagnostics, parent, menu):
    """First applicable diagnosis per edit. No random fallback on exhausted or missing evidence."""
    ranked = []
    last = diagnostics.get("last_test") or {}
    raw, net, composite = (last.get(k) for k in ("parent_ic_delta", "parent_net_delta",
                                                 "composite_parent_ic_delta"))
    if (last.get("ic_up_net_down") and all(type(x) in (int, float) and math.isfinite(x)
                                          for x in (raw, net, composite)) and raw > 0 > net):
        edits = ["condition=orthogonal", "curve=clip"] if composite < 0 else ["curve=clip", "smooth=3"]
        ranked.append((3., edits, dict(id="ic_net_divergence",
            anomaly="上轮单式 IC 改善，组合净贡献下降",
            evidence={"last_test.parent_ic_delta":raw, "last_test.parent_net_delta":net,
                      "last_test.composite_parent_ic_delta":composite},
            explanation="趋势共变可能抵消信号" if composite < 0 else "极端排序或短期噪声可能拖累净贡献")))

    def contrast(key, left, right, edits, anomaly, explanation):
        def read(path):
            x = diagnostics
            for k in path.split("."):
                if not isinstance(x, dict):
                    return None
                x = x.get(k)
            return x
        a, b = read(left), read(right)
        if not _valid(a) or not _valid(b) or a["mean"] <= b["mean"]:
            return
        ranked.append((a["mean"]-b["mean"], edits, dict(id=key, anomaly=anomaly,
                       evidence={k:dict(mean=v["mean"], days=v["days"]) for k,v in ((left,a),(right,b))},
                       explanation=explanation)))

    for group, label, low, high in (("relative_volume","相对成交量","quiet","active"),
                                    ("volatility","波动率","stable","volatile")):
        for a, b, edit, side in (("low","high",low,"低"), ("high","low",high,"高")):
            contrast(edit, f"groups.{group}.{a}", f"groups.{group}.{b}", ["condition="+edit],
                     f"{label}较{side}的组 IC 更高", f"{label}可能区分不同信号兑现环境")
    contrast("blend", "standalone", "composite", ["condition=orthogonal"],
             "合成后 IC 下降", "趋势共变可能抵消信号")
    contrast("decay", "early", "late", ["smooth=3","smooth=5","smooth=10","curve=clip"],
             "后半段 IC 下降", "短期噪声或极端排序可能削弱稳定性")
    contrast("exposure", "neutral_ic", "standalone", ["condition=neutral"],
             "中性化后 IC 提高", "行业和规模暴露可能掩盖信号")
    for h in (1, 3, 10, 20):
        sign = 1 if h > 5 else -1
        windows = sorted((f.window for k, f in menu.items() if k.startswith("window=")
                          and (f.window-parent.window)*sign > 0),
                         key=lambda w: (w not in WINDOWS, abs(w-parent.window)))
        contrast(f"horizon_{h}", f"horizons.{h}", "standalone",
                 [f"window={w}" for w in windows[:3]],
                 f"{h} 日预测 IC 高于五日", "信号记忆长度与兑现期限可能不匹配")
    result = {}
    used = 0
    for _, edits, lead in sorted(ranked, key=lambda item:-item[0]):
        before = len(result)
        for edit in edits:
            if edit in menu:
                result.setdefault(edit, lead)
        used += int(len(result) > before)
        # A concrete paired reversal takes precedence. Otherwise allow the two strongest
        # actionable observations, so the model can still discriminate between mechanisms.
        if used == 2 or (used and lead["id"] == "ic_net_divergence"):
            break
    return result


def options(arm, diagnostics, parent, menu):
    if arm in ("E", "F"):
        return recommendations(diagnostics, parent, menu)
    return {k:dict(id="control", anomaly="对照组未使用诊断", evidence={}) for k in menu}


def contract(parent, child, edit, lead, why, source, model, version=VERSION):
    diff = change(parent, child, edit)
    if model:
        mechanism(why, diff)
    falsifier = FALSIFIER
    if version in ("v2.15","v2.16","v2.17","v2.18"):
        from .research_v215 import FALSIFIER as novelty_rule
        falsifier += novelty_rule
        if version in ("v2.17","v2.18"):
            from .research_v218 import RULE
            falsifier += RULE
        if version=="v2.16":
            from .research_v216 import RULE
            falsifier += RULE
    return dict(version=version, change=diff, parent_hash=parent.identity, child_hash=child.identity,
                source=source, evidence_id=lead["id"], evidence=lead["evidence"], anomaly=lead["anomaly"],
                hypothesis=why, expected=dict(metric="paired_net_delta", direction="increase",
                                              minimum=GATE.min_net_gain, against=["root", "parent"]),
                falsifier=falsifier)


def verdict(decision):
    return dict(status={"keep":"supported", "discard":"refuted", "insufficient":"inconclusive"}[decision["status"]],
                reason=decision["reason"], parent=decision.get("parent_net_delta"),
                root=decision.get("root_net_delta"))


def verify_contract(proposal, outcome, parent, child, lead, source, model, version=VERSION):
    expected = contract(parent, child, proposal["edit"], lead, proposal["hypothesis"], source, model, version)
    if (digest(expected) != digest(proposal.get("contract")) or proposal["code"] != child.code()
            or proposal["falsifier"] != expected["falsifier"]):
        raise ValueError("inconsistent research contract")
    if outcome["status"] == "EVALUATED" and (
            child.identity != outcome["ast_hash"] or verdict(outcome["decision"]) != outcome.get("test")):
        raise ValueError("inconsistent hypothesis test")
