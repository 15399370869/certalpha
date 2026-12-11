"""Pack complete factor-chat evidence into the serialized provider input."""
import json

from .evaluation_protocol import content_hash


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def evidence(kind, locator, as_of, value):
    digest = content_hash(value)
    source = {"kind": kind, "key": locator}
    metadata = {"id": kind + ":" + content_hash([locator, as_of, digest]),
                "source": source, "asOf": as_of, "sha256": digest}
    if kind == "message":
        metadata["role"] = value["role"]
        value = value["text"]
    return metadata, value



def assemble(message, previous, observations, references):
    turn = message["factorTurn"]
    explain = turn["operation"] == "explain"
    limit = 16000 if explain else 4000
    # Keep the upstream experiment order. Prefer the latest eligible chat message.
    groups = {
        "问股观察": [evidence("observation", row["ref"]["taskId"], row["ref"]["asOf"], row)
                   for row in observations],
        "历史实验": [evidence("experiment", row["run_id"], references["cutoff"], row)
                   for row in references["cases"]],
        "对话": [evidence("message", m.get("id") or content_hash([i, m["text"]]),
                        m.get("ts") or "UNKNOWN", {"role": m["role"], "text": m["text"]})
                 for i, m in reversed(list(enumerate(previous)))],
    }
    context = {"本轮操作与范围": turn, "实验分析截至": references["cutoff"],
               "实验口径": references.get("scope", {}),
               "预算筛选前条数": {k: len(rows) for k, rows in groups.items()}, **{k: [] for k in groups}}
    index = {name: [] for name in groups}
    context["证据索引"] = index  # Metadata at position i describes value i in the named section.
    payload = {"问题": message["text"], "候选表达式": turn["previousExpression"], "材料": context} if explain else context
    remaining = limit - len(encode(payload))
    if remaining < 0:
        raise ValueError("本轮问题、操作与公式已超过输入上限，请缩短后重试。")

    # Reserve 40/45/15 percent of the remaining characters. Then lend unused
    # space in section order, retaining the original order within each section.
    weights = {"问股观察": 40, "历史实验": 45, "对话": 15}
    reserved = {name: remaining * weights[name] // 100 for name in groups}
    chosen = {name: set() for name in groups}
    sizes = {name: [len(encode(meta)) + len(encode(value)) for meta, value in rows]
             for name, rows in groups.items()}
    for borrow in (False, True):
        for name in groups:
            allowance = remaining if borrow else reserved[name]
            for i, size in enumerate(sizes[name]):
                if i in chosen[name]:
                    continue
                cost = size + 2 * bool(chosen[name])  # value and index separators
                if cost <= allowance:
                    chosen[name].add(i)
                    allowance -= cost
                    remaining -= cost

    omitted = []
    for name, rows in groups.items():
        for i, (meta, value) in enumerate(rows):
            if i in chosen[name]:
                context[name].append(value)
                index[name].append(meta)
            else:
                omitted.append({**meta, "section": name, "reason": "length", "chars": sizes[name][i]})
    index["对话"].reverse()
    context["对话"].reverse()  # render selected messages in chronological order
    return encode(payload), context, omitted
