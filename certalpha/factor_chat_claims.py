"""Validate factor-chat judgments against the exact serialized experiment packet."""
import json
import math

from .evaluation_protocol import content_hash

HYPOTHESES = {
    "reversal": "可检验短期价格偏离随后回归的假设。先核对公式方向是否把近期跌幅较大的股票排在前面。",
    "momentum": "可检验价格趋势延续的假设。观察期和持有期应在回测前固定。",
    "volatility": "可检验波动风险与后续收益的关系，并区分行业差异与行业内的选股效果。",
    "liquidity": "可检验流动性变化与后续收益的关系。成交量和成交额应分别定义。",
    "value": "可检验估值差异与后续收益的关系，并按当时可获得的财务数据构造指标。",
    "quality": "可检验盈利质量与后续收益的关系，并按财报披露时间确定信息边界。",
    "test_signal": "可按公式得分分组，检验各组后续收益是否呈预期方向排列。",
    "clarify": "请提供候选表达式和预期排序方向，以便说明它衡量的经济机制。",
}
PROMPT = """你是因子解释助手。逐条选择与问题有关的判断，只返回 {"action":"reply","items":[...]}。
历史实验判断使用 {"type":"experiment","metric":"rankic或icir","direction":"positive或negative或zero","scope":"single_run","refs":["完整实验证据id"]}。
refs 必须是材料.证据索引.历史实验中该行的 id。每条只解释一个实验，数值、股票池、样本区间和公式由程序回填。参考实验须与当前候选区分。
若要解释经济机制或新公式，使用 {"type":"hypothesis","mechanism":"机制代码","refs":[]}。缺少公式时可选 clarify。
不输出自由文本判断或数值。程序按代码渲染。机制代码及含义如下。
""" + json.dumps(HYPOTHESES, ensure_ascii=False)

POOLS = {"hs300": "沪深300", "hs300_snapshot": "沪深300静态快照", "zz1000": "中证1000", "a500": "中证A500", "all": "全市场"}
METRICS = {"rankic": "RankIC", "icir": "ICIR"}


def render(output, payload):
    if not isinstance(output, dict) or set(output) != {"action", "items"} or output["action"] != "reply":
        raise ValueError("因子解释须逐条提交结构化判断")
    items = output["items"]
    if not isinstance(items, list) or not 1 <= len(items) <= 12:
        raise ValueError("因子解释需包含一至十二条判断")

    context = json.loads(payload)["材料"]
    scope = context["实验口径"]
    turn = context["本轮操作与范围"]
    universe = scope.get("universe") or turn["universe"]
    pool = POOLS.get(universe, universe)
    rows = {}
    for n, (entry, row) in enumerate(zip(context["证据索引"]["历史实验"], context["历史实验"], strict=True), 1):
        if entry["source"] != {"kind":"experiment", "key":row["run_id"]} or entry["sha256"] != content_hash(row):
            raise ValueError("实验证据索引与冻结条目不一致")
        rows[entry["id"]] = (n, entry, row)
    lines, receipts = [], {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("因子判断格式无效")
        if item.get("type") == "hypothesis":
            mechanism = item.get("mechanism")
            if (set(item) != {"type","mechanism","refs"} or item["refs"] != [] or
                    not isinstance(mechanism, str) or mechanism not in HYPOTHESES):
                raise ValueError("研究假设只接受机制代码")
            lines.append("**研究假设**　" + HYPOTHESES[mechanism])
            continue
        if item.get("type") != "experiment" or set(item) != {"type","metric","direction","scope","refs"}:
            raise ValueError("历史判断只接受实验、指标、方向和适用范围")
        if item["scope"] != "single_run":
            raise ValueError("本轮历史判断仅支持单次实验范围")
        refs = item["refs"]
        if not isinstance(refs, list) or len(refs) != 1 or not isinstance(refs[0], str) or refs[0] not in rows:
            raise ValueError("引用的实验未进入本轮模型输入")
        n, entry, row = rows[refs[0]]
        metric = item["metric"]
        if not isinstance(metric, str) or metric not in METRICS:
            raise ValueError("历史判断引用了不支持的指标")
        if row.get("universe", universe) != universe or row.get("data_source", turn["dataSource"]) != turn["dataSource"]:
            raise ValueError("引用实验的股票池或数据源与本轮范围不一致")
        value = row.get(metric)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("引用实验缺少有限的指标值")
        expected = "positive" if value > 0 else "negative" if value < 0 else "zero"
        if item["direction"] != expected:
            raise ValueError("判断方向与引用实验的指标值不一致")
        start, end = (row.get(k) or "待补全" for k in ("metric_start", "metric_end"))
        lines.append(f"**参考实验 {n}**　{pool}，{start} 至 {end}，{METRICS[metric]} 为 {value}（{row['run_id']}）。")
        receipts[refs[0]] = {"number":n, "id":refs[0], "asOf":entry["asOf"], "sha256":entry["sha256"],
                             "scope":scope, "universe":pool, "row":row}
    return "\n\n".join(lines), list(receipts.values())
