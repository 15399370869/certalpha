"""Post-hoc wrapper-only sensitivity analysis on sealed calls. No model requests."""
import json
from pathlib import Path
import re

from .rag_trial import TASKS, ROOT, fingerprint, save, rc
from .rag_trial_report import inspect, read_calls, evaluate, summary, report, unique_fields


def unwrap(raw):
    m = re.fullmatch(r"\s*\x60{3}json[ \t]*\r?\n(.*?)\r?\n\x60{3}\s*", raw,re.S)
    return m[1] if m and chr(96)*3 not in m[1] else raw


def replay(root):
    plan, baseline = read_calls(root)
    primary = rc.read(root/"results.json")
    if (primary["plan"]!=fingerprint(plan) or primary["seal"]!=rc.digest(root/"calls_seal.json")
            or primary["attempts"]!=baseline):
        raise ValueError("仅用于本轮纯 JSON 阶段全部失败的开发记录")
    rows = []
    for slot in plan["slots"]:
        call = rc.read(root/"calls"/(slot["id"]+".json"))
        raw = call["response"]
        stripped = unwrap(raw)
        row = inspect(slot,dict(call,response=stripped))
        row["unwrapped"] = stripped != raw
        if row["stage"]=="formula":
            obj=json.loads(stripped,object_pairs_hook=unique_fields)
            terms=obj.get("terms")
            row["reason"]="项数不合规" if isinstance(terms,list) and not 1<=len(terms)<=2 else "结构、特征、窗口或方向不合规"
        rows.append(row)
    return plan, rows


def main():
    plan, rows = replay(ROOT)
    details,pairs,distances,files = evaluate(rows)
    data = dict(posthoc=True,primary_sha256=rc.digest(ROOT/"results.json"),
        plan=fingerprint(plan),seal=rc.digest(ROOT/"calls_seal.json"),
        summary=summary(rows,distances,plan["distance"]),attempts=rows,
        identical=rc.read(ROOT/"results.json")["identical"],formulas=details,pairs=pairs,
        style_hashes=files,code={k:rc.digest(Path(__file__).with_name(k+".py")) for k in (
            "rag_trial_report","rag_trial_diagnostic","comparison_diversity","comparison_style_horizon",
            "style_exposures","neutralize","industry_pit")})
    lines = ["# 事后诊断 · 只剥除完整 JSON 代码围栏","",
             "**原方案的三组可回测数均为零。** 下表只定位格式与内容问题，不替代预先登记的结果。",
             "12 个原始响应按同一规则处理，不修改字段、类型、符号、项数和窗口，不重试或补抽。","",
             *report(data).splitlines()[2:],"","## 逐次诊断","",
             "|编号|阶段或问题|引用编号|越界编号|结构方向|","|---|---|---|---|---|"]
    for r in rows:
        direction = {True:"一致",False:"不一致或缺项",None:"无法核验"}[r["direction_ok"]]
        stage = r.get("reason","可回测" if r["formula"] else r["stage"])
        lines.append(f"|{r['id']}|{stage}|{r['refs']}|{r['invalid_refs']}|{direction}|")
    save(ROOT/"diagnostic.json",data)
    with (ROOT/"diagnostic.md").open("x",encoding="utf8") as f:
        f.write("\n".join(lines)+"\n")
    print("\n".join(lines[5:12]))


if __name__ == "__main__":
    main()
