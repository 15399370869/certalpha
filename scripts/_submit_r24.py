# -*- coding: utf-8 -*-
"""R24: 跨风格复合 confirm 提交.

复合 = rank( Σ rank(新4官方过闸复合) + Σ rank(池A 7 train-only因子) )
即 11 因子两层: 内层各自 rank, 外层单层 rank (嵌套rank规范).
提交两个变体: ①跨风格等权 ②仅新4复合(量价+市值混合).
"""
import json, urllib.request, time

HOST = "http://127.0.0.1:8600"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# 新4官方过闸(来自 combine_r24 复核输出, 手工核对表达式)
new4 = [
    "ts_mean(rank(-corr(volume,close,20)) + rank(-total_mv),5)",
    "ts_mean(rank(-corr(volume,close,20)) + rank(-total_mv),60)",
    "rank(-ts_std(close/delay(close,1)-1,20)) + rank(-total_mv)",
    "ts_mean(rank(-ts_delta(close,5)/ts_std(close,5)) + rank(-total_mv),5)",
]
vs = [r for r in json.load(open("certalpha_runs/poolA_verified.json", encoding="utf-8"))
      if r.get("passed_off")]
poolA = [v["expr"] for v in vs]
print(f"新4 + 池A {len(poolA)}")

# 一律加括号包 rank: 项本身是"rank+rank"之和时不能只判 startswith
def wrap(e):
    return f"rank({e.strip()})"

cross_expr = "rank(" + " + ".join(wrap(e) for e in new4 + poolA) + ")"
new4_expr = "rank(" + " + ".join(wrap(e) for e in new4) + ")"

for name, expr, hyp in (
    ("复合跨风格_R24x池A", cross_expr,
     "4个R24新族官方过闸因子(量价背离x市值/低波x市值) + 7个池A train-only价量因子, 等权跨风格复合"),
    ("复合仅新4_R24", new4_expr,
     "R24新数据族(估值市值)官方过闸4因子等权复合: 量价背离与低波均与-市值交互"),
):
    payload = json.dumps({"kind": "confirm", "factor": {
        "expression": expr, "name": name, "hypothesis": hyp,
        "family": "combination", "data_source": "akshare",
        "universe": "zz1000"}}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"{HOST}/api/workspace/runs", data=payload,
        headers={"Content-Type": "application/json", "Origin": HOST})
    d = json.loads(opener.open(req, timeout=20).read())
    print(name, "->", d.get("runId"), f"(expr {len(expr)} chars)")
