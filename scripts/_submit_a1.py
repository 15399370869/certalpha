# -*- coding: utf-8 -*-
"""A1: 复合因子 confirm 全链终审 (池A = train-only 无泄漏 7 因子).

两个版本: ①等权复合 rank(Σrank(fi)) ②ICIR加权(训练段ICIR, 只用≤2022)。
复合表达式 = 外层 rank 包内层各因子(各自已是 rank(...)), 单层外层 rank 规范。
"""
import json, urllib.request, time

HOST = "http://127.0.0.1:8600"
vs = [r for r in json.load(open("certalpha_runs/poolA_verified.json", encoding="utf-8"))
      if r.get("passed_off")]
print(f"池A 官方通过 {len(vs)} 因子")

# 等权复合
eq_expr = "rank(" + " + ".join(vs[i]["expr"] for i in range(len(vs))) + ")"
# ICIR 加权(训练段权重, 系数保留3位)
wsum = sum(r["icir_off"] for r in vs)
icir_expr = "rank(" + " + ".join(
    f"{r['icir_off']/wsum:.3f} * ({r['expr']})" for r in vs) + ")"

for name, expr, hyp in (
    ("复合等权_池A无泄漏", eq_expr,
     "7个train-only过闸因子等权复合: 分散化提升ICIR, 池选择无全样本泄漏"),
    ("复合ICIR加权_池A无泄漏", icir_expr,
     "7个train-only过闸因子按训练段ICIR加权(权重仅用≤2022信息)"),
):
    payload = json.dumps({"kind": "confirm", "factor": {
        "expression": expr, "name": name, "hypothesis": hyp,
        "family": "combination", "data_source": "akshare",
        "universe": "zz1000"}}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"{HOST}/api/workspace/runs", data=payload,
        headers={"Content-Type": "application/json", "Origin": HOST})
    d = json.loads(urllib.request.urlopen(req, timeout=20).read())
    print(name, "->", d.get("runId"), f"(expr {len(expr)} chars)")
