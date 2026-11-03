"""端到端驱动: AI 对话提因子 → 预筛回测 → 淘汰原因回喂 → 迭代直到跑出通过验证的因子.

用法: python scripts/_e2e_mine.py [max_rounds]
每次轮次:
  1. POST /api/workspace/chat  (带历史淘汰反馈的提示词)
  2. 从助手回复提取表达式(反引号/DSL 行)
  3. POST /api/workspace/runs  prescreen 回测(真实 HS300 快照)
  4. 轮询结果: success → 停(跑出因子); rejected/failed → 回喂原因继续
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8600"
SID = ""
HISTORY: list[str] = [
    "21日反转 rank(-ts_delta(close, 21)): 预筛拒绝 |RankIC|=0.0064 < 0.01",
    "22日动量 rank(close / delay(close, 22) - 1): 预筛拒绝 ICIR=-0.053",
    "低波 rank(-ts_std(close/delay(close,1)-1, 20)): 预筛拒绝 RankIC=-0.0043",
    "缩量企稳 rank(volume/ts_mean(volume,20)): 预筛拒绝 RankIC=0.0056 < 0.01",
]


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(
        BASE + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


def get(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return json.loads(r.read())


def extract_expression(text: str) -> str | None:
    m = re.search(r"`([^`]+)`", text)
    cands = [m.group(1).strip()] if m else []
    op_re = (r"\b(rank|ts_mean|ts_std|ts_delta|corr|slp|delay|ts_sum|ts_max|"
             r"ts_min|ts_quantile|ts_count|ema|wma|ts_rank|idx_max|idx_min|"
             r"resi|rsquare|sign)\s*\(")
    for line in text.split("\n"):
        t = re.sub(r"^[#>*\-\s`]+|`+$", "", line).strip()
        if re.search(op_re, t) and len(t) < 200 and "//" not in t:
            cands.append(t)
    for c in cands:
        if re.search(op_re, c):
            return c
    return None


def prompt() -> str:
    rejects = "\n".join(f"- {h}" for h in HISTORY[-6:])
    return (
        "你是 A 股量化研究员。基于以下已淘汰记录，提出一个**结构不同**的新日频截面因子。\n"
        "表达式规则(违反即编译失败):\n"
        "- 只能用这些函数: rank, delay, ts_mean, ts_std, ts_delta, corr(两个序列+窗口), "
        "slp, abs, ts_sum, ts_max, ts_min, ts_quantile, ts_count, ema, wma, ts_rank, "
        "idx_max, idx_min, resi, rsquare, sign\n"
        "- 变量只有 close, volume, high, low; 四则运算 + - * / 可用; 窗口用数字字面量(1..250)\n"
        "- 禁止 log/min/max 等其他函数; ts_rank=窗口内时序百分位, idx_max=距窗口内最大值天数,"
        " resi/rsquare=时间趋势回归的残差/R²\n"
        "- 只输出一个反引号包裹的表达式(如 `rank(...)`)+一句话经济机制\n"
        "已淘汰:\n" + rejects +
        "\n可参考方向(任选或自创): 量价背离 rank(-corr(close,volume,10)) / "
        "振幅 rank(-ts_mean((high-low)/close,20)) / 高收比 / 量能突变 "
        "rank(abs(ts_delta(volume,1))/ts_mean(volume,20)) / "
        "新高新近度 rank(-idx_max(close,60)) / 趋势质量 rsquare(close,20)")


def run_prescreen(expr: str, name: str) -> tuple[str, dict]:
    rec = post("/api/workspace/runs", {"kind": "prescreen", "factor": {
        "id": f"mine_{int(time.time()) % 100000}", "name": name,
        "expression": expr, "family": "mined", "hypothesis": name,
        "mechanism": "AI 驱动迭代"}})
    rid = rec["runId"]
    for _ in range(60):
        time.sleep(2)
        d = get(f"/api/workspace/runs/{rid}")
        if d["status"] not in ("queued", "running"):
            return d["status"], d
    return "timeout", {"result": {"reason": "轮询超时"}}


def main():
    global SID
    max_rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    for rnd in range(1, max_rounds + 1):
        t0 = time.time()
        snap = post("/api/workspace/chat", {"sessionId": SID, "message": prompt()})
        SID = snap["id"]
        # 轮询本轮完成(对话线程异步执行)
        for _ in range(60):
            if snap["status"] != "running":
                break
            time.sleep(2)
            snap = get(f"/api/workspace/chat/{SID}")
        reply = next((m["text"] for m in reversed(snap["messages"])
                      if m["role"] == "assistant"), "")
        expr = extract_expression(reply)
        print(f"\n== 第{rnd}轮 ==  LLM {time.time()-t0:.0f}s")
        if not expr:
            print("  未能提取表达式, 回复片段:", reply[:160].replace("\n", " "))
            HISTORY.append(f"第{rnd}轮: 回复未含可解析表达式")
            continue
        print(f"  提案: {expr}")
        status, d = run_prescreen(expr, f"AI迭代{rnd}")
        r = d.get("result") or {}
        m = r.get("metrics") or {}
        reason = r.get("reason", "")
        print(f"  预筛: {status} | RankIC={m.get('rankic')} ICIR={m.get('icir')} "
              f"| {reason[:90]}")
        if status == "success":
            print(f"\n*** 跑出因子! ***\n  表达式: {expr}\n  runId: {d['runId']}"
                  f"\n  报告: certalpha_runs/workspace/{d['runId']}/report_snapshot.md")
            return 0
        HISTORY.append(f"{expr}: {reason[:80]}")


if __name__ == "__main__":
    sys.exit(main())
