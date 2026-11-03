"""批量挖矿驱动 v2 — 目标: 找到达到严格确认阈值的"有用因子".

每轮:
  1. LLM 一次性产出 4 个结构各异的候选(JSON 数组)
  2. 并行跑 prescreen(真实 HS300 快照) + 自动符号翻转(负 IC 因子取反重测)
  3. 达标判定: |RankIC| >= 0.02 且 |ICIR| >= 0.3 (严格确认阈值)
  4. 未达标 → 全部结果回喂, 换结构再来; 接近达标(前二)做窗口扫描

用法: python scripts/_e2e_mine2.py [max_rounds] [bar_rankic] [bar_icir]
"""
from __future__ import annotations

import json
import re
import sys
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:8600"
SID = ""
OPS = r"\b(rank|ts_mean|ts_std|ts_delta|corr|slp|delay|abs)\s*\("
BAR_RANKIC, BAR_ICIR = 0.02, 0.3
FEEDBACK: list[str] = []


def post(path: str, body: dict, timeout: int = 180) -> dict:
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return json.loads(r.read())


def chat(message: str) -> str:
    global SID
    snap = post("/api/workspace/chat", {"sessionId": SID, "message": message})
    SID = snap["id"]
    for _ in range(90):
        if snap["status"] != "running":
            break
        time.sleep(2)
        snap = get(f"/api/workspace/chat/{SID}")
    return next((m["text"] for m in reversed(snap["messages"])
                 if m["role"] == "assistant"), "")


def parse_candidates(reply: str) -> list[dict]:
    m = re.search(r"\[[\s\S]*\]", reply)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for d in arr:
        if isinstance(d, dict) and d.get("expression") and d.get("name"):
            out.append({"name": str(d["name"])[:40],
                        "expression": str(d["expression"]).strip(),
                        "mechanism": str(d.get("mechanism", ""))[:30]})
    return out[:4]


def run_prescreen(expr: str, name: str) -> dict:
    rec = post("/api/workspace/runs", {"kind": "prescreen", "factor": {
        "id": f"m2_{int(time.time()*1000) % 10**9}", "name": name,
        "expression": expr, "family": "mined", "hypothesis": name,
        "mechanism": "批量挖矿"}})
    rid = rec["runId"]
    for _ in range(60):
        time.sleep(2)
        d = get(f"/api/workspace/runs/{rid}")
        if d["status"] not in ("queued", "running"):
            break
    r = d.get("result") or {}
    m = r.get("metrics") or {}
    return {"runId": rid, "status": d["status"], "expr": expr, "name": name,
            "rankic": m.get("rankic"), "icir": m.get("icir"),
            "reason": r.get("reason", "")[:70]}


def flip(expr: str) -> str:
    return f"rank(-1 * ({expr[5:-1]}))" if expr.startswith("rank(") else f"rank(-1 * ({expr}))"


def sweep_windows(expr: str) -> list[str]:
    """对表达式中的首个窗口字面量做扫描(20→10/40/60)。"""
    wins = re.findall(r",\s*(\d+)\)", expr)
    out = []
    if wins:
        w = wins[0]
        for alt in (10, 40, 60):
            if alt != int(w):
                out.append(expr.replace(f", {w})", f", {alt})", 1))
    return out


def evaluate_batch(cands: list[dict]) -> list[dict]:
    results, threads = [], []
    lock = threading.Lock()

    def work(c):
        try:
            r = run_prescreen(c["expression"], c["name"])
            with lock:
                results.append(r)
        except Exception as e:  # noqa: BLE001
            with lock:
                results.append({"status": "error", "expr": c["expression"],
                                "name": c["name"], "reason": str(e)[:60],
                                "rankic": None, "icir": None, "runId": ""})

    for c in cands:
        t = threading.Thread(target=work, args=(c,))
        t.start()
        threads.append(t)
    for t in threads:
        t.join(timeout=180)
    return results


def strict_pass(r: dict) -> bool:
    try:
        return (abs(float(r["rankic"])) >= BAR_RANKIC
                and abs(float(r["icir"])) >= BAR_ICIR)
    except (TypeError, ValueError):
        return False


def main():
    global SID, BAR_RANKIC, BAR_ICIR
    max_rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    prompt_head = (
        "你是 A 股量化研究员。输出 4 个结构各异的日频截面因子候选, 只输出 JSON 数组:\n"
        '[{"name":"中文名","expression":"rank(...)","mechanism":"七类机制之一"}]\n'
        "表达式规则: 函数仅限 rank/delay/ts_mean/ts_std/ts_delta/corr(两序列+窗口)/slp/abs; "
        "变量仅 close/volume/high/low; 窗口数字字面量 1..250; 禁止其他函数。\n"
        "要求: 覆盖不同机制(低波/量价/流动性/反转/隔夜/振幅), 结构必须互不相同。")

    for rnd in range(1, max_rounds + 1):
        t0 = time.time()
        fb = ("\n已测记录(避免重复, 吸取教训):\n"
              + "\n".join(f"- {h}" for h in FEEDBACK[-8:])) if FEEDBACK else ""
        reply = chat(prompt_head + fb)
        cands = parse_candidates(reply)
        print(f"\n== 第{rnd}轮 ==  LLM {time.time()-t0:.0f}s, 候选 {len(cands)} 个")
        if not cands:
            print("  解析失败, 回复片段:", reply[:150].replace("\n", " "))
            FEEDBACK.append("上轮回复不是合法 JSON 数组, 严格按格式输出")
            continue

        # 并行评估 + 负 IC 自动翻转复测
        results = evaluate_batch(cands)
        for r in results:
            tag = "✅" if strict_pass(r) else ("⚠️" if r["status"] == "success" else "·")
            print(f"  {tag} {r['name']}: {r['expr'][:58]}")
            print(f"     RankIC={r['rankic']} ICIR={r['icir']} | {r['status']} | {r['reason']}")
            if (r["rankic"] is not None and float(r["rankic"]) < 0
                    and abs(float(r["rankic"])) >= BAR_RANKIC):
                flipped = flip(r["expr"])
                print(f"  ↻ 负IC取反复测: {flipped[:60]}")
                results.append(run_prescreen(flipped, r["name"] + "(取反)"))

        hit = next((r for r in results if strict_pass(r)), None)
        if hit:
            print(f"\n*** 找到有用因子(达严格阈值) ***\n  {hit['expr']}\n"
                  f"  RankIC={hit['rankic']} ICIR={hit['icir']} runId={hit['runId']}")
            return 0
        near = sorted((r for r in results if r["rankic"] is not None),
                      key=lambda r: -abs(float(r["icir"]) if r["icir"] else 0))
        for r in near[:2]:
            FEEDBACK.append(f"{r['expr']}: RankIC={r['rankic']}, ICIR={r['icir']} — 结构接近, "
                            "试改窗口/换稳定序列")
        for r in results:
            if r["status"] == "failed":
                FEEDBACK.append(f"{r['expr']}: 编译失败 — 只能用白名单算子")
            elif r["status"] == "rejected":
                FEEDBACK.append(f"{r['expr']}: {r['reason'][:50]}")
    print("\n未达严格阈值 — 可加大轮次或放宽 ICIR 阈值重跑")
    return 1


if __name__ == "__main__":
    sys.exit(main())
