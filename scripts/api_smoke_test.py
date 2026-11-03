# -*- coding: utf-8 -*-
"""全端点扫描 — 模拟前端每个按钮的 API 调用, 验证可用性。

对应 webapp-ui 页面按钮:
  导航: chat/lab/runs/history/rag 五页数据源
  对话页: chatSend/chatSnapshot/chatSessions/chatModels/chatSetModel
  实验室: factors/startRun(prescreen)/pending/confirmPending
  回测进程: run(runId) 轮询
  历史: history/report/favorites
  RAG: ragArticles/ragArticle/ragPdf/ragSummarize/ragCrawl/分组 CRUD/收藏
  设置: llmSettings/providers/providerActivate/llmTest/strategies/exportJq/genCode
"""
import json
import sys
import time
import urllib.request
import urllib.parse
import urllib.error

BASE = "http://127.0.0.1:8611"
PASS = FAIL = 0
RESULTS = []


def call(method, path, body=None, timeout=60, expect_json=True):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            if expect_json:
                return r.status, json.loads(raw.decode("utf-8"))
            return r.status, raw
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode("utf-8"))
        except Exception:
            return e.code, {"error": str(e)}
    except Exception as e:
        return -1, {"error": f"{type(e).__name__}: {e}"}


def check(name, method, path, body=None, ok_codes=(200,), validate=None, timeout=60):
    global PASS, FAIL
    code, data = call(method, path, body, timeout=timeout)
    ok = code in ok_codes and (validate(data) if validate else True)
    if ok:
        PASS += 1
    else:
        FAIL += 1
    detail = ""
    if isinstance(data, dict):
        keys = list(data.keys())[:4]
        detail = f" keys={keys}"
        if data.get("error"):
            detail += f" err={str(data['error'])[:60]}"
    print(f"  [{'OK' if ok else 'FAIL'}] {method} {path} → {code}{detail}")
    RESULTS.append((name, ok))
    return data


print("=" * 60)
print("A. 全局/导航数据源")
print("=" * 60)
check("overview", "GET", "/api/workspace/overview",
      validate=lambda d: "tests" in d and "modules" in d)
check("factors(实验室候选)", "GET", "/api/workspace/factors",
      validate=lambda d: "rows" in d)
check("history(历史列表)", "GET", "/api/workspace/history",
      validate=lambda d: "rows" in d)
check("pending(待确认队列)", "GET", "/api/workspace/pending",
      validate=lambda d: "rows" in d)
check("favorites(收藏)", "GET", "/api/workspace/favorites",
      validate=lambda d: "favorites" in d)
check("trial-summary(试验台账)", "GET", "/api/workspace/trial-summary")

print()
print("=" * 60)
print("B. LLM 设置页(模型配置按钮)")
print("=" * 60)
check("llm-settings", "GET", "/api/workspace/llm-settings",
      validate=lambda d: d.get("model") == "glm-5.3-flash" and d.get("has_key"))
check("providers(列表)", "GET", "/api/workspace/providers",
      validate=lambda d: "providers" in d)
check("chat-models", "GET", "/api/workspace/chat-models")
check("chat-sessions", "GET", "/api/workspace/chat-sessions")
data = check("llm-test(测试连接按钮)", "POST", "/api/workspace/llm-test", {},
             validate=lambda d: d.get("ok") is True)

print()
print("=" * 60)
print("C. AI 对话页(发送按钮)")
print("=" * 60)
data = check("chatSend(提因子)", "POST", "/api/workspace/chat",
             {"sessionId": "ignored",
              "message": "提出一个A股截面因子假设, 用白名单算子表达式"},
             timeout=240, validate=lambda d: d.get("id"))
# 服务端生成会话 id; 轮询到 done
cid = (data or {}).get("id", "")
if cid:
    for _ in range(30):
        code, snap = call("GET", f"/api/workspace/chat/{cid}")
        if (snap or {}).get("status") == "done":
            msgs = snap.get("messages") or []
            print(f"      done | 回复 {len(msgs[-1]['text']) if msgs else 0} 字")
            break
        time.sleep(4)
    check("chatSnapshot(会话回放)", "GET", f"/api/workspace/chat/{cid}",
          validate=lambda d: d.get("status") == "done")
    check("chatSetModel(切模型)", "POST", "/api/workspace/chat/model",
          {"sessionId": cid, "model": "glm-5.3-flash"},
          validate=lambda d: d.get("status") in ("done", "running"))

print()
print("=" * 60)
print("D. 因子实验室(运行回测按钮)")
print("=" * 60)
factor = {"id": "api_test_mom", "name": "API测试动量", "family": "momentum",
          "expression": "rank(close / delay(close, 21) - 1)",
          "economic_rationale": "价格动量延续", "mechanism": "21日涨幅排序",
          "citationStatus": "", "state": "", "kbDocs": []}
data = check("startRun prescreen(回测)", "POST", "/api/workspace/runs",
             {"kind": "prescreen", "factor": factor},
             validate=lambda d: d.get("runId"))
run_id = (data or {}).get("runId", "")
# 轮询到终态
if run_id:
    for _ in range(40):
        code, rec = call("GET", f"/api/workspace/runs/{run_id}")
        st = (rec or {}).get("status", "")
        if st in ("success", "rejected", "needs_revision", "duplicate", "failed"):
            print(f"      run 终态: {st} | metrics: {json.dumps((rec.get('result') or {}).get('metrics', {}), ensure_ascii=False)[:150]}")
            break
        time.sleep(3)
    check("run(终态查询)", "GET", f"/api/workspace/runs/{run_id}",
          validate=lambda d: d.get("status") in ("success", "rejected", "needs_revision", "duplicate", "failed"))
    check("report(报告快照)", "GET", f"/api/workspace/runs/{run_id}/report",
          ok_codes=(200, 404))

print()
print("=" * 60)
print("E. 策略导出(聚宽按钮)")
print("=" * 60)
check("strategies(列表)", "GET", "/api/workspace/strategies")
check("gen-code(生成回测代码)", "POST", "/api/workspace/gen-code",
      {"expression": "rank(close / delay(close, 21) - 1)", "name": "api_test",
       "hypothesis": "动量"}, timeout=120,
      validate=lambda d: d.get("ok") or d.get("error"))
check("export-jq(导出聚宽)", "POST", "/api/workspace/export-jq", {}, timeout=120)

print()
print("=" * 60)
print("F. RAG 文章库(全部按钮)")
print("=" * 60)
data = check("ragArticles(列表)", "GET", "/api/workspace/rag/articles",
             validate=lambda d: len(d.get("articles", [])) > 50)
arts = (data or {}).get("articles", [])
pdf_arts = [a for a in arts if a.get("pdf")]
print(f"      文章 {len(arts)} 篇, 带PDF {len(pdf_arts)} 篇")
if arts:
    doc0 = arts[0]["doc"]
    check("ragArticle(详情)", "GET", f"/api/workspace/rag/article/{urllib.parse.quote(doc0)}",
          validate=lambda d: len(d.get("text", "")) > 100)
if pdf_arts:
    pdf0 = pdf_arts[0]["pdf"]
    code, raw = call("GET", f"/api/workspace/rag/pdf/{urllib.parse.quote(pdf0)}", expect_json=False)
    ok = code == 200 and raw[:5] == b"%PDF-"
    print(f"  [{'OK' if ok else 'FAIL'}] ragPdf(原件渲染) → {code} {len(raw)} bytes magic={raw[:5]}")
    if ok: PASS += 1
    else: FAIL += 1
check("ragGroupCreate(新建组)", "POST", "/api/workspace/rag/group/create",
      {"name": f"API测试组_{int(time.time())%10000}"}, ok_codes=(200, 400))
data = check("ragGroups(读组)", "GET", "/api/workspace/rag/articles",
             validate=lambda d: "groups" in d)
gs = (data or {}).get("groups", {}).get("groups", [])
if gs:
    g0 = gs[0]
    check("ragGroupRename(重命名)", "POST", "/api/workspace/rag/group/rename",
          {"name": g0, "new_name": g0 + "_r"}, ok_codes=(200, 400))
    # rename 成功后组名变为 g0+"_r"; 失败(如已改过)则用原名
    target = g0 + "_r" if any(x == g0 + "_r" for x in (data or {}).get("groups", {}).get("groups", [])) else g0
    check("ragGroupAssign(移动)", "POST", "/api/workspace/rag/group/assign",
          {"doc": arts[0]["doc"], "group": target}, ok_codes=(200, 400))
    check("ragGroupDelete(删除)", "POST", "/api/workspace/rag/group/delete",
          {"name": target}, ok_codes=(200, 400))
check("ragFavorite(收藏切换)", "POST", "/api/workspace/favorites/toggle",
      {"kind": "article", "key": arts[0]["doc"]},
      validate=lambda d: d.get("ok"))
# 收藏切回
call("POST", "/api/workspace/favorites/toggle", {"kind": "article", "key": arts[0]["doc"]})

print()
print("=" * 60)
print(f"总计: {PASS} OK / {FAIL} FAIL")
print("=" * 60)
sys.exit(1 if FAIL else 0)
