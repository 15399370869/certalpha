"""本地版(2026-10-15 用户要求): 模型不限制(provider 全模型可用) + 左侧会话重命名。

脚本型测试(无 def test_*), 用 python 直跑; 判绿须 print passed/total/status。
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import workspace_server as ws  # noqa: E402

results = []


def check(name, cond):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name)


# ---- A. 模型准入限制已解除(源码级: 三处强制点全撤) ----
src = Path(ws.__file__).read_text(encoding="utf-8")
check("A1 源码无模型准入拒绝文案", "不支持的模型" not in src)
check("A2 源码无准入白名单常量引用", "ALLOWED_CHAT_MODELS" not in src)
check("A3 保留常用推荐常量(仅作下拉建议回退)", "RECOMMENDED_CHAT_MODELS" in src)
check("A4 新增重命名端点", "/api/workspace/chat-sessions/rename" in src)
check("A5 删除与分组端点齐全",
      all(p in src for p in ["/api/workspace/chat-sessions/delete",
                             "/api/workspace/chat-groups/create",
                             "/api/workspace/chat-groups/rename",
                             "/api/workspace/chat-groups/delete",
                             "/api/workspace/chat-groups/assign"]))

# ---- B/C. 管理器行为(会话文件隔离到临时目录, 不碰真实历史) ----
old_file = ws.CHAT_SESSIONS_FILE
try:
    with tempfile.TemporaryDirectory() as td:
        ws.CHAT_SESSIONS_FILE = Path(td) / "chat_sessions.json"
        cm = ws.ChatManager()
        sess = cm._session("t1")
        sid = sess["id"]

        # B. 任意模型 id 可切换(管理器层不设身份门槛; 端点层见 E2E)
        snap = cm.set_model(sid, "deepseek-v4-flash-official")
        check("B1 任意模型 id 切换成功",
              snap is not None and snap.get("override") == "deepseek-v4-flash-official")
        check("B2 未知会话切换返回 None(端点 404 语义)", cm.set_model("nope", "m") is None)

        # C. 重命名全链路
        check("C1 未知会话重命名返回 None", cm.rename("nope", "x") is None)
        cm.rename(sid, "  我的研究对话  ")
        row = next(r for r in cm.list_sessions() if r["id"] == sid)
        check("C2 会话列表带 title 且已 strip", row.get("title") == "我的研究对话")

        cm2 = ws.ChatManager()  # 模拟服务重启恢复(读同一落盘文件)
        row2 = next(r for r in cm2.list_sessions() if r["id"] == sid)
        check("C3 重启恢复 title", row2.get("title") == "我的研究对话")
        check("C4 重启恢复 model override", row2.get("override") == "deepseek-v4-flash-official")

        cm2.rename(sid, "")
        row3 = next(r for r in cm2.list_sessions() if r["id"] == sid)
        check("C5 空标题=清除自定义(回退预览)", row3.get("title") == "")

        cm2.rename(sid, "长" * 200)
        row4 = next(r for r in cm2.list_sessions() if r["id"] == sid)
        check("C6 超长标题截断 80 字", len(row4.get("title", "")) == 80)

        disk = cm2.store.read()
        drow = next(r for r in disk["sessions"] if r["id"] == sid)
        check("C7 落盘文件含 title(非仅内存)", drow.get("title") == "长" * 80)

        # D. 分组 CRUD + 归属持久化
        check("D1 创建分组", cm2.create_group("  论文精读  ").get("name") == "论文精读")
        check("D2 同名分组拒绝", not cm2.create_group("论文精读").get("ok"))
        check("D3 对话可移入分组", cm2.assign_group(sid, "论文精读").get("group") == "论文精读")
        check("D4 会话列表返回 group",
              next(r for r in cm2.list_sessions() if r["id"] == sid).get("group") == "论文精读")
        check("D5 重命名分组同步会话",
              cm2.rename_group("论文精读", "可信证据").get("ok")
              and next(r for r in cm2.list_sessions() if r["id"] == sid).get("group") == "可信证据")
        cm3 = ws.ChatManager()
        check("D6 重启恢复分组与归属",
              cm3.list_groups() == [{"name": "可信证据", "count": 1}]
              and next(r for r in cm3.list_sessions() if r["id"] == sid).get("group") == "可信证据")
        deleted_group = cm3.delete_group("可信证据")
        check("D7 删除分组保留对话并移回未分组",
              deleted_group.get("moved") == 1
              and next(r for r in cm3.list_sessions() if r["id"] == sid).get("group") == "")

        # E. 删除会话：运行中拒绝，停止后持久删除
        check("E1 未知会话删除返回 None", cm3.delete("nope") is None)
        cm3.sessions[sid]["status"] = "running"
        check("E2 运行中会话拒绝删除", cm3.delete(sid).get("ok") is False)
        cm3.sessions[sid]["status"] = "done"
        check("E3 停止后删除成功", cm3.delete(sid).get("ok") is True)
        cm4 = ws.ChatManager()
        check("E4 重启后被删会话不会恢复",
              all(r["id"] != sid for r in cm4.list_sessions()))
finally:
    ws.CHAT_SESSIONS_FILE = old_file

n_pass = sum(1 for _, ok in results if ok)
n_total = len(results)
status = "PASS" if n_pass == n_total else "FAIL"
print(f"RESULT passed={n_pass} total={n_total} status={status}")
print(json.dumps({"passed": n_pass, "total": n_total,
                  "status": "pass" if n_pass == n_total else "fail"}))
sys.exit(0 if n_pass == n_total else 1)
