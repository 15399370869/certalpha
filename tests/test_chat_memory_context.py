"""长期对话记忆与上下文装配的回归测试。

覆盖: 消息ID稳定/旧会话补齐、超预算摘要、摘要失败降级、PIT 隔离、
记忆范围与替代、删除级联。
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import workspace_server as ws
from certalpha import chat_context
from certalpha.chat_memory import MemoryStore, SummaryStore

SECTIONS = "\n".join(
    [f"## {h}\n内容-{h}" for h in chat_context.SUMMARY_HEADINGS])


class FakeClient:
    def __init__(self, reply="", error=None, response_format=None):
        self.reply = reply
        self.error = error
        self.calls = []
        self.current_model = "fake-model"
        self.response_format = response_format
        self.formats_seen = []

    def chat(self, system, user):
        self.calls.append((system, user))
        self.formats_seen.append(self.response_format)
        if self.error is not None:
            raise self.error
        return self.reply


class ChatMemoryBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = ws.CHAT_SESSIONS_FILE
        ws.CHAT_SESSIONS_FILE = Path(self.tmp.name) / "sessions.json"
        self.cm = ws.ChatManager()
        self.sess = self.cm._session("s-memory")

    def tearDown(self):
        ws.CHAT_SESSIONS_FILE = self.old
        self.tmp.cleanup()

    def fill(self, count, chars=60):
        for i in range(count):
            role = "user" if i % 2 == 0 else "assistant"
            self.cm._append_message(
                self.sess, {"role": role, "text": f"消息{i} " + "测" * chars,
                            "ts": f"2026-11-01 10:00:{i:02d}"})


class MessageIdTests(ChatMemoryBase):
    def test_ids_assigned_once_and_stable_across_reload(self):
        self.fill(3)
        ids = [m["id"] for m in self.sess["messages"]]
        self.assertEqual(len(set(ids)), 3)
        for mid in ids:
            self.assertRegex(mid, r"^m_[0-9a-f]{12}$")
        self.cm._persist_locked()
        reloaded = ws.ChatManager()
        again = [m["id"] for m in reloaded.sessions["s-memory"]["messages"]]
        self.assertEqual(ids, again)

    def test_legacy_rows_without_ids_are_backfilled(self):
        legacy = {"schema_version": 2, "sessions": [{
            "id": "legacy", "status": "done", "messages": [
                {"role": "user", "text": "旧问题", "ts": "2026-10-01 09:00:00"},
                {"role": "assistant", "text": "旧回答", "ts": "2026-10-01 09:01:00"}]}]}
        # Use a fresh legacy-only workspace, without the fixture's SQLite store.
        ws.CHAT_SESSIONS_FILE = Path(self.tmp.name) / 'legacy.json'
        Path(ws.CHAT_SESSIONS_FILE).write_text(
            json.dumps(legacy, ensure_ascii=False), encoding="utf-8")
        cm = ws.ChatManager()
        rows = cm.sessions["legacy"]["messages"]
        self.assertTrue(all(m.get("id") for m in rows))
        self.assertNotEqual(rows[0]["id"], rows[1]["id"])
        # 重新加载不应改写已经保存的ID
        cm._persist_locked()
        again = ws.ChatManager().sessions["legacy"]["messages"]
        self.assertEqual([m["id"] for m in rows], [m["id"] for m in again])

    def test_tool_receipts_are_persisted_with_reply(self):
        ev = {"type": "tool", "action": "search_papers", "ok": True,
              "eid": "ev_1234567890", "dur_ms": 12, "preview": "3 条结果"}
        sess = self.sess
        with self.cm.lock:
            self.cm._append_message(sess, {"role": "assistant", "text": "结果如上",
                                           "ts": "2026-11-01 10:02:00"},
                                    refs=ws._receipts([ev]))
        self.cm._persist_locked()
        row = ws.ChatManager().sessions["s-memory"]["messages"][-1]
        self.assertEqual(row["refs"][0]["action"], "search_papers")
        self.assertEqual(row["refs"][0]["eid"], "ev_1234567890")


class ContextAssemblyTests(ChatMemoryBase):
    def test_full_history_when_under_budget(self):
        self.fill(2, chars=10)
        history = self.cm._prepare_context(self.sess, self.sess["messages"], "继续", None)
        self.assertEqual([h["role"] for h in history], ["user", "assistant"])
        self.assertEqual(self.sess["context_usage"]["mode"], "full")

    def test_over_budget_uses_structured_summary_and_keeps_recent_raw(self):
        self.fill(8, chars=80)
        before = len(self.sess["messages"])
        older_id = self.sess["messages"][0]["id"]
        reply = SECTIONS + f"\n来源: {older_id}"
        client = FakeClient(reply)
        with patch.dict(os.environ, {"CERTALPHA_CHAT_HISTORY_MAX_TOKENS": "120"}):
            history = self.cm._prepare_context(
                self.sess, self.sess["messages"], "继续分析", client)
            usage = self.sess["context_usage"]
        self.assertEqual(len(client.calls), 1)
        self.assertIn(older_id, client.calls[0][1])
        self.assertIn("较早对话摘要", history[0]["content"])
        self.assertTrue(any(m["role"] == "user" for m in history[1:]))
        self.assertEqual(usage["mode"], "summarized")
        self.assertEqual(usage["summary_version"], 1)
        # 最近原文保留, 且原始记录不被改动
        self.assertIn("消息7", history[-1]["content"])
        self.assertEqual(len(self.sess["messages"]), before)
        saved = self.cm.summaries.latest("s-memory")
        self.assertEqual(saved["version"], 1)
        self.assertIn(older_id, saved["covered_ids"])

    def test_summary_failure_degrades_with_explicit_notice(self):
        self.fill(8, chars=80)
        client = FakeClient(error=RuntimeError("model down"))
        with patch.dict(os.environ, {"CERTALPHA_CHAT_HISTORY_MAX_TOKENS": "120"}):
            history = self.cm._prepare_context(
                self.sess, self.sess["messages"], "继续", client)
            usage = self.sess["context_usage"]
        self.assertEqual(usage["mode"], "degraded")
        self.assertIn("摘要生成失败", usage["error"])
        self.assertIn("上下文提示", history[0]["content"])
        self.assertIn("未随本轮发送", history[0]["content"])
        self.assertIn("不要凭摘要或记忆补造", history[0]["content"])
        self.assertIsNone(self.cm.summaries.latest("s-memory"))

    def test_malformed_summary_is_rejected(self):
        self.fill(8, chars=80)
        client = FakeClient("## 任务目标\n随便说说")
        with patch.dict(os.environ, {"CERTALPHA_CHAT_HISTORY_MAX_TOKENS": "120"}):
            self.cm._prepare_context(self.sess, self.sess["messages"], "继续", client)
        self.assertEqual(self.sess["context_usage"]["mode"], "degraded")
        self.assertIn("格式不合格", self.sess["context_usage"]["error"])

    def test_summary_call_disables_json_mode_and_restores_it(self):
        self.fill(8, chars=80)
        client = FakeClient(SECTIONS, response_format={"type": "json_object"})
        with patch.dict(os.environ, {"CERTALPHA_CHAT_HISTORY_MAX_TOKENS": "120"}):
            self.cm._prepare_context(self.sess, self.sess["messages"], "继续", client)
        self.assertEqual(client.formats_seen, [None])
        self.assertEqual(client.response_format, {"type": "json_object"})

    def test_pit_path_has_no_memory_or_summary(self):
        self.cm.memory.add("回答优先中文", kind="preference", scope="global")
        self.fill(8, chars=80)
        self.sess["pit_as_of"] = "2022-06-30"
        client = FakeClient(SECTIONS)
        history = self.cm._prepare_context(self.sess, self.sess["messages"], "当时能知道什么", client)
        self.assertEqual(self.sess["context_usage"]["mode"], "pit")
        self.assertFalse(any(h["role"] == "system" for h in history))
        self.assertEqual(client.calls, [])   # 不得为 PIT 触发摘要调用
        self.assertIn("不注入普通记忆", self.sess["context_usage"]["note"])

    def test_recall_request_pulls_matching_original_text(self):
        msgs = [
            {"id": "m_aaaaaaaaaaaa", "role": "user", "text": "实验组参数 区间2019-2023 股票池中证800",
             "ts": "2026-10-01 09:00:00"},
            {"id": "m_bbbbbbbbbbbb", "role": "assistant", "text": "收到", "ts": "2026-10-01 09:01:00"},
        ]
        for i in range(8):
            msgs.append({"id": f"m_cccccccccc{i:02d}", "role": "user",
                         "text": "后续讨论 " + "摘要" * 40, "ts": f"2026-10-02 10:0{i}:00"})
        found = chat_context.retrieve_older(msgs, "把实验组参数原文找出来", 300)
        self.assertEqual(found["excerpts"][0]["id"], "m_aaaaaaaaaaaa")


class MemoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self.tmp.name) / "mem.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_scope_isolation_and_preference_default(self):
        self.store.add("回答优先中文", kind="preference", scope="global")
        self.store.add("A 会话约定: 用历史成分股", kind="agreement", scope="session:a")
        self.store.add("B 会话约定: 交易成本待定", kind="agreement", scope="session:b")
        a = [i["text"] for i in self.store.relevant("a", "历史成分股")]
        self.assertTrue(any("回答优先中文" in t for t in a))
        self.assertTrue(any("历史成分股" in t for t in a))
        self.assertFalse(any("交易成本待定" in t for t in a))

    def test_global_preference_stays_visible_across_sessions(self):
        self.store.add("回答优先中文", kind="preference", scope="global",
                       source={"session_id": "other-session"})
        self.assertTrue(any(i["text"] == "回答优先中文"
                            for i in self.store.relevant("a", "继续")))
        rows = self.store.list(session_id="a")
        self.assertTrue(any(i["text"] == "回答优先中文" for i in rows))

    def test_supersede_keeps_history_but_stops_injection(self):
        old = self.store.add("用全市场股票池", kind="agreement", scope="session:a")
        new = self.store.add("改用中证800股票池", kind="agreement", scope="session:a")
        self.assertTrue(self.store.supersede(old["id"], new["id"]))
        active = [i["text"] for i in self.store.relevant("a", "股票池")]
        self.assertNotIn("用全市场股票池", active)
        self.assertIn("改用中证800股票池", active)
        rows = self.store.list(session_id="a", include_inactive=True)
        self.assertEqual(next(i for i in rows if i["id"] == old["id"])["status"], "superseded")

    def test_sensitive_content_rejected(self):
        with self.assertRaises(ValueError):
            self.store.add("api_key: sk-abcdefghijklmnop", kind="preference")
        self.assertEqual(self.store.list(include_inactive=True), [])

    def test_delete_by_session_and_missing_source(self):
        item = self.store.add("A 约定", kind="agreement", scope="session:a",
                              source={"session_id": "a", "message_ids": ["m_1"]})
        self.assertEqual(self.store.forget_session("a"), [item["id"]])
        self.assertEqual(self.store.list(include_inactive=True), [])
        item2 = self.store.add("B 约定", kind="agreement", scope="session:b",
                               source={"session_id": "b", "message_ids": ["m_2"]})
        self.assertEqual(self.store.mark_sources_missing(["m_2"]), [item2["id"]])
        self.assertEqual(self.store.list(session_id="b"), [])


class SummaryStoreTests(unittest.TestCase):
    def test_json_object_summary_is_accepted(self):
        payload = {h: "内容" for h in chat_context.SUMMARY_HEADINGS}
        payload["对应原始消息"] = "m_aaaaaaaaaaaa"
        parsed = chat_context.parse_summary(
            json.dumps(payload, ensure_ascii=False), valid_ids=["m_aaaaaaaaaaaa"])
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["refs"], ["m_aaaaaaaaaaaa"])

    def test_versions_and_invalidation(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = SummaryStore(Path(tmp.name) / "sum.json")
        first = store.add("s", {"sections": {"任务目标": "x"}, "covered_ids": ["m_1"]})
        second = store.add("s", {"sections": {"任务目标": "y"}, "covered_ids": ["m_2"]})
        self.assertEqual((first["version"], second["version"]), (1, 2))
        self.assertEqual(store.latest("s")["version"], 2)
        self.assertEqual(store.invalidate_for_messages(["m_1"]), [first["id"]])
        self.assertEqual([r["version"] for r in store.list("s")], [2])


class DeleteCascadeTests(ChatMemoryBase):
    def test_delete_message_invalidates_summary_and_disables_memory(self):
        self.fill(2)
        first_id = self.sess["messages"][0]["id"]
        self.cm.summaries.add("s-memory", {
            "sections": {h: "x" for h in chat_context.SUMMARY_HEADINGS},
            "covered_ids": [first_id]})
        self.cm.memory.add("来自该消息的约定", kind="agreement", scope="session:s-memory",
                           source={"session_id": "s-memory", "message_ids": [first_id]})
        result = self.cm.delete_message("s-memory", first_id)
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["summaries_deleted"]), 1)
        self.assertEqual(len(result["memory_disabled"]), 1)
        self.assertIsNone(self.cm.summaries.latest("s-memory"))
        self.assertEqual(self.cm.memory.list(session_id="s-memory"), [])
        self.assertFalse(any(m["id"] == first_id for m in self.sess["messages"]))

    def test_session_delete_scope_options(self):
        self.fill(2)
        self.cm.summaries.add("s-memory", {"sections": {"任务目标": "x"},
                                           "covered_ids": []})
        self.cm.memory.add("A 约定", kind="agreement", scope="session:s-memory",
                           source={"session_id": "s-memory"})
        result = self.cm.delete("s-memory", drop_summaries=False, drop_memory=False)
        self.assertTrue(result["ok"])
        self.assertNotIn("summaries_deleted", result)
        self.assertEqual(len(self.cm.summaries.list("s-memory")), 1)
        self.assertEqual(len(self.cm.memory.list(session_id="s-memory")), 1)


class EndpointTests(ChatMemoryBase):
    def _handler(self, path: str):
        handler = object.__new__(ws.Handler)
        handler.chats = self.cm
        handler.path = path
        handler._csrf_check = lambda: True
        out = []
        handler._json = lambda value, code=200: out.append((value, code))
        return handler, out

    def test_get_memory_view_contains_usage_and_task_state(self):
        self.cm.memory.add("回答优先中文", kind="preference", scope="global")
        handler, out = self._handler("/api/workspace/chat-memory?sessionId=s-memory")
        handler._api_get("/api/workspace/chat-memory", "")
        view = out[0][0]
        self.assertEqual(view["memory"][0]["text"], "回答优先中文")
        self.assertIn("context_usage", view)
        self.assertEqual(view["task_state"]["stage"], "explore")

    def test_post_memory_actions_add_candidate_and_approve(self):
        body = {}
        handler, out = self._handler("/api/workspace/chat-memory")
        handler.path = "/api/workspace/chat-memory"
        handler._body = lambda: body
        body.update({"action": "candidate", "text": "模型推测的偏好",
                     "kind": "preference", "scope": "global"})
        handler.do_POST()
        item = out[-1][0]["item"]
        self.assertEqual(item["status"], "candidate")
        body.clear()
        body.update({"action": "approve", "id": item["id"]})
        handler.do_POST()
        self.assertEqual(out[-1][0]["item"]["status"], "active")
        body.clear()
        body.update({"action": "delete", "id": item["id"]})
        handler.do_POST()
        self.assertTrue(out[-1][0]["ok"])
        self.assertEqual(self.cm.memory.list(include_inactive=True), [])

    def test_post_delete_session_keeps_derived_when_unchecked(self):
        self.fill(2)
        self.cm.summaries.add("s-memory", {"sections": {"任务目标": "x"}, "covered_ids": []})
        self.cm.memory.add("A 约定", kind="agreement", scope="session:s-memory",
                           source={"session_id": "s-memory"})
        body = {"sessionId": "s-memory", "dropSummaries": False, "dropMemory": False}
        handler, out = self._handler("/api/workspace/chat-sessions/delete")
        handler._body = lambda: body
        handler.do_POST()
        self.assertTrue(out[-1][0]["ok"])
        self.assertEqual(len(self.cm.summaries.list("s-memory")), 1)
        self.assertEqual(len(self.cm.memory.list(session_id="s-memory")), 1)


class TaskStateTests(ChatMemoryBase):
    def test_empty_session_has_no_side_effect(self):
        state = self.cm.task_state("s-memory")
        self.assertEqual(state["stage"], "explore")
        self.assertIn("尚未创建任务记录", state["note"])
        self.assertIsNone(self.sess.get("_workflow"))   # GET 不得创建任务文件


if __name__ == "__main__":
    unittest.main()
