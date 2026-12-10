"""对话研究助手的只读台账工具回归 (search_runs / get_run_detail / get_run_evaluation)。

覆盖:
R1 命中多条同类实验 → 原样列候选, 不替用户选;
R2 runId 不存在 → error 回执, 不炸会话;
R3 路径穿越/通配符 → 参数校验拒绝, 不触碰文件系统;
R4 台账缺 metrics → 进 missing, 不补零、不伪造 failed_checks;
R5 端到端回放: 检索→详情→评价→reply, 工具事件与回执真实进上下文;
R6 端到端失败: 查不到的实验必须 ok=false, 且失败回执回喂模型;
R7 PIT 时点模式仍默认阻断台账工具(不给没有时点版本的数据开白名单)。
全部使用临时台账, 不读写生产 history.jsonl。
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from certalpha import run_ledger  # noqa: E402
from certalpha.research_chat import ChatSession  # noqa: E402


ROWS = [
    {   # 动量因子 · 被拒, 指标齐全
        "runId": "ws_20261016_104426_87169b", "kind": "prescreen", "status": "rejected",
        "startedAt": "2026-10-16 10:44:26", "finishedAt": "2026-10-16 10:47:18",
        "reason": "预筛拒绝: ICIR=-0.278 < 0.3",
        "research_verdict": "prescreen_rejected", "research_verdict_zh": "预筛拒绝",
        "ast_hash": "5f4aead20b2525e6",
        "protocol_check": {"best_updated": False, "needs_rollback": True},
        "data_universe": "zz1000", "data_stocks": 1395,
        "factor": {"name": "动量因子", "family": "price_volume",
                   "expression": "rank( ts_mean( close/delay( close, 1 )-1, 60 ) )",
                   "hypothesis": "60日动量", "data_source": "wind", "universe": "zz1000"},
        "metrics": {"rankic": -0.0236, "icir": -0.2781, "coverage": 0.8426,
                    "turnover": 0.0825, "dsr": None},
    },
    {   # 同名动量因子 · 更早一次, 通过
        "runId": "ws_20261010_090000_aaaaaa", "kind": "prescreen", "status": "success",
        "startedAt": "2026-10-10 09:00:00", "finishedAt": "2026-10-10 09:04:00",
        "reason": "", "research_verdict": "prescreen_passed",
        "factor": {"name": "动量因子", "family": "price_volume",
                   "expression": "rank( ts_mean( close/delay( close, 1 )-1, 20 ) )"},
        "metrics": {"rankic": 0.031, "icir": 0.52},
    },
    {   # 无关因子 · 无 metrics
        "runId": "ws_20261012_120000_bbbbbb", "kind": "prescreen", "status": "failed",
        "startedAt": "2026-10-12 12:00:00", "reason": "数据不足",
        "factor": {"name": "换手率因子", "expression": "rank(turnover)"},
    },
]


class ScriptedClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def chat(self, _system, user):
        self.prompts.append(user)
        return self.replies.pop(0)


class RunLedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ledger = Path(self.tmp.name) / "history.jsonl"
        self.ledger.write_text("\n".join(json.dumps(r, ensure_ascii=False)
                                         for r in ROWS) + "\n", encoding="utf-8")
        self.old_env = os.environ.get("CERTALPHA_HISTORY")
        os.environ["CERTALPHA_HISTORY"] = str(self.ledger)

    def tearDown(self):
        if self.old_env is None:
            os.environ.pop("CERTALPHA_HISTORY", None)
        else:
            os.environ["CERTALPHA_HISTORY"] = self.old_env
        self.tmp.cleanup()

    # R1
    def test_multiple_candidates_are_listed_not_chosen(self):
        out = run_ledger.search_runs(keyword="动量", limit=10)
        self.assertEqual(out["status"], "ok")
        ids = [c["run_id"] for c in out["data"]["candidates"]]
        self.assertEqual(ids, ["ws_20261016_104426_87169b", "ws_20261010_090000_aaaaaa"])
        self.assertEqual(out["data"]["total_matched"], 2)
        self.assertTrue(any("用户确认" in n for n in out["notes"]))
        self.assertEqual(out["sources"][0]["type"], "history_row")

    def test_status_and_window_filter(self):
        out = run_ledger.search_runs(status="rejected")
        self.assertEqual([c["run_id"] for c in out["data"]["candidates"]],
                         ["ws_20261016_104426_87169b"])
        out = run_ledger.search_runs(since="2026-10-13")
        self.assertEqual([c["run_id"] for c in out["data"]["candidates"]],
                         ["ws_20261016_104426_87169b"])

    def test_relative_time_is_ignored_and_declared(self):
        out = run_ledger.search_runs(keyword="动量", since="上周")
        self.assertEqual(out["data"]["total_matched"], 2)
        self.assertEqual(out["data"]["query"]["since_effective"], "")
        self.assertTrue(any("YYYY-MM-DD" in n for n in out["notes"]))

    # R2
    def test_missing_run_detail_is_error(self):
        out = run_ledger.get_run_detail("ws_20990101_000000_ffffff")
        self.assertEqual(out["status"], "error")
        self.assertEqual(out["error"]["code"], "RUN_NOT_FOUND")

    # R3
    def test_path_like_run_id_is_rejected(self):
        for bad in ("../../etc/passwd", "ws_*", "", "a/b", "x" * 200):
            out = run_ledger.get_run_detail(bad)
            self.assertEqual(out["status"], "error", bad)
            self.assertEqual(out["error"]["code"], "RUN_ID_INVALID", bad)

    # R4
    def test_missing_metrics_are_declared_not_zero_filled(self):
        out = run_ledger.get_run_evaluation("ws_20261012_120000_bbbbbb")
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["data"]["recorded"]["metrics"], {})
        self.assertIn("metrics", out["missing"])
        self.assertFalse(out["data"]["checks"]["available"])
        out = run_ledger.get_run_evaluation("ws_20261016_104426_87169b")
        self.assertIn("metrics.dsr", out["missing"])
        self.assertIn("metrics.pbo", out["missing"])
        self.assertNotIn("dsr", out["data"]["recorded"]["metrics"])

    def test_snapshot_absence_is_declared(self):
        out = run_ledger.get_run_evaluation("ws_20261016_104426_87169b")
        self.assertFalse(out["data"]["snapshot"]["available"])
        self.assertIn("report_snapshot", out["missing"])


class ChatLoopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ledger = Path(self.tmp.name) / "history.jsonl"
        self.ledger.write_text("\n".join(json.dumps(r, ensure_ascii=False)
                                         for r in ROWS) + "\n", encoding="utf-8")
        self.old_env = os.environ.get("CERTALPHA_HISTORY")
        os.environ["CERTALPHA_HISTORY"] = str(self.ledger)

    def tearDown(self):
        if self.old_env is None:
            os.environ.pop("CERTALPHA_HISTORY", None)
        else:
            os.environ["CERTALPHA_HISTORY"] = self.old_env
        self.tmp.cleanup()

    def _session(self, replies):
        client = ScriptedClient(replies)
        events = []
        sess = ChatSession(client, verbose=False, on_event=events.append)
        return sess, client, events

    # R5
    def test_end_to_end_search_detail_evaluation_reply(self):
        sess, client, events = self._session([
            json.dumps({"action": "search_runs", "keyword": "动量"}, ensure_ascii=False),
            json.dumps({"action": "get_run_detail",
                        "run_id": "ws_20261016_104426_87169b"}, ensure_ascii=False),
            json.dumps({"action": "get_run_evaluation",
                        "run_id": "ws_20261016_104426_87169b"}, ensure_ascii=False),
            json.dumps({"action": "reply", "text": "结论：未入库，原因是 ICIR=-0.278 < 0.3。"},
                       ensure_ascii=False),
        ])
        text = sess.send("查看 ws_20261016_104426_87169b，解释它为什么没有入库")
        self.assertIn("ICIR=-0.278", text)
        tools = [e for e in events if e["type"] == "tool"]
        self.assertEqual([e["action"] for e in tools],
                         ["search_runs", "get_run_detail", "get_run_evaluation"])
        self.assertTrue(all(e["ok"] for e in tools), tools)
        # 回执必须真实进模型上下文, 不是只写进页面
        joined = "\n".join(client.prompts)
        self.assertIn("预筛拒绝: ICIR=-0.278 < 0.3", joined)
        self.assertIn("dsr", joined)           # 缺失项也回喂, 供模型如实说明

    # R6
    def test_unknown_run_surfaces_failure_and_no_fake_success(self):
        sess, client, events = self._session([
            json.dumps({"action": "get_run_evaluation", "run_id": "ws_20990101_000000_ffffff"},
                       ensure_ascii=False),
            json.dumps({"action": "reply", "text": "查不到这条实验。"}, ensure_ascii=False),
        ])
        text = sess.send("看看 ws_20990101_000000_ffffff 的评价")
        self.assertIn("查不到", text)
        tools = [e for e in events if e["type"] == "tool"]
        self.assertEqual(tools[0]["action"], "get_run_evaluation")
        self.assertFalse(tools[0]["ok"])
        self.assertIn("RUN_NOT_FOUND", "\n".join(client.prompts))

    # R7
    def test_pit_mode_still_blocks_ledger_tools(self):
        sess, client, events = self._session([json.dumps({"action": "reply", "text": "ok"})])
        sess._pit_as_of = "2026-10-01"
        out = sess._dispatch_once({"action": "search_runs", "keyword": "动量"})
        self.assertIn("PIT", out)
        self.assertIn("禁止使用 search_runs", out)
        self.assertFalse(any(e.get("action") == "search_runs" and e.get("ok")
                             for e in events if e.get("type") == "tool"))


if __name__ == "__main__":
    unittest.main()
