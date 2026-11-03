"""Workspace lifecycle API derivation is ledger-only and never auto-promotes."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import workspace_server as ws  # noqa: E402


results = []


def check(name, ok):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name)


with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    old_workdir, old_history = ws.WORKDIR, ws.HISTORY_FILE
    try:
        ws.WORKDIR = root
        ws.HISTORY_FILE = root / "history.jsonl"
        rows = [
            {"runId": "r1", "kind": "prescreen", "status": "rejected",
             "finishedAt": "2026-10-11 10:00:00", "reason": "ICIR too low",
             "factor": {"name": "A", "expression": "rank(close + open)"}},
            {"runId": "r2", "kind": "prescreen", "status": "success",
             "finishedAt": "2026-10-11 10:01:00", "reason": "pass",
             "factor": {"name": "B", "expression": "rank(close)"}},
            {"runId": "r3", "kind": "prescreen", "status": "rejected",
             "finishedAt": "2026-10-11 10:02:00", "reason": "duplicate",
             "factor": {"name": "C",
                        "expression": "rank(2 * (open + close) + 5)"}},
        ]
        ws.HISTORY_FILE.write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")
        got = ws._factor_lifecycle("rank(open + close)")
        stages = {x["label"]: x for x in got["stages"]}
        check("L1 交换律规范化将等价公式聚合", got["matches"] and got["matches"][0]["runId"] == "r1")
        check("L2 无确认记录时严格确认保持 pending", stages["严格确认"]["state"] == "pending")
        check("L3 组合阶段永远不因预筛自动晋级", stages["组合"]["state"] == "blocked")
        check("L4 相似公式提示由历史账本派生", any(x["runId"] == "r2" for x in got["similar"]))
        check("L5 排序语义等价单独标层且不冒充 AST 等价",
              any(x["runId"] == "r3" and x["layer"] == "rank_order"
                  for x in got["semantic_matches"])
              and all(x["runId"] != "r3" for x in got["matches"]))
    finally:
        ws.WORKDIR, ws.HISTORY_FILE = old_workdir, old_history

print(f"\n== 汇总: {sum(results)} / {len(results)} ==")
sys.exit(0 if all(results) else 1)
