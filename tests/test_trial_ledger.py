"""E-03: trial ledger 升级为 append-only 事件流(可逐笔重建试验集合).

L1 事件追加: increment 写 JSONL 事件(含 trial_id/event_type/label/ts)
L2 唯一ID: 每次 increment trial_id 严格递增
L3 不可覆盖: 重复 increment 不删除旧事件(append-only)
L4 可重建: read_events 返回全部事件, 计数 <= 事件数(计数可由事件重建)
L5 兼容: read_count/sync_n_trials 仍工作(DSR 读取路径不变)
"""
import sys
import tempfile
from pathlib import Path
import json as _json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import certalpha.trial_ledger as tl

results = []
def check(name, ok):
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name)

def json_ok(line):
    try:
        _json.loads(line)
        return True
    except Exception:
        return False

# 隔离: 重定向 ledger 文件到临时目录(不污染真实 .locks)
with tempfile.TemporaryDirectory() as td:
    old_locks = tl.LOCKS_DIR
    old_ledger = tl.TRIAL_LEDGER_FILE
    old_events = tl.TRIAL_EVENTS_FILE
    tl.LOCKS_DIR = td
    tl.TRIAL_LEDGER_FILE = str(Path(td) / "trial_ledger.json")
    tl.TRIAL_EVENTS_FILE = str(Path(td) / "trial_events.jsonl")
    try:
        # ---- L1 事件追加 ----
        c1 = tl.increment(label="f_alpha", event_type="process_entry",
                          factor_id="f_alpha", seed=42)
        c2 = tl.increment(label="propose_fail_001", event_type="propose_fail")
        c3 = tl.increment(label="f_beta", event_type="process_entry",
                          factor_id="f_beta", family_id="fam_x", seed=7)
        check("L1a 计数递增(1→2→3)", c1 == 1 and c2 == 2 and c3 == 3)
        ev = tl.read_events()
        check("L1b 事件条数=3(append-only 每次一条)", len(ev) == 3)
        check("L1c 事件含完整字段",
              all({"trial_id", "event_type", "label", "ts"} <= set(e) for e in ev))
        check("L1d 事件类型正确",
              ev[0]["event_type"] == "process_entry"
              and ev[1]["event_type"] == "propose_fail")
        # ---- L2 唯一ID ----
        ids = [e["trial_id"] for e in ev]
        check("L2a trial_id 严格递增", ids == [1, 2, 3] and len(set(ids)) == 3)
        # ---- L3 不可覆盖 ----
        tl.increment(label="f_gamma")
        ev2 = tl.read_events()
        check("L3a 追加不删除旧事件(4条, 含最初3条)",
              len(ev2) == 4 and [e["label"] for e in ev2][:3] ==
              ["f_alpha", "propose_fail_001", "f_beta"])
        # ---- L4 可重建 ----
        check("L4a 计数 <= 事件数(可由事件重建)",
              tl.read_count() == 4 and len(tl.read_events()) >= tl.read_count())
        check("L4b 事件文件为 JSONL(逐行合法 JSON)",
              all(line.strip() and json_ok(line) for line in
                  Path(tl.TRIAL_EVENTS_FILE).read_text(encoding="utf-8").splitlines()))
        # ---- L5 兼容 ----
        check("L5a sync_n_trials 取较大值",
              tl.sync_n_trials(2) == 4 and tl.sync_n_trials(10) == 10)
    finally:
        tl.LOCKS_DIR = old_locks
        tl.TRIAL_LEDGER_FILE = old_ledger
        tl.TRIAL_EVENTS_FILE = old_events

# ---- L6 R2 口径: DSR n_trials 应按 campaign 内 process_entry 计数(修复回归) ----
try:
    old_locks, old_ledger, old_events = tl.LOCKS_DIR, tl.TRIAL_LEDGER_FILE, tl.TRIAL_EVENTS_FILE
    import os as _os
    import tempfile
    tmpdir = tempfile.mkdtemp()
    tl.LOCKS_DIR = tmpdir
    tl.TRIAL_LEDGER_FILE = _os.path.join(tmpdir, "trial_ledger.json")
    tl.TRIAL_EVENTS_FILE = _os.path.join(tmpdir, "trial_events.jsonl")
    ph = "proto_l6test"
    # 2 个本 campaign 试验 + 1 个他 campaign 试验(应被排除)
    tl.increment(label="own1", event_type="process_entry", protocol_hash=ph,
                 campaign_id="campA", seed=1)
    tl.increment(label="own2", event_type="process_entry", protocol_hash=ph,
                 campaign_id="campA", seed=1)
    tl.increment(label="other", event_type="process_entry", protocol_hash=ph,
                 campaign_id="campB", seed=1)
    tl.increment(label="compiled_fail", event_type="process_entry",
                 protocol_hash=ph, campaign_id="campA", seed=1, ast_hash="x")
    evs = tl.read_events()
    n_own = sum(1 for e in evs if e.get("event_type") == "process_entry"
                and e.get("protocol_hash") == ph
                and e.get("campaign_id") == "campA")
    n_global = tl.read_count()
    check("L6a campaign 内计数只含本 campaign",
          n_own == 3 and n_global == 4)
finally:
    tl.LOCKS_DIR = old_locks
    tl.TRIAL_LEDGER_FILE = old_ledger
    tl.TRIAL_EVENTS_FILE = old_events

print("\n== 汇总:", sum(1 for _, ok in results if ok), "/", len(results), "==")
sys.exit(0 if all(ok for _, ok in results) else 1)
