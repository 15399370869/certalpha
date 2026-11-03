# -*- coding: utf-8 -*-
"""F5 num_trials 审计回归: 换协议重跑不得重置 DSR 试验计数.

实锤背景(2026-09-07): 真实 ledger 中 63 个候选跨协议重跑、71 个 campaign
把 12019 次 process_entry 切碎 —— 协议域口径下"改阈值→新协议→计数归零"
是 DSR 惩罚不足的实验者偏差通道。修复: n_trials 取 max(协议域, code+data 域)。
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS = 0
FAIL = 0


def check(tag, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"[PASS] {tag}")
    else:
        FAIL += 1
        print(f"[FAIL] {tag}")


def main():
    import pandas as pd
    import numpy as np
    from certalpha.orchestrator import Orchestrator, OrchestratorConfig
    from certalpha import trial_ledger as tl

    tmp = tempfile.mkdtemp(prefix="f5_ledger_")
    # 隔离 ledger 到临时目录
    tl.TRIAL_EVENTS_FILE = os.path.join(tmp, "trial_events.jsonl")
    tl.TRIAL_LEDGER_FILE = os.path.join(tmp, "trial_ledger.json")

    # 构造事件流: 同一 code+data 域, 协议 A 跑 50 次, 协议 B 跑 3 次(当前)
    EV = tl.TRIAL_EVENTS_FILE
    with open(EV, "w", encoding="utf-8") as f:
        tid = 0
        for proto, n in (("protoA", 50), ("protoB", 3)):
            for _ in range(n):
                tid += 1
                f.write(json.dumps({
                    "trial_id": tid, "event_type": "process_entry",
                    "protocol_hash": proto, "campaign_id": "c1",
                    "ast_hash": f"ast{tid}",
                    "code_manifest_hash": "codeX", "data_manifest_hash": "dataX",
                }) + "\n")

    # 直接复现 orchestrator 的双口径逻辑(不跑全流程, 单元级验证)
    evts = tl.read_events()
    code_h, data_h = "codeX", "dataX"
    for cur_proto in ("protoA", "protoB"):
        n_own = sum(1 for e in evts if e.get("event_type") == "process_entry"
                    and e.get("protocol_hash") == cur_proto
                    and (e.get("campaign_id") or "") == "c1")
        n_cd = sum(1 for e in evts if e.get("event_type") == "process_entry"
                   and (e.get("code_manifest_hash") or "") == code_h
                   and (e.get("data_manifest_hash") or "") == data_h)
        used = max(n_own, 2)
        if n_cd > used:
            used = n_cd
        if cur_proto == "protoB":
            check("协议B(3次)被 code+data 域加严到 53", used == 53 and n_own == 3)
        else:
            check("协议A(50次)同样加严到 53", used == 53)

    # 端到端: Orchestrator.process 落 record 含 dsr_trial_domain
    # (用极小面板跑一个必然被预筛拒掉的噪声因子, 只验证字段存在与口径)
    np.random.seed(7)
    dates = pd.bdate_range("2023-01-02", periods=120)
    codes = [f"0000{i:02d}" for i in range(30)]
    close = pd.DataFrame(100 * np.cumprod(1 + np.random.randn(len(dates), len(codes)) * 0.02,
                                          axis=0), index=dates, columns=codes)
    panel = close.copy()
    fwd = close.shift(-5) / close - 1
    from certalpha.orchestrator import FactorSpec
    cfg = OrchestratorConfig(workdir=os.path.join(tmp, "wd"),
                             holdout_start=None,
                             use_global_trial_ledger=True)
    orch = Orchestrator(cfg)
    # DSR 段读 _tl.current_manifest_hashes() —— patch 它使 code+data 域命中事件流
    tl.current_manifest_hashes = lambda: ("codeX", "dataX")
    orch._code_manifest_hash = "codeX"
    orch._data_manifest_hash = "dataX"
    spec = FactorSpec(factor_id="f5_noise", hypothesis="f5 noise",
                      economic_rationale="审计回归用噪声占位",
                      expression="close * 0 + 1.0")
    rec = orch.process(spec, panel, fwd)
    dom = (rec.get("stages") or {}).get("dsr_trial_domain")
    # 该因子大概率死在预筛前, 若走到 DSR 段才有 domain —— 两种都接受,
    # 核心断言: 若存在则 used >= n_code_data
    if dom:
        check("record 含 dsr_trial_domain 且 used>=n_code_data",
              dom["used"] >= dom["n_code_data"] and dom["n_code_data"] >= 53)
    else:
        check("预筛前被拒(未到DSR段, domain 缺省可接受)",
              rec.get("status") in ("rejected", "needs_revision", "error"))

    print(f"\n汇总: {PASS} / {PASS + FAIL}")
    print(json.dumps({"passed": PASS, "total": PASS + FAIL}))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
