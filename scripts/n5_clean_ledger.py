import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

# -*- coding: utf-8 -*-
"""N5 清污: 从生产台账移除测试写入的合成试验, 重建 trial_ledger.json 计数。

依据: 已知合成标签白名单(it_*/p1_t*/wire_*/pit_t1/seed_*/test_*)+交叉验证
(这些标签均无真实 factor 语义, 且 09-07/09-08 时间戳与回归运行吻合)。
先备份再改; 事件流 trial_id 不重排(审计口径: 保留 id 空洞, 拒绝伪装连续)。
"""
import json
import shutil
import time
from pathlib import Path

LOCKS = Path(_ca_path('CERTALPHA_WS_ROOT', r"/.locks"))
EV = LOCKS / "trial_events.jsonl"
CNT = LOCKS / "trial_ledger.json"

import re
PAT = re.compile(r"^(it_[0-9npw]|it_weak|p1_t|wire_|pit_t1|seed_|test_)")

stamp = time.strftime("%Y%m%d_%H%M%S")
bak_ev = LOCKS / f"trial_events.pre_n5clean.{stamp}.jsonl.bak"
bak_cnt = LOCKS / f"trial_ledger.pre_n5clean.{stamp}.json.bak"
shutil.copy2(EV, bak_ev)
shutil.copy2(CNT, bak_cnt)
print("backup:", bak_ev.name, bak_cnt.name)

kept, removed = [], []
icir_removed = 0
for line in EV.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    try:
        e = json.loads(line)
    except json.JSONDecodeError:
        kept.append(line)          # 损坏行原样保留(审计优先)
        continue
    et = e.get("event_type") or ""
    lbl = str(e.get("label") or "")
    fid = str(e.get("factor_id") or "")
    if et == "process_entry" and (PAT.match(lbl) or PAT.match(fid)):
        removed.append(line)
        continue
    if et == "icir_observed" and (PAT.match(lbl) or PAT.match(fid)):
        # append_observation 的 label=factor_id — 同一合成试验的观测也清
        icir_removed += 1
        continue
    # propose_fail 同理
    if et == "propose_fail" and (PAT.match(lbl) or PAT.match(fid)):
        removed.append(line)
        continue
    kept.append(line)

new_n = sum(1 for l in kept)
EV.write_text("\n".join(kept) + "\n", encoding="utf-8")

# 计数 = 存活 process_entry 数(审计口径: 计数<=事件数, 可重建)
n_pe = sum(1 for l in kept
           if '"process_entry"' in l or '"event_type": "process_entry"' in l)
payload = {
    "count": n_pe,
    "last_incremented_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "last_incremented_by": "n5_cleanup_20260908",
}
CNT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
               encoding="utf-8")
print(f"removed process_entry/propose_fail: {len(removed)}, icir_observed: {icir_removed}")
print(f"kept events: {new_n}, process_entry kept: {n_pe}")
print("new count payload:", payload)
