# -*- coding: utf-8 -*-
"""V3 漏洞修复: 批量挖掘的探索量回填 trial_ledger (对齐 confirm 协议).

漏洞: mine1000/mine_a3 离线评估 4460+ 候选但不写 ledger → confirm 的 DSR
n_trials 与 trials_sr_std 横截面看不到真实探索量, 多重检验校正被系统性低估。

设计: 回填事件必须落在 confirm 运行会查询的同一统计域:
  protocol_hash = protocol_hash(confirmation_cn_equity cfg)
  campaign_id   = sha256(protocol|code_hash|data_hash)[:16]  (复刻 _campaign_id)
  event code/data_manifest_hash 由 increment 自动写(同为静态 CACHE_DIR 口径)。
幂等: 按 (ast_hash, protocol_hash) 去重。
"""
import sys, json, hashlib
sys.path.insert(0, ".")
from certalpha import trial_ledger as tl
from certalpha.orchestrator import (config_from_profile, protocol_hash,
                                    canonical_ast_hash)
from certalpha import manifests as mf
from certalpha._paths import CACHE_DIR

cfg = config_from_profile("confirmation_cn_equity",
                          workdir="certalpha_runs/_ledger_backfill",
                          holdout_start="2024-01-01", use_universe_mask=False)
PHASH = protocol_hash(cfg)
code_h = mf.code_manifest_hash()
data_h = mf.data_manifest_hash(CACHE_DIR)
CAMPAIGN = hashlib.sha256(f"{PHASH}|{code_h}|{data_h}".encode()).hexdigest()[:16]
print(f"confirm 协议域: protocol={PHASH[:12]} campaign={CAMPAIGN}")

files = [
    ("certalpha_runs/mine1000_zz1000.jsonl", "mine1000_fullsample"),
    ("certalpha_runs/mine_a3_train.jsonl", "mine_a3_trainonly"),
]
_existing = {(e.get("ast_hash"), e.get("protocol_hash"))
             for e in tl.read_events() if e.get("ast_hash")}
total = 0
for path, tag in files:
    seen = set()
    n = 0
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        expr = r.get("expr")
        if not expr or r.get("status") not in ("pass", "reject"):
            continue
        try:
            ah = canonical_ast_hash(expr)
        except Exception:
            continue
        if ah in seen or (ah, PHASH) in _existing:
            continue
        seen.add(ah)
        icir = r.get("icir")
        if icir is None:
            continue
        fid = f"{tag}:{ah[:8]}"
        trial_id = tl.increment(label=fid, event_type="process_entry", factor_id=fid,
                     family_id=r.get("fam", ""), seed=42,
                     protocol_hash=PHASH, campaign_id=CAMPAIGN, ast_hash=ah,
                     trial_kind="exploration",
                     selection_reason="batch_mining_backfill")
        tl.append_observation(fid, float(icir), trial_id=trial_id, family_id=r.get("fam", ""),
                              seed=42, protocol_hash=PHASH,
                              campaign_id=CAMPAIGN, ast_hash=ah)
        n += 1
    print(f"{tag}: 回填 {n}")
    total += n
print(f"共回填 {total}")
series = tl.read_icir_series(protocol_hash=PHASH,
                             code_manifest_hash=code_h or None,
                             data_manifest_hash=data_h or None)
print(f"confirm 域可读 ICIR 横截面: {len(series)} 个 (std={__import__('numpy').std(series):.4f})")
