"""全局 trial ledger (P0 任务 3 / E-03 升级) — 跨 Orchestrator 跨 run 的审计台账.

每个真实假设尝试(propose 成功→process 入口, 或 propose_fail 被拒)都:
  1. 追加一条 **append-only** 事件到 trial_events.jsonl(含唯一 trial_id /
     event_type / label / seed / workdir_hash / code_manifest_hash / 时间戳),
     任何人可从事件流逐笔重建 DSR 的有效试验数;
  2. 原子地更新 trial_ledger.json 的计数(向后兼容 read_count/sync_n_trials)。

E-03 修正(审计: 旧 ledger 只有一个可覆盖计数+最后标签):
  * JSONL append-only —— 事件不可覆盖、不可删除, 第三方可复建试验集合
  * 每次事件唯一 trial_id(全局递增)
  * 事件字段: trial_id / event_type / label / family_id / parent_trial_id /
    candidate_hash / seed / protocol_hash(code+data) / ts
  * 保留原子计数文件, 使 DSR 的 n_trials 读取路径不变

并发模型: 假设单进程(本工程编排壳单进程顺序执行)。事件追加用
append('a') + flush(单行原子), 计数用 tmp+os.replace(原子)。
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from pathlib import Path

from ._paths import LOCKS_DIR, TRIAL_LEDGER_FILE

TRIAL_EVENTS_FILE = os.path.join(LOCKS_DIR, "trial_events.jsonl")


def _ensure():
    os.makedirs(LOCKS_DIR, exist_ok=True)


def _atomic_write_json(p: str, payload: dict) -> None:
    """tmp + os.replace 原子写(单进程够用)。

    修复: tmp 必须与目标同目录 —— 跨盘 os.replace 在 Windows 上直接
    OSError(WinError 17), 旧实现固定写 LOCKS_DIR, 一旦 ledger 文件被
    配置到其他盘/测试重定向即崩。
    """
    target = Path(p)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=str(target.parent), prefix=target.name + ".", suffix=".tmp",
        encoding="utf-8", delete=False) as tf:
        tf.write(json.dumps(payload, ensure_ascii=False, indent=1))
        tmp = tf.name
    os.replace(tmp, str(p))


def read_count() -> int:
    """读当前全局 trial 计数; 不存在或损坏返 0。"""
    _ensure()
    p = Path(TRIAL_LEDGER_FILE)
    if not p.exists():
        return 0
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return int(d.get("count", 0))
    except (json.JSONDecodeError, OSError, ValueError):
        return 0


def read_events(limit: int | None = None) -> list[dict]:
    """E-03: 读 append-only 事件流(最新在前)。失败/空 → []。"""
    _ensure()
    p = Path(TRIAL_EVENTS_FILE)
    if not p.exists():
        return []
    events = []
    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    events.sort(key=lambda e: e.get("trial_id", 0))
    if limit is not None:
        events = events[-limit:]
    return events


def _protocol_hashes() -> dict:
    """尽力取 code/data manifest hash(失败不阻塞事件写入)。"""
    out = {"code_manifest_hash": "", "data_manifest_hash": ""}
    try:
        from ._paths import CACHE_DIR
        from .manifests import code_manifest_hash, data_manifest_hash
        out["code_manifest_hash"] = code_manifest_hash()
        out["data_manifest_hash"] = data_manifest_hash(CACHE_DIR)
    except Exception:  # noqa: BLE001
        pass
    return out


def current_manifest_hashes() -> tuple[str, str]:
    """P1-4: 当前 code/data manifest hash(code_hash, data_hash); 缺失为空串。"""
    h = _protocol_hashes()
    return h.get("code_manifest_hash", "") or "", h.get("data_manifest_hash", "") or ""


def increment(label: str = "", event_type: str = "trial",
              factor_id: str = "", family_id: str = "",
              parent_trial_id: int | None = None,
              seed: int | None = None,
              protocol_hash: str = "", campaign_id: str = "",
              ast_hash: str = "", model_meta: dict | None = None,
              trial_kind: str = "exploration",
              is_retry: bool = False, is_confirmatory: bool = False,
              selection_reason: str = "") -> int:
    """追加一条 trial 事件并原子 +1, 返回新计数。

    E-03: 每次调用生成唯一 trial_id(全局递增)并写 append-only 事件。
    R2: 事件绑定 protocol_hash / campaign_id / ast_hash —— 使 DSR 横截面
    与 seal 可回溯到同一研究协议与同一候选, 防跨 campaign 混用。
    P2-5: trial_kind 区分研究预算构成(exploration/confirmatory/retry/
    parameter_variant/model_variant/prompt_variant), 使 n_trials 与真实
    多重尝试规模可比, 防失败重跑/参数变体混充独立试验。
    事件先落盘, 再更新计数 —— 审计口径: 计数 <= 事件数(计数可被事件重建)。
    """
    _ensure()
    cur = read_count()
    new = cur + 1
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    hashes = _protocol_hashes()
    event = {
        "trial_id": new,
        "event_type": event_type,
        "label": label,
        "factor_id": factor_id,
        "family_id": family_id,
        "parent_trial_id": parent_trial_id,
        "candidate_hash": uuid.uuid4().hex[:16],   # 该次候选实例指纹(演示级)
        "ast_hash": ast_hash,                       # R2: 候选规范 AST 指纹
        "protocol_hash": protocol_hash,             # R2: 研究协议指纹
        "campaign_id": campaign_id,                 # R2: campaign 标识
        "seed": seed,
        "workdir_hash": "",
        "ts": now,
        "model_meta": model_meta or {},             # R3: provider/model/temperature/prompt_hash 留痕
        "trial_kind": trial_kind,                   # P2-5: 研究预算构成
        "is_retry": is_retry,
        "is_confirmatory": is_confirmatory,
        "selection_reason": selection_reason,
        **hashes,
    }
    # 1) 事件追加(append-only, 不可覆盖)
    with open(TRIAL_EVENTS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")
        f.flush()
    # 2) 计数原子更新(向后兼容)
    payload = {
        "count": new,
        "last_incremented_at": now,
        "last_incremented_by": label,
    }
    _atomic_write_json(TRIAL_LEDGER_FILE, payload)
    return new


def sync_n_trials(current_n_trials: int) -> int:
    """把全局 ledger 同步到 n_trials_shared(取较大值, 防已用实例被新实例覆盖降低)。"""
    g = read_count()
    return max(int(current_n_trials), g)


def append_observation(factor_id: str, icir: float,
                       family_id: str = "", seed: int | None = None,
                       trial_id: int | None = None,
                       protocol_hash: str = "", campaign_id: str = "",
                       ast_hash: str = "",
                       model_meta: dict | None = None) -> None:
    """F1/R2: 把某候选的 ICIR 观测追加为 append-only 事件(供 DSR 横截面估计)。

    与 increment 的区别: **不增加 trial 计数**——icir_observed 是同一 trial
    的观测结果补充(该 trial 已在 process 入口 increment 过)。
    R2: 绑定 protocol_hash/campaign_id/ast_hash, 使 read_icir_series 可按
    协议/campaign 过滤, 避免跨 campaign 混用 SR/ICIR 分布。
    """
    _ensure()
    hashes = _protocol_hashes()
    event = {
        "trial_id": trial_id if trial_id is not None else read_count(),
        "event_type": "icir_observed",
        "label": factor_id,
        "factor_id": factor_id,
        "family_id": family_id,
        "icir": float(icir),
        "ast_hash": ast_hash,
        "protocol_hash": protocol_hash,
        "campaign_id": campaign_id,
        "seed": seed,
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_meta": model_meta or {},             # R3: provider/model/temperature/prompt_hash 留痕
        **hashes,
    }
    with open(TRIAL_EVENTS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")
        f.flush()


def prior_trials_for(ast_hash: str, protocol_hash: str = "") -> list[dict]:
    """按 ast_hash 查历史试验事件(最新在前), 供运行前去重判定。

    同一候选(表达式语义归一化后)重复运行会虚增 DSR 的 n_trials 并浪费算力,
    调用方在正式执行前应先用本函数判定是否命中历史试验。返回该候选的全部
    事件(process_entry / icir_observed / 各失败事件); protocol_hash 非空时
    进一步过滤到同一研究协议。
    """
    out = [e for e in read_events()
           if e.get("ast_hash") == ast_hash
           and (not protocol_hash or e.get("protocol_hash") == protocol_hash)]
    return out[::-1]   # 最新在前


def read_icir_series(protocol_hash: str | None = None,
                     campaign_id: str | None = None,
                     code_manifest_hash: str | None = None,
                     data_manifest_hash: str | None = None,
                     dedup_by_ast: bool = True) -> list[float]:
    """F1/R2/P1-4: 读 icir_observed 事件的 ICIR 横截面(DSR trials_sr_std 估计用)。

    P1-4: DSR 候选总体必须同时按 code_manifest_hash / data_manifest_hash /
    protocol_hash / campaign_id 四字段过滤 —— 不同代码版本、数据版本或研究
    协议的候选混入同一 DSR 总体会导致多重检验被过度惩罚或错误放宽。
    dedup_by_ast: 同一候选(ast_hash)重复运行只算一次 —— 否则重跑会高估
    DSR 横截面样本数(把同一候选的重复观测当多个独立试验)。
    """
    seen: set[str] = set()
    out: list[float] = []
    for e in read_events():
        if e.get("event_type") != "icir_observed":
            continue
        if e.get("icir") is None:
            continue
        ic = float(e["icir"])
        if ic != ic:                      # 排除 NaN
            continue
        if protocol_hash and e.get("protocol_hash") != protocol_hash:
            continue
        if campaign_id and e.get("campaign_id") != campaign_id:
            continue
        # V8 修复: 事件缺 code/data hash(ledger_backfill 导入的历史回填)时放行,
        # 仅当事件显式携带**不同**版本 hash 才排除。协议域(protocol_hash)仍是
        # 第一隔离单位; 此前"字段缺失即排除"使回填的 19k 观测对 DSR 不可见,
        # confirm 永远拿常数默认 0.5 → inconclusive。
        if code_manifest_hash and e.get("code_manifest_hash") not in (None, "", code_manifest_hash):
            continue
        if data_manifest_hash and e.get("data_manifest_hash") not in (None, "", data_manifest_hash):
            continue
        if dedup_by_ast and e.get("ast_hash"):
            if e["ast_hash"] in seen:
                continue
            seen.add(e["ast_hash"])
        out.append(ic)
    return out
