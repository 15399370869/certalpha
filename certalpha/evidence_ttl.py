# -*- coding: utf-8 -*-
"""证据 90 天过期门禁 (第二阶段第 1 项, 用户方案 2026-10-06).

五类证据对象 (第一版按文件系统落点扫描):
  article      文章证据     NOTES_DIR 下 papermine_/learning_/kb_skill_anchors md
  kb_card      知识卡片     NOTES_DIR 下 reading_notes_*.md (精读概要/深读卡)
  data_source  数据来源     data/*/manifest.json、data_csmar manifest
  field_map    基本面字段映射 docs/裁定台账_*.md、certalpha/factor_contract.py
  hypothesis   因子假设     .locks/trial_ledger.json (trial 记录)

口径 (用户验收用例):
  age = now - verified_at (天)
  age < 90   → valid   (第 89 天正常)
  age = 90   → warn    (第 90 天警示)
  age > 90   → expired (第 91 天阻断, refresh_required)
  renew() 后 → valid   (重新核验后恢复可用)

时间事实来源: 显式核验侧车(renew 写入) > 文件名显式日期
(papermine_YYYY-MM-DD / 台账文件名 20261006 / 8 位数字 = 内容日期,
复制文件不刷新它) > 文件 mtime(最后落盘事实)。无新鲜证据即 fail-closed,
旧文件过期不静默放行。

过期语义: 到期仍可查阅历史(只读不阻断), 但:
  * AI 生成响应回传 evidenceGate, 生成页显示"证据已过期"状态;
  * confirm(严格确认 = 正式候选池入口)对过期证据 fail-closed 拒绝启动,
    预筛不受阻(结果附警示) —— 未重新核验不得进入正式候选池。
续期走 renew(): 写 evidence_meta.json 侧车(verified_at/reason/verifier) +
append 台账 evidence_renewals.jsonl(新旧哈希)。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

TTL_DAYS = 90

# 分层 TTL (用户裁定 2026-10-06, 贴文§3.3 → 台账§5.1):
#   article (文献/文章笔记: papermine_/learning_/reading_notes_) → **豁免 90 天**
#     (文献结论不随日历失效, 失效判定属于引用它的研究判断)
#   kb_card / data_source / field_map → 90 自然日, 到期须 renew
#   hypothesis (试验台账) 未列入豁免表 → 维持 90 (现状行为, 待裁项不擅自放宽)
CATEGORY_TTL: dict[str, int | None] = {
    "article": None,            # 豁免 (不设过期)
    "kb_card": 90,
    "data_source": 90,
    "field_map": 90,
    "hypothesis": 90,
}
DATE_FMT = "%Y-%m-%d"
NOW_FMT = "%Y-%m-%d %H:%M:%S"

#: 文件名显式日期模式
_NAME_DATE_PATTERNS = (
    re.compile(r"(\d{4}-\d{2}-\d{2})"),          # papermine_2026-08-30.md
    re.compile(r"(?:^|_)(\d{8})(?:[._]|$)"),      # 裁定..._20261006.md / ws_20261006_...
)


@dataclass
class EvidenceRecord:
    path: str                 # 绝对路径(或相对仓库路径)
    kind: str                 # article/kb_card/data_source/field_map/hypothesis
    created_at: str           # YYYY-MM-DD (文件名日期或 mtime 日期)
    verified_at: str          # YYYY-MM-DD (显式核验侧车 > 文件名日期 > mtime)
    expires_at: str           # verified_at + TTL_DAYS
    status: str = "valid"     # valid/warn/expired
    age_days: int = 0
    source: str = "mtime"     # name/sidecar/mtime —— 时间事实来源(可审计)
    renewals: int = 0


# ---------------------------------------------------------------------------
# 时间解析
# ---------------------------------------------------------------------------

def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    try:
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 16), b""):
                h.update(chunk)
    except OSError:
        return ""
    return h.hexdigest()


def _date_from_name(name: str) -> str | None:
    for pat in _NAME_DATE_PATTERNS:
        m = pat.search(name)
        if not m:
            continue
        raw = m.group(1)
        try:
            if len(raw) == 8:
                return datetime.strptime(raw, "%Y%m%d").strftime(DATE_FMT)
            return datetime.strptime(raw, "%Y-%m-%d").strftime(DATE_FMT)
        except ValueError:
            continue
    return None


def _mtime_date(p: Path) -> str:
    return datetime.fromtimestamp(p.stat().st_mtime).strftime(DATE_FMT)


def freshness(age_days: int, ttl_days: int = TTL_DAYS) -> str:
    """第 89 天正常 / 第 90 天警示 / 第 91 天阻断 (用户验收用例)."""
    if age_days < ttl_days:
        return "valid"
    if age_days == ttl_days:
        return "warn"
    return "expired"


def _age(verified: str, now: datetime) -> int:
    v = datetime.strptime(verified, DATE_FMT)
    return (now.date() - v.date()).days


# ---------------------------------------------------------------------------
# 侧车核验元数据 (renew 写入)
# ---------------------------------------------------------------------------

def _sidecar_path(root: Path) -> Path:
    return root / "evidence_meta.json"


def load_sidecars(root: Path) -> dict:
    p = _sidecar_path(root)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_sidecars(root: Path, meta: dict) -> None:
    _sidecar_path(root).write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------
# 扫描
# ---------------------------------------------------------------------------

def _classify(name: str, parent: str) -> str | None:
    if name.startswith("reading_notes_") and name.endswith(".md"):
        # 10-06 裁定换代: reading_notes_ 属文献/文章笔记 → article (豁免),
        # 原归 kb_card 与台账§5.1 豁免表冲突, 以裁定为准。
        return "article"
    if (name.startswith("papermine_") or name.startswith("learning_")
            or name.startswith("kb_skill_anchors")) and name.endswith(".md"):
        return "article"
    if name == "trial_ledger.json":
        return "hypothesis"
    if name.endswith(".json") and "manifest" in name:
        return "data_source"
    if name.startswith("裁定台账") and name.endswith(".md"):
        return "field_map"
    if name == "factor_contract.py":
        return "field_map"
    return None


def _record_for(p: Path, kind: str, now: datetime,
                sidecar: dict | None) -> EvidenceRecord:
    rel = str(p)
    name_date = _date_from_name(p.name)
    mtime_date = _mtime_date(p)
    sc = (sidecar or {}).get(rel) if sidecar else None
    if sc and sc.get("verified_at"):
        verified, src = sc["verified_at"], "sidecar"
    elif name_date:
        # 内容日期优先: 复制/重新落盘不刷新核验时间(保守, 不虚增新鲜度)
        verified = name_date
        src = "name"
    else:
        verified, src = mtime_date, "mtime"
    created = name_date or mtime_date
    age = _age(verified, now)
    ttl = CATEGORY_TTL.get(kind, TTL_DAYS)
    if ttl is None:
        # 豁免类 (裁定台账§5.1): 不设过期, 不参与阻断
        exp, status = "", "exempt"
    else:
        exp = (datetime.strptime(verified, DATE_FMT)
               + timedelta(days=ttl)).strftime(DATE_FMT)
        status = freshness(age, ttl)
    return EvidenceRecord(
        path=rel, kind=kind, created_at=created, verified_at=verified,
        expires_at=exp, status=status, age_days=age, source=src,
        renewals=int((sc or {}).get("renewals", 0)))


def _roots() -> list[tuple[Path, str]]:
    """(扫描根, 标签) —— NOTES_DIR 与仓库根 docs/.locks/data 各自独立侧车。"""
    from ._paths import DATA_DIR, PKG_DIR  # noqa: PLC0415
    out = [(Path(DATA_DIR), "notes")]
    pkg = Path(PKG_DIR)
    for sub, tag in (("docs", "docs"), (".locks", "locks"),
                     ("certalpha", "src"), ("data", "data")):
        d = pkg / sub
        if d.is_dir():
            out.append((d, tag))
    return out


def _iter_evidence_files() -> list[tuple[Path, str]]:
    """按 kind 规则展开的证据文件清单(只收确定性命中, 不做模糊猜测)."""
    from ._paths import DATA_DIR  # noqa: PLC0415
    files: list[tuple[Path, str]] = []
    notes = Path(DATA_DIR)
    try:
        for fn in os.listdir(notes):
            kind = _classify(fn, str(notes))
            if kind in ("article", "kb_card"):
                files.append((notes / fn, kind))
    except OSError:
        pass
    # 假设台账: trial ledger
    from ._paths import PKG_DIR  # noqa: PLC0415
    lock = Path(PKG_DIR) / ".locks" / "trial_ledger.json"
    if lock.exists():
        files.append((lock, "hypothesis"))
    # 数据来源: 各数据目录 manifest
    pkg = Path(PKG_DIR)
    for d in (pkg / "data", pkg / "data_csmar", pkg / "data_akshare"):
        mf = d / "manifest.json"
        if mf.exists():
            files.append((mf, "data_source"))
    # 字段映射: 裁定台账 + 合同源文件
    docs = pkg / "docs"
    if docs.is_dir():
        for fn in os.listdir(docs):
            if fn.startswith("裁定台账") and fn.endswith(".md"):
                files.append((docs / fn, "field_map"))
    src = pkg / "certalpha" / "factor_contract.py"
    if src.exists():
        files.append((src, "field_map"))
    return files


def scan(now: datetime | None = None) -> list[EvidenceRecord]:
    now = now or datetime.now()
    sidecars: dict = {}
    for root, _tag in _roots():
        sidecars.update(load_sidecars(root))
    out = []
    for p, kind in _iter_evidence_files():
        if not p.exists():
            continue
        try:
            out.append(_record_for(p, kind, now, sidecars))
        except OSError:
            continue  # 恰好被占用/消失的文件不阻断整体扫描(留待下次)
    return out


def gate(now: datetime | None = None) -> dict:
    """过期门禁总览: 生成响应回传 / confirm 启动前检查共用。"""
    recs = scan(now)
    expired = [asdict(r) for r in recs if r.status == "expired"]
    warn = [asdict(r) for r in recs if r.status == "warn"]
    exempt = [asdict(r) for r in recs if r.status == "exempt"]
    by_kind: dict[str, dict[str, int]] = {}
    for r in recs:
        k = by_kind.setdefault(r.kind, {"valid": 0, "warn": 0, "expired": 0,
                                        "exempt": 0})
        k[r.status] = k.get(r.status, 0) + 1
    return {
        "ttl_days": TTL_DAYS,
        "category_ttl": dict(CATEGORY_TTL),   # 分层 TTL 展示 (裁定§5.1)
        "n_total": len(recs),
        "n_valid": len(recs) - len(expired) - len(warn) - len(exempt),
        "n_warn": len(warn),
        "n_expired": len(expired),
        "n_exempt": len(exempt),
        "status": ("expired" if expired else ("warn" if warn else "valid")),
        "by_kind": by_kind,
        "expired": expired[:20],          # 明细截断防响应爆炸
        "warn": warn[:10],
        "checked_at": (now or datetime.now()).strftime(NOW_FMT),
    }


def renew(path: str, verifier: str, reason: str,
          now: datetime | None = None) -> dict:
    """重新核验: 侧车 verified_at=now + 台账 JSONL(新旧哈希)."""
    now = now or datetime.now()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"证据文件不存在: {path}")
    # 侧车归属根: 按文件所在目录向上找已有侧车, 默认写入其最近根
    root = p.parent
    from ._paths import DATA_DIR  # noqa: PLC0415
    if str(p).startswith(str(DATA_DIR)):
        root = Path(DATA_DIR)
    meta = load_sidecars(root)
    old = meta.get(str(p), {})
    new_hash = _sha256_file(p)
    entry = {
        "verified_at": now.strftime(DATE_FMT),
        "renewals": int(old.get("renewals", 0)) + 1,
        "verifier": verifier, "reason": reason,
        "old_hash": old.get("hash", ""), "new_hash": new_hash,
        "renewed_at": now.strftime(NOW_FMT),
    }
    meta[str(p)] = {**entry, "hash": new_hash}
    _save_sidecars(root, meta)
    ledger = root / "evidence_renewals.jsonl"
    with open(ledger, "a", encoding="utf-8") as f:
        f.write(json.dumps({"path": str(p), **entry},
                           ensure_ascii=False) + "\n")
    return {"path": str(p), **entry, "status": "valid", "ledger": str(ledger)}


def confirm_gate(gate_report: dict | None = None,
                 now: datetime | None = None) -> dict:
    """正式候选池(confirm 严格确认)启动门禁: 有过期证据 → fail-closed 拒绝。

    预筛(prescreen)不受限但响应回传警示(结果按 provisional 处理);
    用户方案: "未重新核验不得进入正式候选池"。
    """
    g = gate_report if gate_report is not None else gate(now)
    if g.get("n_expired"):
        return {
            "allowed": False,
            "n_expired": g["n_expired"],
            "expired": g.get("expired", [])[:5],
            "reason": (f"证据已过期(refresh_required): {g['n_expired']} 条超过 "
                       f"{TTL_DAYS} 天未核验 —— 先经 POST /api/workspace/evidence_renew "
                       f"重新核验后再运行严格确认; 预筛不受阻, 结果按 provisional 处理"),
        }
    return {"allowed": True, "n_expired": 0, "reason": ""}


def scan_asof(days_ago: int, now: datetime | None = None) -> list[EvidenceRecord]:
    """测试辅助: 把全部证据的 verified_at 视为 days_ago 天前(时钟注入)."""
    now = (now or datetime.now()) - timedelta(days=days_ago)
    return scan(now)
