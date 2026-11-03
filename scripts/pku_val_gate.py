# -*- coding: utf-8 -*-
"""pku_val_gate — campaign 总裁决 + SHA 钉死闸 (审计 P0-2 + 复审 B 项闭环)。

阶段1 (P0-2, 2026-10-10 上午): 拦直接绕过 ——
  verdict == "PASS"、campaign id 与目录一致、protocol_snapshot.json 在场。

阶段2 (复审 B 项, 2026-10-10 晚): CAMPAIGN_PINS.json 逐项 SHA 钉死 —— 防"保留
PASS 状态文件 + 空协议快照, 再换上游 ledger / 协议内容"的持有文件攻击。
  pins 必需字段:
    protocol_path    repo 相对路径 (钉死的协议文件)
    protocol_sha256  该文件 sha256 全量
    git_commit       40-hex 代码冻结提交
    upstream_sha16   {repo 相对路径: sha16} — 上游 ledger/success_report/协议快照/
                     模型冻结件/输入 manifest, 逐件钉死
    pin_classes      {类名: repo 相对路径} — 必需四类: model_freeze /
                     fold_manifest / input_manifest / dependency_lock
    pin_classes_sha256 {类名: sha256全量} — 四类文件逐件 sha256
  (七类对齐裁定第6项: protocol=规则6, source commit=git_commit, clean-tree=规则10,
    其余四类=pin_classes/规则7b)
  校验顺序 (先语义、后内容、再 git, 便于定位拒绝原因):
    1-4 阶段1;
    5  pins 存在 + 合法 JSON + 必需字段齐全 (git_commit 须 40-hex);
    6  协议文件 sha256 == pins.protocol_sha256; 若调用方传 protocol_path, 还须同文件;
    7  upstream 逐件重算 sha16 == pins (换任何一件即拒);
    7b pin_classes 四类 (model_freeze/fold_manifest/input_manifest/
       dependency_lock) 缺一即拒, 路径必须是仓库内相对路径 (无绝对/..),
       逐件重算 sha256 == pins.pin_classes_sha256 (换任一件即拒);
    8  pins 已入 git (ls-files) 且干净 (status --porcelain 该路径为空, 内容==HEAD);
    9  pins.git_commit 是当前 HEAD 祖先 (代码冻结点在历史中);
   10  tracked 树干净 — 存在任何已修改/已暂存跟踪文件即拒 (换源码即拒)。
  自身指认边界 (如实声明, 不冒充完美): pins 无法用内容哈希指认"包含它的那个提交"
  (自指哈希在数学上不可能); 伪造 pins 与其钉死内容并一并提交属 git 历史可见改动,
  由历史审阅/复审兜底 — 这是 git 锚定方案的固有残余, 已写入修复报告。

配套 writer: write_campaign_pins() —— 在 campaign 判定 PASS 时生成 pins, 之后必须
git add + git commit 才能满足规则 8-10 (freeze = 判定 + 提交, 缺一不可)。

不用 assert (P1-2: python -O 会移除审计闸门); 任何异常路径 fail-closed。
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

_REQUIRED_PIN_KEYS = ("protocol_path", "protocol_sha256", "git_commit",
                      "upstream_sha16", "pin_classes", "pin_classes_sha256")

# 裁定第6项七类中的四类硬件: (类名, 文件名匹配词, repo 相对默认路径)
_PIN_CLASSES = ("model_freeze", "fold_manifest", "input_manifest", "dependency_lock")
_PIN_CLASS_RES = (
    ("model_freeze", ("model_freeze",),
     ("certalpha_runs/pku_ml/pku_oof_v1/model_freeze.json",)),
    ("fold_manifest", ("fold_manifest",),
     ("certalpha_runs/pku_ml/pku_oof_v1/fold_manifest.json",)),
    ("input_manifest", ("input_manifest",), ()),   # 默认见 _resolve_pin_class
    ("dependency_lock", ("requirements.lock",), ("requirements.lock",)),
)


class CampaignGateError(RuntimeError):
    """campaign 闸门拒绝 — 语义为审计 fail-closed, 不属可重试错误。"""


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha16_file(p: Path) -> str:
    return _sha256_file(p)[:16]


def _git(repo_root: Path, args: list) -> tuple:
    try:
        r = subprocess.run(["git", "-C", str(repo_root)] + args,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=60)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as exc:  # git 不可用 = 无法证明一致 → fail-closed
        return 127, f"git unavailable: {exc}"


def _resolve_pin_class(cls, tokens, defaults, base, repo, up, overrides):
    """定位四类必需件之一 → repo 相对路径; 找不到返回 None。

    顺序: 调用方覆盖 → upstream 文件名匹配 → repo 默认路径 → campaign 目录。
    """
    if overrides and cls in overrides:
        return str(overrides[cls])
    for cand in up:
        if any(t in Path(str(cand)).name for t in tokens):
            return str(cand)
    for d in defaults:
        if (repo / d).exists():
            return d
    if cls == "input_manifest":
        cand = base / "input_manifest.json"
        if cand.exists():
            try:
                return str(cand.relative_to(repo))
            except ValueError:
                return str(cand)
    return None


def write_campaign_pins(base_dir, protocol_path, upstream_paths,
                        repo_root=None, extra: dict | None = None,
                        pin_class_paths: dict | None = None) -> Path:
    """生成 CAMPAIGN_PINS.json (PASS 判定时调用; 写完必须 git add + commit)。

    upstream_paths: repo 相对路径可迭代 — 上游 ledger / success_report / 协议快照 /
    模型冻结件 / 输入 manifest。repo_root 缺省 = 本仓根 (gate 的上两级)。
    pin_class_paths: 可选 {类名: 路径} 覆盖四类必需件定位; 缺省按
    upstream 文件名匹配 → repo 默认路径 → campaign 目录解析, 解析不到即
    fail-closed 拒绝写 pins (裁定第6项七类必须齐, 不许生成缺类的钉死件)。
    """
    base = Path(base_dir)
    repo = Path(repo_root) if repo_root else Path(__file__).resolve().parent.parent
    proto = Path(protocol_path)
    if not proto.is_absolute():
        proto = repo / proto
    if not proto.exists():
        raise CampaignGateError(f"[pins] 协议文件不存在: {proto}")
    rc, out = _git(repo, ["rev-parse", "HEAD"])
    if rc != 0:
        raise CampaignGateError(f"[pins] 无法取得 HEAD (fail-closed): {out[:200]}")
    head = out.strip().splitlines()[0].strip()
    up: dict = {}
    for rel in upstream_paths:
        rel = str(rel)
        fp = repo / rel
        if not fp.exists():
            raise CampaignGateError(f"[pins] 上游件不存在 fail-closed: {rel}")
        up[rel] = sha16_file(fp)
    # ── 四类必需件: 解析不到 / 不在仓库内 / 文件缺失 → fail-closed ──
    pc: dict = {}
    pc_sha: dict = {}
    for cls, tokens, defaults in _PIN_CLASS_RES:
        rel = _resolve_pin_class(cls, tokens, defaults, base, repo, up, pin_class_paths)
        if rel is None:
            raise CampaignGateError(
                f"[pins] 必需 pin 类 {cls} 无对应文件 (upstream/默认路径/ "
                f"campaign 目录均无) fail-closed — 裁定第6项七类必须齐: {cls}")
        rp = Path(rel)
        if rp.is_absolute() or ".." in rp.parts:
            raise CampaignGateError(
                f"[pins] pin 类 {cls} 路径必须是仓库内相对路径 fail-closed: {rel!r}")
        fp = repo / rp
        if not fp.exists():
            raise CampaignGateError(
                f"[pins] 必需 pin 类 {cls} 文件不存在 fail-closed: {rel}")
        rel_posix = rp.as_posix()
        pc[cls] = rel_posix
        pc_sha[cls] = _sha256_file(fp)
        up.setdefault(rel_posix, sha16_file(fp))
    pins = {
        "campaign": base.name,
        "protocol_path": str(Path(protocol_path).as_posix()),
        "protocol_sha256": _sha256_file(proto),
        "git_commit": head,
        "upstream_sha16": up,
        "pin_classes": pc,
        "pin_classes_sha256": pc_sha,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if extra:
        pins.update(extra)
    out_p = base / "CAMPAIGN_PINS.json"
    out_p.write_text(json.dumps(pins, ensure_ascii=False, indent=1), encoding="utf-8")
    return out_p


def require_campaign_pass(base_dir, script: str = "", protocol_path=None,
                          repo_root=None) -> dict:
    """在任何下游副作用之前调用; 拒绝时抛 CampaignGateError(=RuntimeError)。"""
    base = Path(base_dir)
    repo = Path(repo_root) if repo_root else Path(__file__).resolve().parent.parent

    # ── 阶段1: 裁决语义 ──
    csp = base / "CAMPAIGN_STATUS.json"
    if not csp.exists():
        raise CampaignGateError(
            f"[gate] CAMPAIGN_STATUS.json 缺失 fail-closed: {csp} ({script})")
    try:
        st = json.loads(csp.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CampaignGateError(
            f"[gate] CAMPAIGN_STATUS.json 解析失败 fail-closed: {exc} ({script})") from exc
    verdict = st.get("verdict")
    if verdict != "PASS":
        raise CampaignGateError(
            f"[gate] campaign 裁决非 PASS (verdict={verdict!r}) — 无效 campaign 不得"
            f"产出任何 select/outer/selector/stats/portfolio 正式产物 (审计 P0-1/P0-2) "
            f"({script})")
    camp = st.get("campaign")
    if camp != base.name:
        raise CampaignGateError(
            f"[gate] campaign id 与运行目录不一致: {camp!r} vs {base.name!r} ({script})")
    if not (base / "protocol_snapshot.json").exists():
        raise CampaignGateError(
            f"[gate] protocol_snapshot.json 缺失 — 预注册协议快照不在场 fail-closed "
            f"({script})")

    # ── 阶段2: SHA 钉死 (复审 B 项) ──
    pins_p = base / "CAMPAIGN_PINS.json"
    if not pins_p.exists():
        raise CampaignGateError(
            f"[gate] CAMPAIGN_PINS.json 缺失 — 未做 SHA 钉死, 不得启动下游 fail-closed "
            f"(审计 B: PASS+空快照+可换上游) ({script})")
    try:
        pins = json.loads(pins_p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CampaignGateError(
            f"[gate] CAMPAIGN_PINS.json 解析失败 fail-closed: {exc} ({script})") from exc
    missing = [k for k in _REQUIRED_PIN_KEYS if k not in pins]
    if missing:
        raise CampaignGateError(
            f"[gate] pins 缺必需字段 {missing} fail-closed ({script})")
    gc = str(pins["git_commit"])
    if len(gc) != 40 or any(c not in "0123456789abcdef" for c in gc.lower()):
        raise CampaignGateError(
            f"[gate] pins.git_commit 非 40-hex: {gc!r} fail-closed ({script})")

    # 规则6: 协议 sha256
    proto_rel = str(pins["protocol_path"])
    proto_fp = repo / proto_rel
    if not proto_fp.exists():
        raise CampaignGateError(
            f"[gate] 钉死协议文件不存在 fail-closed: {proto_rel} ({script})")
    live_sha = _sha256_file(proto_fp)
    if live_sha != str(pins["protocol_sha256"]):
        raise CampaignGateError(
            f"[gate] 协议 sha256 与钉死值不一致 (live={live_sha[:16]}… "
            f"pin={str(pins['protocol_sha256'])[:16]}…) — 换协议 fail-closed ({script})")
    if protocol_path is not None:
        want = Path(protocol_path)
        if not want.is_absolute():
            want = repo / want
        if want.resolve() != proto_fp.resolve():
            raise CampaignGateError(
                f"[gate] 调用方协议 {want} 与 pins 钉死协议 {proto_fp} 不同一 fail-closed "
                f"({script})")

    # 规则7: 上游逐件 sha16
    up = pins["upstream_sha16"]
    if not isinstance(up, dict) or not up:
        raise CampaignGateError(
            f"[gate] pins.upstream_sha16 为空/非 dict — 无上游锚 fail-closed ({script})")
    for rel, want16 in up.items():
        fp = repo / rel
        if not fp.exists():
            raise CampaignGateError(
                f"[gate] 上游钉死件缺失 fail-closed: {rel} ({script})")
        got16 = sha16_file(fp)
        if got16 != str(want16):
            raise CampaignGateError(
                f"[gate] 上游件 sha16 不一致: {rel} live={got16} pin={want16} "
                f"— 换 ledger/manifest/冻结件 fail-closed ({script})")

    # 规则7b: 四类必需件逐件重算 sha256 (裁定第6项)
    pc = pins.get("pin_classes")
    pcs = pins.get("pin_classes_sha256")
    if not isinstance(pc, dict) or not isinstance(pcs, dict):
        raise CampaignGateError(
            f"[gate] pin_classes/pin_classes_sha256 非 dict fail-closed ({script})")
    for cls in _PIN_CLASSES:
        if cls not in pc or cls not in pcs:
            raise CampaignGateError(f"[gate] pins 缺必需 pin 类 {cls} fail-closed ({script})")
        rel = str(pc[cls])
        rp = Path(rel)
        if rp.is_absolute() or ".." in rp.parts:
            raise CampaignGateError(
                f"[gate] pin 类 {cls} 路径必须是仓库内相对路径 fail-closed: {rel!r} ({script})")
        fp = repo / rp
        if not fp.exists():
            raise CampaignGateError(
                f"[gate] pin 类 {cls} 文件缺失 fail-closed: {rel} ({script})")
        live = _sha256_file(fp)
        if live != str(pcs[cls]):
            raise CampaignGateError(
                f"[gate] pin 类 {cls} sha256 不一致 (live={live[:16]}… "
                f"pin={str(pcs[cls])[:16]}…) — 换 model_freeze/manifest/"
                f"依赖锁 fail-closed ({script})")

    # 规则8: pins 已入 git 且干净 (内容==HEAD)
    try:
        pins_rel = str(pins_p.relative_to(repo))
    except ValueError:
        pins_rel = str(pins_p)
    rc, out = _git(repo, ["ls-files", "--error-unmatch", pins_rel])
    if rc != 0:
        raise CampaignGateError(
            f"[gate] pins 未入 git (ls-files 拒绝) — 无 git 锚 fail-closed ({script})")
    rc, out = _git(repo, ["status", "--porcelain", "--", pins_rel])
    if out.strip():
        raise CampaignGateError(
            f"[gate] pins 工作区不干净 (改了未提交) fail-closed: {out.strip()[:200]} "
            f"({script})")

    # 规则9: git_commit 是 HEAD 祖先
    rc, out = _git(repo, ["merge-base", "--is-ancestor", gc, "HEAD"])
    if rc != 0:
        raise CampaignGateError(
            f"[gate] pins.git_commit 不是 HEAD 祖先 (rc={rc}) — 冻结点不在历史 "
            f"fail-closed ({script})")

    # 规则10: tracked 树干净 (换任何跟踪文件即拒)
    rc, out = _git(repo, ["status", "--porcelain"])
    dirty = [l for l in out.splitlines() if l.strip() and not l.startswith("??")]
    if dirty:
        raise CampaignGateError(
            f"[gate] tracked 树不干净 ({len(dirty)} 项) — 换源码/协议 fail-closed: "
            f"{dirty[:5]} ({script})")

    return st


__all__ = ["CampaignGateError", "require_campaign_pass", "write_campaign_pins",
           "sha16_file"]
