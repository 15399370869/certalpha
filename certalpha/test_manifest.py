# -*- coding: utf-8 -*-
"""C1 测试清单路径隔离 — 单一真相源 (closeout 方案 §6 CERTALPHA_TEST_MANIFEST_DIR).

设计决策
  1. 每个 checkout 写自己的清单目录: env 显式 > 本地默认
     ``<PKG_DIR>/.runtime/test-manifests/<repo_id>/<head>/``。
     绝不回退共享 ``data/manifests/test_count.json`` (共写事故根因: 两侧
     _paths.PROJECT_ROOT 均解析到父目录, 共享同一份 CACHE_DIR/manifests)。
  2. 路径校验 fail-closed: 拒绝 ``..`` 穿越; realpath 后必须落在当前
     checkout 批准运行时根 (PKG_DIR) 之内 — 指向另一 checkout 的目录直接拒绝
     (符号链接/junction 逃逸被 realpath 归一后同样拦截)。
  3. 证据身份: 清单 payload 内嵌 repo_root_hash/worktree_id/head_sha/dirty;
     读侧 validate() 用运行时重算值比对, 不符 = 不是本 checkout 的证据。
  4. 模式门: CERTALPHA_MODE ∈ {formal,ci,replay,preflight} 时未显式设置
     CERTALPHA_TEST_MANIFEST_DIR = 直接抛错 (formal 不允许隐式路径)。

接口
  resolve_dir(root=None, mode=None, create=True) -> Path
  repo_identity(root=None) -> dict
  build_payload(base: dict, root=None, started=None) -> dict   # run_all 用
  validate(path, root=None, strict_head=True) -> (payload|None, issues)
  mark_legacy(path, note) -> dict                              # 旧共享件退役标记
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

SCHEMA_VERSION = "test-manifest-v1"
KNOWN_SCHEMA = {SCHEMA_VERSION}
ENV_DIR = "CERTALPHA_TEST_MANIFEST_DIR"
ENV_MODE = "CERTALPHA_MODE"
FORMAL_MODES = {"formal", "ci", "replay", "preflight"}
REL_DEFAULT = Path(".runtime") / "test-manifests"


class TestManifestError(RuntimeError):
    """路径/模式 fail-closed 异常 — 调用方必须中止而非回退。"""


def _pkg_root() -> Path:
    # 本文件位于 <checkout>/certalpha/test_manifest.py → PKG 根 = 上一级
    return Path(__file__).resolve().parent.parent


def _git(root: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(root), *args],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return (r.stdout or "").strip()


def repo_identity(root: Path | None = None) -> dict:
    """checkout 身份 — repo_root_hash 由规范化根+common-dir 派生 (**不含 HEAD**)。

    分支名/HEAD 单独不足以区分同 commit 的多个 checkout, 故根路径 (realpath)
    是必选分量; 非 git 目录退化为纯路径哈希 (合成测试可用)。
    head 绑定**不并入**本哈希: 见下方 basis 注释 (P1-03 前置修复)。
    """
    rt = Path(os.path.realpath(root or _pkg_root()))
    common = _git(rt, "rev-parse", "--git-common-dir") or ""
    head = _git(rt, "rev-parse", "HEAD") or ""
    branch = _git(rt, "branch", "--show-current") or ""
    try:
        dirty_raw = _git(rt, "status", "--porcelain") or ""
    except Exception:  # noqa: BLE001 — 身份读取失败按 unknown 处理
        dirty_raw = ""
    # E2 dirty 政策: 测试运行必然改写的运行时噪音不计入 dirty (与
    # 回归总控噪音正则同政策), 单列 runtime_noise_paths
    # 供披露; 否则全量回归后的隔离清单恒 dirty=true。
    noise_re = re.compile(r"__pycache__|\.log$|catboost_info|\.venv|_r5_fixtures")
    lines = [l for l in dirty_raw.splitlines() if l.strip()]
    dirty_paths = [l for l in lines if not noise_re.search(l)]
    noise_paths = [l for l in lines if noise_re.search(l)]
    # P1-03 前置 (审计批七): 身份哈希**不得**并入 head —— 否则每一次提交都会把
    # 同一 checkout 的历史清单判成「跨 checkout 证据」(实测: 重签提交后旧清单报
    # repo_root_hash 漂移, 同时 _head_binding_tolerated=True, 自相矛盾), 使
    # validate() 里「code+inventory 双绑定同 ⇒ 容忍 head 漂移」这条登记提交
    # 容忍永不可达。跨 checkout 判定只需 根路径 + git-common-dir; head 绑定由
    # validate() 单独核 (双绑定 + 漂移报错)。旧格式清单 (basis 含 head) 会被
    # 判为漂移 —— 属预期: 它们不是本 checkout 当前身份下的证据。
    basis = f"{rt.as_posix().casefold()}|{common}"
    return {
        "repo_root": rt.as_posix(),
        "repo_root_hash": hashlib.sha256(basis.encode("utf-8")).hexdigest(),
        "worktree_id": hashlib.sha256(
            f"{rt.as_posix().casefold()}|{common}".encode("utf-8")).hexdigest()[:16],
        "head_sha": head or None,
        "branch": branch or None,
        "dirty": bool(dirty_paths),
        "runtime_noise_paths": noise_paths[:50],
        "dirty_paths": dirty_paths[:50],
        "git_common_dir": common or None,
    }


def _check_dir(raw: str, root: Path) -> Path:
    """env 路径校验: 无 .. 穿越 + realpath 落在批准根内。"""
    p = Path(raw)
    if ".." in p.parts or ".." in raw.replace("\\", "/").split("/"):
        raise TestManifestError(f"{ENV_DIR} 含 '..' 穿越: {raw!r}")
    if not p.is_absolute():
        p = root / p
    rp = Path(os.path.realpath(p))
    base = Path(os.path.realpath(root))
    if not (rp == base or base in rp.parents):
        raise TestManifestError(
            f"{ENV_DIR} 不属于当前 checkout 批准运行时根: {rp} ∉ {base} "
            "(跨 checkout 共写拒绝)")
    return rp


def resolve_dir(root: Path | None = None, mode: str | None = None,
                create: bool = True) -> Path:
    rt = Path(os.path.realpath(root or _pkg_root()))
    mode = (mode if mode is not None else os.environ.get(ENV_MODE, "")
            ).strip().lower()
    raw = os.environ.get(ENV_DIR, "").strip()
    if raw:
        d = _check_dir(raw, rt)
    else:
        if mode in FORMAL_MODES:
            raise TestManifestError(
                f"mode={mode} 未显式设置 {ENV_DIR} — 正式/CI/replay/preflight "
                "模式 fail-closed, 禁止隐式路径")
        ident = repo_identity(rt)
        head = (ident["head_sha"] or "nogit")[:12]
        d = rt / REL_DEFAULT / ident["repo_root_hash"][:16] / head
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def manifest_path(root: Path | None = None, mode: str | None = None,
                  create: bool = True) -> Path:
    return resolve_dir(root=root, mode=mode, create=create) / "test_count.json"


def build_payload(base: dict, root: Path | None = None,
                  started: str | None = None, command: str | None = None) -> dict:
    """run_all payload 增强: schema + 身份 + 时间窗 (6.2 最小 schema)。

    时间戳统一 UTC Z (修复 P1 双时区: started_at 由 run_all 传 UTC Z 而
    ended_at 曾为本地裸时间 — 现两者同源 time.gmtime)。"""
    ident = repo_identity(root)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    p = dict(base)
    p["schema_version"] = SCHEMA_VERSION
    p["repo_root_hash"] = ident["repo_root_hash"]
    p["worktree_id"] = ident["worktree_id"]
    p["head_sha"] = ident["head_sha"]
    p["branch"] = ident["branch"]
    p["dirty"] = ident["dirty"]
    p["dirty_paths"] = ident["dirty_paths"]
    p["runtime_noise_paths"] = ident["runtime_noise_paths"]
    p["started_at"] = started or now
    p["ended_at"] = now
    p["command"] = command or " ".join(["python", "tests/run_all.py"])
    return p


def live_bindings(root: Path | None = None) -> dict:
    """现场绑定 (供消费方独立核验清单内容, 语义不等同 validate 的容忍路径)。

    validate() 只在 head 漂移时才启用 code/inventory 双绑定 (容忍判定的前置条件);
    消费方若要求「不论 head 是否漂移, 绑定都必须对得上」, 应直接比对本函数返回值。

    code_manifest_hash      = 缓存值 (data/manifests latest 指针)
    code_manifest_hash_live = 现场重算 legacy 口径 (certalpha/*.py)
    code_cache_fresh        = 两者一致 (否则代码绑定建立在陈旧缓存上, 不得据以判绿)
    """
    rt = Path(os.path.realpath(root or _pkg_root()))
    ident = repo_identity(rt)
    from .manifests import code_hash_live, code_manifest_hash
    cached = code_manifest_hash()
    fresh = code_hash_live(rt / "certalpha")
    return {
        "head_sha": ident["head_sha"],
        "code_manifest_hash": cached,
        "code_manifest_hash_live": fresh,
        "code_cache_fresh": bool(cached) and cached == fresh,
        "inventory_sha256": _inventory_sha(rt),
    }


def _inventory_sha(root: Path) -> str | None:
    p = root / "tests" / "test_inventory.json"
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def _code_hash_current() -> str | None:
    try:
        from certalpha.manifests import code_manifest_hash
        return code_manifest_hash()
    except Exception:  # noqa: BLE001
        return None


def find_latest_manifest(root: Path | None = None) -> Path | None:
    """当前 head 目录首跑未产出时的回退: 扫本 checkout 隔离根下全部清单,
    取 mtime 最新者 — 是否可用由 validate 的身份+双绑定严裁, 此处只定位。"""
    root = Path(root) if root else _pkg_root()
    base = root / REL_DEFAULT
    if not base.is_dir():
        return None
    cands = [p for p in base.glob("*/*/test_count.json") if p.is_file()]
    if not cands:
        return None
    return max(cands, key=lambda p: p.stat().st_mtime)


def validate(path: Path, root: Path | None = None,
             strict_head: bool = True) -> tuple[dict | None, list[str]]:
    """读侧校验: schema 未知 fail-closed; 身份漂移 = 不是本 checkout 的证据。

    head 容忍 (C5b 注册提交容忍): head 标签漂移但 **代码与登记逐位同**
    (code_manifest_hash 与 inventory_sha256 双绑定均等于现场实算) → 不作
    漂移 (该提交只动登记/文档, 不动被证代码)。任一绑定不等 → 照常报漂移。
    """
    issues: list[str] = []
    p = Path(path)
    if not p.is_file():
        return None, [f"manifest 缺: {p}"]
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, [f"manifest 解析失败: {exc}"]
    sv = d.get("schema_version")
    if sv not in KNOWN_SCHEMA:
        issues.append(f"schema_version 未知 fail-closed: {sv!r} (legacy 快照不作"
                      "当前 HEAD 证明)")
        return d, issues
    root = Path(root) if root else _pkg_root()
    cur = repo_identity(root)
    if d.get("repo_root_hash") != cur["repo_root_hash"]:
        issues.append(
            f"repo_root_hash 漂移: manifest={d.get('repo_root_hash', '')[:16]}… "
            f"current={cur['repo_root_hash'][:16]}… — 跨 checkout 证据拒收")
    if strict_head and d.get("head_sha") and cur.get("head_sha") \
            and d["head_sha"] != cur["head_sha"]:
        from .manifests import code_hash_live
        _recorded = str(d.get("code_manifest_hash") or "")
        _live_now = code_hash_live(root / "certalpha")
        # V4-01: 新清单绑定现场口径; 旧清单为缓存口径 (legacy 容忍通道)。
        # 缓存失配时现场通道仍可核 → 陈旧缓存不冒充新版本验收证据。
        code_ok = bool(_recorded) and (_recorded == _live_now
                                       or _recorded == _code_hash_current())
        if code_ok:
            d["_code_binding_mode"] = ("live" if _recorded == _live_now
                                       else "cache-legacy")
        inv_ok = bool(d.get("inventory_sha256")) \
            and d["inventory_sha256"] == _inventory_sha(root)
        if code_ok and inv_ok:
            d["_head_binding_tolerated"] = True  # 仅登记/文档提交, 代码+登记同
        else:
            issues.append(
                f"head_sha 漂移: manifest={d['head_sha'][:12]} "
                f"current={cur['head_sha'][:12]} (code_ok={code_ok}, "
                f"inv_ok={inv_ok})")
    return d, issues


def mark_legacy(path: Path, note: str) -> dict:
    """旧共享件退役: 标记 legacy snapshot, 内嵌原 SHA + 最后来源, 保原字段。"""
    p = Path(path)
    raw = p.read_bytes()
    before = hashlib.sha256(raw).hexdigest()
    try:
        d = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        d = {"_raw_parse_failed": True}
    rec = {
        "legacy_snapshot": True,
        "legacy_note": note,
        "legacy_marked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                           time.gmtime()),
        "legacy_original_sha256": before,
        "legacy_last_source": {
            "generated_at": d.get("generated_at"),
            "files": d.get("files"), "passed": d.get("passed"),
            "total": d.get("total"),
        },
        "legacy_policy": "仅历史留档; 禁止作为当前 HEAD 测试证据 (closeout §6.3)",
    }
    out = dict(d)
    out.update(rec)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(tmp, p)
    after = hashlib.sha256(p.read_bytes()).hexdigest()
    return {"path": str(p), "before_sha256": before, "after_sha256": after,
            "record": rec}
