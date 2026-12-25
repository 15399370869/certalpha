# -*- coding: utf-8 -*-
"""C1/C2/C3 证据打包 — 原子发布与哈希绑定 (规格 §10 G10/G11).

G10 故障原子性: 先全量写入 .stage-<name> 暂存目录, 再单次 os.replace 整目录改名发布;
  中断只留暂存残件, 已发布视图零变更; 目标已存在且内容不同 → 拒绝覆盖 (零变更);
  同内容重跑 → "unchanged" 幂等; 残留暂存先清理再重建。
G11 证据绑定: manifest 记录 每个产物 + policy + code 的 sha256;
  verify() 现场重算任一被篡改 → 返回 issue 清单 (非空=fail-closed)。

manifest.json 自身不自哈希 (其防篡改由重跑比对/外置钉提供, 不在 G11 范围)。
全部路径相对化; 零网络、零DB、零未授权绝对路径 (M8)。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Mapping

EVIDENCE_SCHEMA = "execution-evidence-v1"


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)          # 同目录单文件原子替换


def publish_evidence(root: Path, name: str,
                     files: Mapping[str, bytes],
                     bindings: Mapping[str, str]) -> str:
    """原子发布一个证据包 (root/name/)。返回 "published" | "unchanged"。

    files: 相对路径 -> 字节; bindings: 名称 -> sha256 (policy/code/inputs 等现场钉)。
    """
    if not name or "/" in name or "\\" in name or name.startswith("."):
        raise ValueError(f"非法包名: {name!r}")
    if not files:
        raise ValueError("证据包不得为空")
    root = Path(root)
    final = root / name
    stage = root / f".stage-{name}"
    manifest = {
        "schema": EVIDENCE_SCHEMA,
        "name": name,
        "files": {rel: sha256_hex(blob) for rel, blob in sorted(files.items())},
        "bindings": dict(sorted(bindings.items())),
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True, ensure_ascii=True,
                                separators=(",", ":")).encode()

    if final.is_dir():                     # 已发布: 同内容幂等, 异内容拒改 (零变更)
        issues = _verify_dir(final, manifest_bytes)
        if issues:
            raise FileExistsError(
                f"证据包已存在且内容不同, 拒绝覆盖 (零变更): {final}: {issues[:3]}")
        return "unchanged"

    if stage.exists():                     # 清理上次中断残件 (G10 重跑)
        shutil.rmtree(stage)
    for rel, blob in sorted(files.items()):
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(dst, blob)
    _atomic_write(stage / "manifest.json", manifest_bytes)
    os.replace(stage, final)               # 目录级单次改名 = 整包发布
    return "published"


def verify_evidence(root: Path, name: str, *,
                    bindings: Mapping[str, str] | None = None,
                    ) -> list[str]:
    """校验证据包: 产物哈希 + 可选现场绑定 (policy/code/inputs 重算比对)。空清单=通过。"""
    final = Path(root) / name
    manifest_path = final / "manifest.json"
    if not manifest_path.is_file():
        return [f"manifest 缺失: {manifest_path}"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        return [f"manifest 不可解析: {exc}"]
    if manifest.get("schema") != EVIDENCE_SCHEMA:
        return [f"schema 外: {manifest.get('schema')!r}"]
    live = {rel: sha256_hex((final / rel).read_bytes())
            for rel in sorted(manifest.get("files", {}))}
    issues = _diff(manifest.get("files", {}), live, prefix="产物")
    if bindings is not None:
        issues += _diff(manifest.get("bindings", {}), dict(bindings), prefix="绑定")
    return issues


def _verify_dir(final: Path, manifest_bytes: bytes) -> list[str]:
    """与期望 manifest 比对包内现状 (publish 幂等判定用)。"""
    expected = json.loads(manifest_bytes.decode())
    got_path = final / "manifest.json"
    if not got_path.is_file():
        return ["manifest 缺失"]
    got = json.loads(got_path.read_text(encoding="utf-8"))
    issues: list[str] = []
    if got != expected:
        if got.get("files") != expected.get("files"):
            issues.append("manifest files 与期望不符")
        if got.get("bindings") != expected.get("bindings"):
            issues.append("manifest bindings 与期望不符")
        if got.get("schema") != expected.get("schema"):
            issues.append("manifest schema 与期望不符")
    live = {}
    for rel in sorted(expected.get("files", {})):
        p = final / rel
        if not p.is_file():
            issues.append(f"缺产物: {rel}")
        else:
            live[rel] = sha256_hex(p.read_bytes())
    issues += _diff(expected.get("files", {}), live, prefix="产物")
    return issues


def _diff(expected: Mapping[str, str], got: Mapping[str, str], prefix: str) -> list[str]:
    issues: list[str] = []
    for k in sorted(set(expected) | set(got)):
        if k not in got:
            issues.append(f"{prefix}缺: {k}")
        elif k not in expected:
            issues.append(f"{prefix}多: {k}")
        elif got[k] != expected[k]:
            issues.append(f"{prefix}哈希不匹配: {k}")
    return issues


__all__ = ["EVIDENCE_SCHEMA", "publish_evidence", "verify_evidence", "sha256_hex"]
