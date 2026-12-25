"""Bind resumable PKU predictions to their data, code and configuration."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _sha(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"运行绑定所需文件不存在: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_code_files(repo: Path) -> list[str]:
    files = sorted(p.relative_to(repo).as_posix() for p in (repo / "certalpha").rglob("*.py")
                   if "__pycache__" not in p.parts)
    if not files:
        raise RuntimeError("无法枚举 CertAlpha 包源码，拒绝建立运行绑定")
    return files


def run_binding(repo: Path, *, data_hash: str, protocol: Path,
                code_files: list[str], configuration: dict[str, Any],
                alpha_file: Path | None = None) -> str:
    """Return a deterministic full SHA-256; missing inputs fail closed."""
    if len(data_hash) != 64:
        raise ValueError("数据清单哈希无效，无法绑定运行")
    body = {"schema": "certalpha-pku-resume-binding-v1", "data_sha256": data_hash,
            "protocol_sha256": _sha(protocol),
            "code_sha256": {p: _sha(repo / p) for p in sorted(set(code_files))},
            "configuration": configuration,
            "alpha_sha256": _sha(alpha_file) if alpha_file else None}
    encoded = json.dumps(body, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_resume(ledger: list[dict], binding_for_entry) -> None:
    for entry in ledger:
        expected = binding_for_entry(entry)
        if entry.get("runtime_binding_sha256") != expected:
            raise RuntimeError("旧预测缺少当前数据、代码、协议和配置的完整绑定；请使用新的实验目录")


def verify_alpha_selection(selection: dict, *, data_hash: str, selection_code_hash: str,
                           label_protocol: str, selection_binding: str) -> None:
    expected = {"data_manifest_sha256": data_hash,
                "selection_code_sha256": selection_code_hash,
                "label_protocol": label_protocol, "selection_binding_sha256": selection_binding}
    if any(selection.get(key) != value for key, value in expected.items()):
        raise RuntimeError("Alpha 选集未绑定当前数据、筛选代码和标签协议；请在新实验目录重新选择")


def alpha_selection_binding(repo: Path, *, data_hash: str, fold: int) -> str:
    return run_binding(repo, data_hash=data_hash,
        protocol=repo / "profiles/pku_certalpha/ml_protocol_v1.2.json",
        code_files=[*package_code_files(repo), "scripts/pku_alpha_select.py", "requirements.lock",
                    "profiles/pku_certalpha/ml_protocol_v1.json",
                    "profiles/pku_certalpha/ml_protocol_v1.1.json"],
        configuration={"fold": int(fold), "phase": "alpha_selection"})
