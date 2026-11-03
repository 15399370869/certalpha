# -*- coding: utf-8 -*-
"""E5 fusion 只读 sidecar — 对 fusion 冻结件的零写旁证记录.

纪律:
  * 只读: 读 PREFLIGHT_V2_LATEST.json 与 STATE.json 各一次, 哈希在读前读后
    各算一次必须相等 (读期间被改动 → fail-closed 抛出);
  * 目录快照: 读前后 (文件名, 字节数, mtime_ns) 全序比对, 任何变化 → 抛出;
  * 零写: 本模块不含任何对 fusion 目录的写调用 (mkdir/open-w/remove);
  * fail-closed: 任一文件缺失/不可读/非合法 JSON → 抛出, 不产半成品 sidecar;
  * 无时间戳: 输出字节确定 (同输入 → 同输出), 供 joint preflight 绑定与
    两次独立运行 bitwise 比对。

用法: build_readonly_sidecar(fusion_dir) -> dict
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

__all__ = ["build_readonly_sidecar", "FUSION_FILES"]

FUSION_FILES = ("PREFLIGHT_V2_LATEST.json", "STATE.json")

_PREFLIGHT_CAPTURE = ("schema_version", "generated_utc", "overall", "n_red", "note")
_STATE_CAPTURE = ("schema_version", "stage", "updated", "updated_utc",
                  "prereg_sha256", "a8_budget", "awaiting_user_ruling")


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _snapshot(d: Path) -> tuple:
    """(文件名, 字节数, mtime_ns) 全序快照 — atime 不入比对 (读本身会动 atime)。"""
    return tuple(sorted(
        (p.name, p.stat().st_size, p.stat().st_mtime_ns)
        for p in d.iterdir() if p.is_file()))


def build_readonly_sidecar(fusion_dir: Path) -> dict[str, Any]:
    """读 fusion 冻结件 → sidecar 记录; 任何非只读迹象 fail-closed 抛出。"""
    d = Path(fusion_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"fusion 目录不存在: {d}")
    missing = [n for n in FUSION_FILES if not (d / n).is_file()]
    if missing:
        raise FileNotFoundError(f"fusion 冻结件缺失: {missing}")

    snap_before = _snapshot(d)
    hash_before = {n: _sha256(d / n) for n in FUSION_FILES}
    blobs = {n: (d / n).read_bytes() for n in FUSION_FILES}
    hash_after = {n: _sha256(d / n) for n in FUSION_FILES}
    snap_after = _snapshot(d)

    if hash_before != hash_after:
        raise RuntimeError(f"读前后哈希漂移 (读期间被改动): "
                           f"{hash_before} != {hash_after}")
    if snap_before != snap_after:
        raise RuntimeError("读前后目录快照不符 (fusion 目录被改动)")

    parsed: dict[str, dict] = {}
    for n, blob in blobs.items():
        try:
            parsed[n] = json.loads(blob.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError(f"fusion 件非合法 JSON: {n}: {exc!r}") from exc

    pf = parsed["PREFLIGHT_V2_LATEST.json"]
    st = parsed["STATE.json"]
    gate_states = {}
    for g in (pf.get("gates") or []):
        gid = g.get("id")
        if gid:
            gate_states[gid] = g.get("state")

    sidecar: dict[str, Any] = {
        "schema": "fusion-readonly-sidecar-v1",
        "access": "read-only",
        "writes_to_fusion": 0,
        "files": {n: {"sha256": hash_before[n], "bytes": len(blobs[n])}
                  for n in FUSION_FILES},
        "hash_stable_before_after": True,
        "dir_snapshot_unchanged": True,
        "captured": {
            "preflight": {k: pf.get(k) for k in _PREFLIGHT_CAPTURE
                          if k in pf} | {"gate_states": gate_states},
            "state": {k: st.get(k) for k in _STATE_CAPTURE if k in st},
        },
        "note": ("只读旁证: 本 sidecar 仅记录读取时点的 fusion 冻结件哈希与"
                 "关键状态, 不构成对 fusion 结果的任何变更或重新判定; "
                 "G16 RED / holdout/final SEALED / 五项授权未获批等状态"
                 "以 fusion 原件为准。"),
    }
    return sidecar
