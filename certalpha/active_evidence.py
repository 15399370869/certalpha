"""Single source of truth for evidence eligibility and public claims.

The registry deliberately contains active and non-active records.  A record is
eligible for current claims only when its status is ``ACTIVE``.  Historical,
revoked and superseded artifacts remain visible for audit, but they are
excluded from completion figures, leaderboards, homepage results, defence
numbers and confirmation contracts.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = "1.0.0"
STATUSES = frozenset({"ACTIVE", "HISTORICAL", "REVOKED", "SUPERSEDED"})
CURRENT_STATUS = "ACTIVE"
REQUIRED_ENTRY_FIELDS = frozenset({
    "evidence_id",
    "status",
    "data_source",
    "protocol_ref",
    "code_sha256",
    "data_sha256",
    "artifact_sha256",
    "claim_boundary",
    "superseded_by",
})
PUBLICATION_FLAGS = (
    "counts_toward_completion",
    "include_in_model_leaderboard",
    "include_in_homepage",
    "include_in_defense",
)
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = (
    _ROOT / "profiles" / "pku_certalpha" / "active_evidence_registry_v1.json"
)


class EvidenceRegistryError(ValueError):
    """The evidence registry or a requested evidence reference is invalid."""


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_artifact(root: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise EvidenceRegistryError("artifact_path 必须是项目内相对路径")
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise EvidenceRegistryError("artifact_path 禁止绝对路径或目录穿越")
    target = (root / candidate).resolve()
    if not target.is_relative_to(root.resolve()):
        raise EvidenceRegistryError("artifact_path 越出项目根")
    return target


def _validate_sha(value: Any, *, field: str, allow_missing: bool) -> None:
    if value is None and allow_missing:
        return
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        suffix = "（非活动历史记录可为 null）" if allow_missing else ""
        raise EvidenceRegistryError(f"{field} 必须是 64 位小写 SHA-256{suffix}")


def load_registry(
    path: str | Path | None = None,
    *,
    project_root: str | Path | None = None,
    verify_artifacts: bool = True,
) -> dict[str, Any]:
    """Read and fail-closed validate the single evidence registry.

    ``ACTIVE`` records require complete code/data/artifact hashes.  Non-active
    records may use ``null`` for a historical code or data hash that was never
    preserved, but the field must remain present and the retained artifact is
    always byte-verified.
    """
    registry_path = Path(path or DEFAULT_REGISTRY)
    root = Path(project_root or _ROOT).resolve()
    try:
        payload = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceRegistryError(
            f"活动证据注册表不可读: {type(exc).__name__}"
        ) from None
    if not isinstance(payload, dict):
        raise EvidenceRegistryError("活动证据注册表必须是 JSON object")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise EvidenceRegistryError("活动证据注册表 schema_version 不支持")
    if not str(payload.get("registry_id") or "").strip():
        raise EvidenceRegistryError("registry_id 缺失")
    if not str(payload.get("registry_version") or "").strip():
        raise EvidenceRegistryError("registry_version 缺失")
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise EvidenceRegistryError("entries 必须是非空数组")

    ids: set[str] = set()
    for index, entry in enumerate(entries):
        prefix = f"entries[{index}]"
        if not isinstance(entry, dict):
            raise EvidenceRegistryError(f"{prefix} 必须是 object")
        missing = sorted(REQUIRED_ENTRY_FIELDS - set(entry))
        if missing:
            raise EvidenceRegistryError(f"{prefix} 缺字段: {missing}")
        evidence_id = str(entry.get("evidence_id") or "").strip()
        if not evidence_id or evidence_id in ids:
            raise EvidenceRegistryError(f"{prefix}.evidence_id 为空或重复")
        ids.add(evidence_id)
        status = entry.get("status")
        if status == CURRENT_STATUS and (
            evidence_id == "csmar-dual-isolation-ridge-v2"
            or Path(str(entry.get("protocol_ref"))).name.startswith("dual_isolation_")
            or Path(str(entry.get("protocol_ref"))).name == "candidate_isolation_campaign_v1.json"
        ):
            raise EvidenceRegistryError("DUAL_ISOLATION_RETIRED: 旧协议证据只能用于历史核验")
        if status not in STATUSES:
            raise EvidenceRegistryError(f"{prefix}.status 非法: {status}")
        for field in ("data_source", "protocol_ref", "claim_boundary"):
            if not str(entry.get(field) or "").strip():
                raise EvidenceRegistryError(f"{prefix}.{field} 不能为空")
        allow_missing = status != CURRENT_STATUS
        _validate_sha(entry.get("code_sha256"), field=f"{prefix}.code_sha256",
                      allow_missing=allow_missing)
        _validate_sha(entry.get("data_sha256"), field=f"{prefix}.data_sha256",
                      allow_missing=allow_missing)
        _validate_sha(entry.get("artifact_sha256"),
                      field=f"{prefix}.artifact_sha256", allow_missing=False)
        superseded_by = entry.get("superseded_by")
        if superseded_by is not None and not str(superseded_by).strip():
            raise EvidenceRegistryError(f"{prefix}.superseded_by 非法")
        if status == CURRENT_STATUS and superseded_by is not None:
            raise EvidenceRegistryError("ACTIVE 证据不能同时声明 superseded_by")
        for flag in PUBLICATION_FLAGS:
            value = entry.get(flag, False)
            if type(value) is not bool:
                raise EvidenceRegistryError(f"{prefix}.{flag} 必须为 bool")
            if status != CURRENT_STATUS and value:
                raise EvidenceRegistryError(
                    f"{prefix}.{flag}: 非 ACTIVE 证据禁止进入当前成果出口"
                )
        artifact = _relative_artifact(root, entry.get("artifact_path"))
        # There is no format-only escape hatch for activity/confirmation.
        if status == CURRENT_STATUS and not verify_artifacts:
            raise EvidenceRegistryError("ACTIVE 证据禁止跳过实际字节校验")
        if verify_artifacts:
            if not artifact.is_file():
                raise EvidenceRegistryError(
                    f"{prefix}.artifact_path 不存在: {entry.get('artifact_path')}"
                )
            actual = _sha256_file(artifact)
            if actual != entry["artifact_sha256"]:
                raise EvidenceRegistryError(
                    f"{prefix}.artifact_sha256 与实际字节不符"
                )
        if status == CURRENT_STATUS or entry.get("integrity_binding") is not None:
            from .evidence_binding import verify_binding
            try:
                verify_binding(entry, root)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                raise EvidenceRegistryError(f"{prefix} 输入绑定核验失败: {exc}") from exc

    for index, entry in enumerate(entries):
        successor = entry.get("superseded_by")
        if successor is not None and successor not in ids:
            raise EvidenceRegistryError(
                f"entries[{index}].superseded_by 引用了未知 evidence_id"
            )
    return payload


def registry_summary(
    path: str | Path | None = None,
    *,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    payload = load_registry(path, project_root=project_root)
    entries = [dict(entry) for entry in payload["entries"]]
    active = [entry for entry in entries if entry["status"] == CURRENT_STATUS]
    completion_pool = [
        entry for entry in active if entry.get("counts_toward_completion", False)
    ]
    completed = [
        entry for entry in completion_pool
        if (entry.get("display") or {}).get("completion_state") == "COMPLETED"
    ]
    status_counts = {status: 0 for status in sorted(STATUSES)}
    for entry in entries:
        status_counts[entry["status"]] += 1
        entry["eligible_for_current_claims"] = entry["status"] == CURRENT_STATUS

    def published(flag: str) -> list[str]:
        return [
            entry["evidence_id"] for entry in active if entry.get(flag, False)
        ]

    has_active_d2 = any(
        entry.get("evidence_kind") == "D2_TEACHER_MODEL" for entry in active
    )
    has_active_d3 = any(
        entry.get("evidence_kind") == "D3_EXPLANATORY_DISTILLATION"
        for entry in active
    )
    notices: list[dict[str, str]] = []
    if not has_active_d2 and not has_active_d3:
        notices.append({
            "level": "critical",
            "code": "CSMAR_D2_D3_NOT_REBUILT",
            "message": (
                "旧 Task5 版本已撤销；CSMAR 新链尚未重新形成教师模型与"
                "解释蒸馏证据。"
            ),
        })

    return {
        "schema_version": payload["schema_version"],
        "registry_id": payload["registry_id"],
        "registry_version": payload["registry_version"],
        "updated_at": payload.get("updated_at"),
        "registry_hash": hashlib.sha256(_canonical(payload)).hexdigest(),
        "entries": entries,
        "status_counts": status_counts,
        "completion": {
            "active_completed": len(completed),
            "active_total": len(completion_pool),
            "rate": (len(completed) / len(completion_pool)
                     if completion_pool else None),
            "excluded_non_active": len(entries) - len(active),
        },
        "eligible_evidence_ids": [entry["evidence_id"] for entry in active],
        "model_leaderboard_evidence_ids": published(
            "include_in_model_leaderboard"),
        "homepage_evidence_ids": published("include_in_homepage"),
        "defense_evidence_ids": published("include_in_defense"),
        "notices": notices,
    }


def confirmation_evidence(
    contract: Mapping[str, Any],
    *,
    path: str | Path | None = None,
    project_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Resolve confirmation evidence references and reject non-active items."""
    refs = contract.get("evidence_refs")
    if refs is None:
        return []
    if not isinstance(refs, list) or any(
            not isinstance(value, str) or not value.strip() for value in refs):
        raise EvidenceRegistryError("evidence_refs 必须是非空字符串数组")
    if len(set(refs)) != len(refs):
        raise EvidenceRegistryError("evidence_refs 禁止重复")
    summary = registry_summary(path, project_root=project_root)
    by_id = {entry["evidence_id"]: entry for entry in summary["entries"]}
    resolved: list[dict[str, Any]] = []
    for evidence_id in refs:
        entry = by_id.get(evidence_id)
        if entry is None:
            raise EvidenceRegistryError(
                f"UNKNOWN_EVIDENCE: {evidence_id} 不在活动证据注册表"
            )
        if entry["status"] != CURRENT_STATUS:
            raise EvidenceRegistryError(
                f"INELIGIBLE_EVIDENCE: {evidence_id} status={entry['status']}，"
                "不可用于确证合同或当前结论"
            )
        resolved.append(entry)
    return resolved

