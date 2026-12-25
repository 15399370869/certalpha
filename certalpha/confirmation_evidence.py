"""Manifest-bound inputs for the formula confirmation worker.

Only JSON data is accepted; no arbitrary runner import, pickle or executable
evidence. Hashes bind artifacts, not their source authenticity or independence.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation_protocol import content_hash
from .full_pipeline_lookahead import _frame_hash

SCHEMA = "certalpha.strict-formula-evidence/v1"


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate evidence key: {key}")
        result[key] = value
    return result


def validate_search_population(campaign):
    """Check all registered attempts, including failures, within frozen scope.

    This cannot establish that experiments outside this registry never occurred.
    An unsuccessful/uncomputable attempt remains a member, blocking the relevant
    statistic rather than silently shrinking its denominator.
    """
    roster, records = campaign["roster"], campaign["records"]
    ids = roster["candidate_ids"]
    if not ids or len(ids) != len(set(ids)) or set(ids) != set(records):
        raise ValueError("冻结候选名单与全部试验记录不一致")
    if roster.get("sha256") != content_hash({k: v for k, v in roster.items() if k != "sha256"}):
        raise ValueError("候选名单哈希不符")
    events = campaign["registration_events"]
    registered = {}
    for event in events:
        ident = event["candidate_id"]
        stamp = pd.Timestamp(event["registered_at"])
        first_access = pd.Timestamp(event["first_evaluation_at"])
        if pd.isna(stamp) or pd.isna(first_access) or stamp >= first_access:
            raise ValueError("候选登记必须早于首次评价；不接受事后补登记")
        if ident in registered:
            raise ValueError("试验登记重复")
        registered[ident] = event
    if set(registered) != set(ids):
        raise ValueError("遗漏已登记尝试或加入未登记候选")
    for ident, rec in records.items():
        if rec.get("direction") not in (-1, 1) or type(rec.get("direction")) is not int:
            raise ValueError("每个试验必须冻结方向")
        if registered[ident].get("direction") != rec["direction"]:
            raise ValueError("试验方向与事前登记不一致")
    return {"status": "pass", "n_registered": len(ids),
            "scope": "complete within supplied frozen registry; external search not attested"}


def load_confirmation_evidence(contract, root):
    ref = contract.get("strict_evidence") or {}
    relative = Path(str(ref.get("path", "")).replace("\\", "/"))
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not ref.get("path") or relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root):
        raise ValueError("缺项目内冻结 strict_evidence.path；需逐字段可得时点、完整试验集合及原始账本")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref.get("sha256"):
        raise ValueError("严格确认证据包 SHA256 不符")
    def bad_number(value):
        raise ValueError(f"non-finite JSON literal: {value}")
    body = json.loads(raw.decode("utf-8"), object_pairs_hook=_object, parse_constant=bad_number)
    if body.get("schema") != SCHEMA:
        raise ValueError("不支持的严格确认证据包版本")
    direction = contract.get("expected_sign")
    if type(direction) is not int or direction not in (-1, 1):
        raise ValueError("合同 expected_sign 必须是事前冻结的 +1 或 -1")
    if body.get("expression") != contract["expression"] or body.get("direction") != direction:
        raise ValueError("证据包的表达式或方向与冻结合同不符")
    if contract.get("model", "formula_dsl") not in (None, "", "formula_dsl"):
        raise ValueError("本适配器只覆盖公式因子，不能替代 D2/其他模型训练回放")
    campaign = body["campaign"]
    if campaign.get("target") != str(contract.get("factor_id") or contract.get("hyp_id") or ""):
        raise ValueError("证据包目标候选与冻结合同不符")
    validate_search_population(campaign)
    # This is development evidence. Reading it must not reveal holdout results.
    from .holdout import DEFAULT_HOLDOUT_START
    for dates in (campaign["roster"]["dates"], campaign["roster"].get("ic_dates", campaign["roster"]["dates"])):
        ix = pd.DatetimeIndex(dates)
        if not len(ix) or ix.hasnans or ix.has_duplicates or not ix.is_monotonic_increasing or ix.max() >= pd.Timestamp(DEFAULT_HOLDOUT_START):
            raise ValueError("候选集合必须完整位于开发区间，禁止提前导入封存区间结果")
    for key in ("input_available_at", "input_version_ids", "decision_times"):
        if key not in body.get("temporal", {}):
            raise ValueError(f"缺真实来源时点台账 temporal.{key}")
    return body


def temporal_tables(evidence, panel):
    if evidence.get("panel_sha256") != _frame_hash(panel):
        raise ValueError("时点证据包与实际行情面板不一致")
    temporal = evidence["temporal"]
    def frame(key):
        raw = temporal[key]
        ix = pd.DatetimeIndex(raw["index"])
        cols = pd.MultiIndex.from_tuples([tuple(c) for c in raw["columns"]])
        out = pd.DataFrame(raw["data"], index=ix, columns=cols)
        if not out.index.equals(panel.index) or not out.columns.equals(panel.columns):
            raise ValueError(f"{key} 未完整覆盖实际面板，禁止自动补齐或裁剪")
        return out
    available, versions = frame("input_available_at"), frame("input_version_ids")
    decisions = pd.Series(temporal["decision_times"])
    decisions.index = pd.DatetimeIndex(decisions.index)
    if not decisions.index.equals(panel.index):
        raise ValueError("逐日决策时点未完整覆盖面板")
    for i, date in enumerate(panel.index):
        decision = pd.Timestamp(decisions.iloc[i])
        if pd.isna(decision) or decision.normalize() != date.normalize():
            raise ValueError("决策时点不合法")
        for j in np.flatnonzero(panel.iloc[i].notna().to_numpy()):
            stamp, version = pd.Timestamp(available.iat[i, j]), versions.iat[i, j]
            if pd.isna(stamp) or stamp > decision or not isinstance(version, str) or not version.strip():
                raise ValueError("有字段在当日决策后才可得，或缺历史版本身份；不得伪造发布时间")
    return available, versions, decisions
