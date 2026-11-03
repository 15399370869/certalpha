# -*- coding: utf-8 -*-
"""Unified candidate identity for every factor search strategy.

The candidate is created *before* economic evaluation.  Its canonical identity,
lineage and generation method therefore cannot be rewritten by an evaluator or
by a favourable result.  Historic aliases (``canonical``/``canonical_hash``)
are emitted only for readers that predate this contract.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

from .canonicalize import canonicalize, semantic_identity
from .static_checks import complexity as expression_complexity
from .theory_policy import operator_family as infer_operator_family

PROTOCOL_PATH = (Path(__file__).resolve().parents[2] / "profiles" /
                 "pku_certalpha" / "unified_candidate_search_protocol_v1.json")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


@lru_cache(maxsize=1)
def load_candidate_search_protocol() -> dict[str, Any]:
    raw = PROTOCOL_PATH.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("status") != "registered":
        raise RuntimeError("unified candidate/search protocol is not registered")
    doc["_protocol_sha256"] = hashlib.sha256(raw).hexdigest()
    return doc


def candidate_contract_sha256() -> str:
    return str(load_candidate_search_protocol()["_protocol_sha256"])


def _jsonable_parameters(parameters: Mapping[str, Any]) -> dict[str, Any]:
    try:
        return json.loads(json.dumps(dict(parameters), sort_keys=True, default=str))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"parameters must be JSON serialisable: {exc}") from exc


def _operator_calls(expression: str) -> set[str]:
    tree = ast.parse(expression, mode="eval")
    return {n.func.id for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}


class _NumericClusterNormalizer(ast.NodeTransformer):
    def visit_Constant(self, node: ast.Constant):  # noqa: N802
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return ast.copy_location(ast.Constant(value=0), node)
        return node


def similarity_cluster_for(expression: str) -> str:
    """Cluster parameter variants and sign flips without claiming algebraic identity."""
    tree = ast.parse(expression, mode="eval")
    body = tree.body
    while isinstance(body, ast.UnaryOp) and isinstance(body.op, (ast.USub, ast.UAdd)):
        body = body.operand
    normal = _NumericClusterNormalizer().visit(ast.Expression(body=body))
    ast.fix_missing_locations(normal)
    cluster_canonical = canonicalize(ast.unparse(normal))
    digest = hashlib.sha256(cluster_canonical.encode("utf-8")).hexdigest()[:16]
    return f"sim_{digest}"


@dataclass(frozen=True)
class FactorCandidate:
    candidate_id: str
    expression: str
    canonical_expression: str
    ast_hash: str
    operator_family: str
    parameters: dict[str, Any]
    economic_hypothesis_id: str
    parent_candidates: list[str]
    generation_method: str
    complexity: int
    similarity_cluster: str

    @classmethod
    def create(
        cls,
        *,
        candidate_id: str,
        expression: str,
        parameters: Mapping[str, Any],
        economic_hypothesis_id: str,
        generation_method: str,
        operator_family: str | None = None,
        parent_candidates: Sequence[str] = (),
        complexity: int | None = None,
        similarity_cluster: str | None = None,
    ) -> "FactorCandidate":
        cid = str(candidate_id).strip()
        expr = str(expression).strip()
        hyp = str(economic_hypothesis_id).strip()
        method = str(generation_method).strip()
        protocol = load_candidate_search_protocol()
        allowed = set(protocol["candidate_contract"]["generation_methods"])
        if not cid:
            raise ValueError("candidate_id is required")
        if not expr:
            raise ValueError("expression is required")
        if not hyp:
            raise ValueError("economic_hypothesis_id is required")
        if method not in allowed:
            raise ValueError(f"unknown generation_method={method!r}; allowed={sorted(allowed)}")
        canonical = canonicalize(expr)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if not _HEX64.fullmatch(digest):  # defensive assertion around identity primitive
            raise RuntimeError("invalid AST identity digest")
        # Tournament selection may select the same parent twice.  Lineage is a
        # set of source candidates, so collapse duplicates deterministically.
        parents = list(dict.fromkeys(
            str(x).strip() for x in parent_candidates if str(x).strip()))
        if cid in parents:
            raise ValueError("candidate cannot be its own parent")
        tree = ast.parse(expr, mode="eval")
        cx = expression_complexity(tree) if complexity is None else int(complexity)
        if cx < 0:
            raise ValueError("complexity must be non-negative")
        derived_cluster = similarity_cluster_for(expr)
        if similarity_cluster is not None and str(similarity_cluster) != derived_cluster:
            raise ValueError("similarity_cluster must match the deterministic derivation")
        op_family = str(operator_family or infer_operator_family(_operator_calls(expr))).strip()
        if not op_family:
            raise ValueError("operator_family is required")
        return cls(
            candidate_id=cid,
            expression=expr,
            canonical_expression=canonical,
            ast_hash=digest,
            operator_family=op_family,
            parameters=_jsonable_parameters(parameters),
            economic_hypothesis_id=hyp,
            parent_candidates=parents,
            generation_method=method,
            complexity=cx,
            similarity_cluster=derived_cluster,
        )

    def to_dict(self) -> dict[str, Any]:
        doc = asdict(self)
        required = load_candidate_search_protocol()["candidate_contract"]["required_fields"]
        missing = [key for key in required if key not in doc]
        if missing:
            raise RuntimeError(f"candidate contract implementation missing fields: {missing}")
        return doc

    def to_ledger_record(self) -> dict[str, Any]:
        doc = self.to_dict()
        semantic = semantic_identity(self.expression)
        doc.update({
            "candidate_schema_version": "factor-candidate-v1",
            "candidate_contract_sha256": candidate_contract_sha256(),
            "dedup_schema_version": "semantic-dedup-v1",
            "algebraic_expression": semantic["algebraic_canonical"],
            "algebraic_hash": semantic["algebraic_hash"],
            "rank_semantic_expression": semantic["rank_semantic_canonical"],
            "rank_semantic_hash": semantic["rank_semantic_hash"],
            "rank_semantic_orientation": semantic["rank_semantic_orientation"],
            # Compatibility aliases.  New code must read canonical_expression/ast_hash.
            "canonical": self.canonical_expression,
            "canonical_hash": self.ast_hash[:16],
            "family_id": self.similarity_cluster,
            "params": json.dumps(self.parameters, ensure_ascii=False,
                                 sort_keys=True, default=str),
        })
        if 'trading_design' in self.parameters:
            from certalpha.trading_design import identity
            doc.update(identity(self.expression,self.parameters['trading_design']))
        return doc


def candidate_from_record(record: Mapping[str, Any], *, generation_method: str,
                          economic_hypothesis_id: str | None = None) -> FactorCandidate:
    """Adapter for AlphaScore/LLM/legacy rows into the same strict object."""
    parameters = record.get("parameters") or record.get("params") or {}
    if isinstance(parameters, str):
        try:
            parameters = json.loads(parameters)
        except json.JSONDecodeError as exc:
            raise ValueError("legacy params is not valid JSON") from exc
    if not isinstance(parameters, Mapping):
        raise ValueError("parameters must be an object")
    return FactorCandidate.create(
        candidate_id=str(record.get("candidate_id") or record.get("id") or ""),
        expression=str(record.get("expression") or record.get("formula") or ""),
        parameters=parameters,
        economic_hypothesis_id=str(
            economic_hypothesis_id or record.get("economic_hypothesis_id") or ""),
        generation_method=generation_method,
        operator_family=(str(record["operator_family"])
                         if record.get("operator_family") else None),
        parent_candidates=record.get("parent_candidates") or (),
        complexity=(int(record["complexity"])
                    if record.get("complexity") is not None else None),
    )


__all__ = [
    "FactorCandidate", "candidate_from_record", "candidate_contract_sha256",
    "load_candidate_search_protocol", "similarity_cluster_for",
]
