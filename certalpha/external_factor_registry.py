"""Static, non-executing import of public factor formula semantics.

External Python is treated as text.  The importer permits ``ast.parse`` and
``ast.literal_eval`` of literal dictionaries only; it never imports, evals,
execs, or invokes upstream code.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .evaluation_protocol import content_hash
from .factor_search.canonicalize import semantic_identity
from .factor_search.static_checks import static_check
from .orchestrator import _OPERATOR_FUNCS


SCHEMA_VERSION = "certalpha-external-factor-source-card/1.0.0"
FIELD_MAP = {
    "open": "open", "high": "high", "low": "low", "close": "close",
    "volume": "volume", "amount": "amount",
}
FUNCTION_MAP = {
    "Ref": "delay", "Mean": "ts_mean", "Std": "ts_std", "Sum": "ts_sum",
    "Max": "ts_max", "Min": "ts_min", "Quantile": "ts_quantile",
    "Corr": "corr", "Abs": "abs", "Resi": "resi", "Rsquare": "rsquare",
    "IdxMax": "idx_max", "IdxMin": "idx_min", "WMA": "wma",
    # Qlib Rank(x, window) is a rolling time-series rank, not CertAlpha rank(x).
    "Rank": "ts_rank",
}
UNSUPPORTED_FUNCTIONS = {"Greater", "Less", "Log", "Slope"}
_PRICE = {"open", "high", "low", "close"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def extract_literal_catalog(path: Path, names: Iterable[str]) -> dict[str, dict[str, str]]:
    """Extract literal dict assignments from upstream source without executing it."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    wanted = set(names)
    found: dict[str, dict[str, str]] = {}
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        target_names = [x.id for x in targets if isinstance(x, ast.Name)]
        selected = next((x for x in target_names if x in wanted), None)
        if selected is None:
            continue
        value = ast.literal_eval(node.value)
        if not isinstance(value, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
            raise ValueError(f"{selected} is not a literal str-to-str dictionary")
        found[selected] = value
    missing = wanted - set(found)
    if missing:
        raise ValueError(f"literal catalogs not found: {sorted(missing)}")
    return found


class _Translate(ast.NodeTransformer):
    def visit_Name(self, node: ast.Name):  # noqa: N802
        if node.id.startswith("FIELD_"):
            source = node.id[6:].lower()
            return ast.copy_location(ast.Name(id=FIELD_MAP.get(source, source),
                                              ctx=ast.Load()), node)
        return node

    def visit_Call(self, node: ast.Call):  # noqa: N802
        node = self.generic_visit(node)
        if not isinstance(node.func, ast.Name):
            return node
        name = node.func.id
        if name in FUNCTION_MAP:
            node.func.id = FUNCTION_MAP[name]
        return node


def _prepare_qlib_expression(expression: str) -> str:
    return re.sub(r"\$([A-Za-z_][A-Za-z0-9_]*)", r"FIELD_\1", expression)


def _names(tree: ast.AST) -> tuple[set[str], set[str]]:
    calls = {n.func.id for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - calls
    return calls, names


def _window_checks(tree: ast.AST) -> list[str]:
    issues: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id == "delay":
            if len(node.args) != 2 or not isinstance(node.args[1], ast.Constant):
                issues.append("delay_requires_literal_lag")
            elif isinstance(node.args[1].value, bool) or float(node.args[1].value) < 0:
                issues.append("future_or_invalid_delay")
        if node.func.id in (_OPERATOR_FUNCS - {"rank", "abs", "sign", "clip", "delay"}):
            numeric = [a.value for a in node.args[1:] if isinstance(a, ast.Constant)
                       and isinstance(a.value, (int, float)) and not isinstance(a.value, bool)]
            if not numeric or float(numeric[0]) <= 0:
                issues.append(f"{node.func.id}_requires_positive_window")
    return issues


def _dimension(node: ast.AST) -> str:
    if isinstance(node, ast.Constant):
        return "dimensionless"
    if isinstance(node, ast.Name):
        if node.id in _PRICE:
            return "price"
        if node.id == "volume":
            return "volume"
        if node.id == "amount":
            return "currency"
        return "unknown"
    if isinstance(node, ast.UnaryOp):
        return _dimension(node.operand)
    if isinstance(node, ast.BinOp):
        left, right = _dimension(node.left), _dimension(node.right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return left if left == right else "unit_mismatch"
        if isinstance(node.op, ast.Div):
            return "dimensionless" if left == right else f"{left}/{right}"
        if isinstance(node.op, ast.Mult):
            if left == "dimensionless":
                return right
            if right == "dimensionless":
                return left
            return f"{left}*{right}"
        return "unknown"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in {"rank", "ts_rank", "corr", "rsquare", "idx_max", "idx_min"}:
            return "dimensionless"
        if node.args:
            return _dimension(node.args[0])
    return "unknown"


def translate_qlib_expression(expression: str) -> dict[str, Any]:
    """Translate Qlib formula syntax to the CertAlpha DSL, preserving failures."""
    issues: list[str] = []
    notes = [
        "Qlib fields were mapped to CSMAR prepared panels; no upstream code was executed.",
        "Qlib Rank(x,n) was mapped to CertAlpha ts_rank(x,n), not cross-sectional rank(x).",
        "JQData semantics were not assumed equivalent; this candidate is bound to CSMAR replay only.",
    ]
    try:
        source_tree = ast.parse(_prepare_qlib_expression(expression), mode="eval")
    except SyntaxError as exc:
        return {"status": "TRANSLATION_BLOCKED", "translated_expression": None,
                "checks": {"ast_parse": False}, "issues": [f"source_syntax:{exc.msg}"],
                "translation_notes": notes}
    source_calls, source_fields = _names(source_tree)
    unsupported = sorted(source_calls & UNSUPPORTED_FUNCTIONS)
    if unsupported:
        issues.append("unsupported_source_functions:" + ",".join(unsupported))
    translated_tree = _Translate().visit(source_tree)
    ast.fix_missing_locations(translated_tree)
    translated = ast.unparse(translated_tree)
    calls, fields = _names(translated_tree)
    bad_calls = sorted(calls - _OPERATOR_FUNCS)
    bad_fields = sorted(fields - set(FIELD_MAP.values()))
    if bad_calls:
        issues.append("operator_whitelist:" + ",".join(bad_calls))
    if bad_fields:
        issues.append("field_whitelist:" + ",".join(bad_fields))
    issues.extend(_window_checks(translated_tree))
    unit = _dimension(translated_tree.body)
    if "unit_mismatch" in unit:
        issues.append("unit_dimension_mismatch")
    static = static_check(translated)
    if not static.get("ok"):
        issues.append("certalpha_static:" + str(static.get("reason")))
    required_fields = sorted(fields & set(FIELD_MAP.values()))
    checks = {
        "ast_parse": True,
        "operator_whitelist": not bad_calls,
        "field_whitelist": not bad_fields,
        "future_function": not any("future" in x for x in issues),
        "time_semantics": not _window_checks(translated_tree),
        "unit_dimension": unit,
        "division_guard": bool(static.get("ok") or
                               "分母" not in str(static.get("reason"))),
        "data_source_mapping": {f: f"CSMAR prepared panel:{f}" for f in required_fields},
        "certalpha_static": static,
    }
    return {
        "status": "TRANSLATABLE" if not issues else "TRANSLATION_BLOCKED",
        "translated_expression": translated,
        "required_fields": required_fields,
        "source_fields": sorted(x[6:].lower() for x in source_fields if x.startswith("FIELD_")),
        "checks": checks,
        "issues": sorted(set(issues)),
        "translation_notes": notes,
    }


@dataclass(frozen=True)
class SourceDescriptor:
    library: str
    repository_url: str
    commit: str
    source_relpath: str
    license_id: str
    license_relpath: str
    extraction_method: str


def make_source_card(*, descriptor: SourceDescriptor, source_file: Path,
                     license_file: Path, catalog: str, upstream_name: str,
                     expression: str, family: str = "unclassified") -> dict[str, Any]:
    translated = translate_qlib_expression(expression)
    slug = re.sub(r"[^a-z0-9]+", "_", upstream_name.lower()).strip("_")
    candidate_id = f"github_{descriptor.library}_{catalog.lower()}_{slug}"
    normalized = translated.get("translated_expression")
    identity = None
    if translated["status"] == "TRANSLATABLE" and normalized:
        try:
            identity = semantic_identity(str(normalized))
        except ValueError as exc:
            translated["status"] = "TRANSLATION_BLOCKED"
            translated["issues"].append(f"semantic_identity:{type(exc).__name__}")
    candidate = {
        "candidate_id": candidate_id,
        "source_status": "EXTERNAL_UNVERIFIED",
        "family": family,
        "expression": normalized,
        "direction": 1,
        "required_fields": translated.get("required_fields", []),
        "signal_time": "after_close",
        "entry_time": "t+1_open",
        "holding_period": 5,
        "hypothesis": "External formula semantics; economic hypothesis must be registered before research promotion.",
        "failure_conditions": [],
        "translation_notes": translated["translation_notes"],
        "library_roles": ["candidate", "baseline", "duplicate_detection", "search_seed"],
    }
    body = {
        "schema_version": SCHEMA_VERSION,
        "candidate": candidate,
        "import_status": translated["status"],
        "source": {
            **descriptor.__dict__, "catalog": catalog, "upstream_name": upstream_name,
            "source_sha256": sha256_file(source_file),
            "license_sha256": sha256_file(license_file),
            "license_notice_preserved": True,
        },
        "original_expression": expression,
        "translated_expression": normalized,
        "translation": translated,
        "semantic_identity": identity,
        "execution_policy": "formula_semantics_only; external code execution and import forbidden",
        "claim_boundary": (
            "Catalog candidate only. Source availability, translation and diversity do not "
            "establish economic validity or predictive value."),
    }
    return {**body, "source_card_sha256": content_hash(body)}


def write_cards(cards: Iterable[Mapping[str, Any]], root: Path) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, Any]] = []
    for card in cards:
        candidate_id = str(card["candidate"]["candidate_id"])
        path = root / f"{candidate_id}.json"
        payload = json.dumps(card, ensure_ascii=False, sort_keys=True, indent=2)
        path.write_text(payload, encoding="utf-8")
        index.append({
            "candidate_id": candidate_id,
            "import_status": card["import_status"],
            "source_card_sha256": card["source_card_sha256"],
            "expression_hash": ((card.get("semantic_identity") or {}).get("exact_hash")),
            "rank_semantic_hash": ((card.get("semantic_identity") or {}).get("rank_semantic_hash")),
            "path": path.name,
        })
    index.sort(key=lambda x: x["candidate_id"])
    out = {"schema_version": "certalpha-external-factor-index/1.0.0",
           "count": len(index), "items": index}
    out["index_sha256"] = content_hash(out)
    (root / "index.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    return out


__all__ = [
    "SourceDescriptor", "extract_literal_catalog", "make_source_card",
    "translate_qlib_expression", "write_cards",
]
