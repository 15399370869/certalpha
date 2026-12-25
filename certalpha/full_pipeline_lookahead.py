"""Full-pipeline prefix replay and research-selection audit.

The older :mod:`certalpha.lookahead` detector proves only that one factor
function is prefix invariant.  This module deliberately uses a stronger
contract: the *same* callable must rebuild every material research stage from
the explicit input both with the complete history and with a prefix ending at
``as_of``.  A stage missing from either snapshot is not a pass.

The replay is black-box and works for any model family.  It does not pretend to
sandbox arbitrary Python I/O; production runners must still be executed in the
project's isolated, manifest-bound worker.  The report states that boundary.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .task_control import file_lock


REQUIRED_STAGES: tuple[str, ...] = (
    "raw_data",
    "universe",
    "cleaned",
    "filled",
    "winsorized",
    "standardized",
    "neutralized",
    "factor_value",
    "cross_section_rank",
    "selected_features",
    "pca_features",
    "model_prediction",
    "signal",
    "selected_assets",
    "portfolio_weights",
)

REQUIRED_METADATA: tuple[str, ...] = (
    "pipeline_version",
    "random_seed",
    "hyperparameters",
    "training_end",
)

SELECTION_FIELDS: frozenset[str] = frozenset({
    "formula", "direction", "window", "threshold", "universe", "model",
    "cost", "portfolio_rule",
})


def _json_default(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Index):
        return value.tolist()
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    raise TypeError(f"unsupported audit value: {type(value).__name__}")


def _stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=_json_default)


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_stable_json(value).encode("utf-8")).hexdigest()


def _frame_hash(frame: pd.DataFrame) -> str:
    """Content hash for the explicit prefix used by a replay point."""
    h = hashlib.sha256()
    h.update(str(frame.shape).encode())
    h.update(_stable_json([str(x) for x in frame.index]).encode("utf-8"))
    h.update(_stable_json([str(x) for x in frame.columns]).encode("utf-8"))
    h.update(_stable_json([str(x) for x in frame.dtypes]).encode("utf-8"))
    vals = pd.util.hash_pandas_object(frame, index=True).to_numpy(np.uint64)
    h.update(vals.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class PipelineSnapshot:
    """All material outputs and fitted choices as they stood at ``as_of``.

    A runner may return Series/DataFrames, arrays, mappings or scalar metadata.
    Any pandas object with a DatetimeIndex must end no later than ``as_of``.
    This prevents a superficially prefix-shaped report from carrying future
    rows in an intermediate artifact.
    """

    as_of: pd.Timestamp
    stages: Mapping[str, Any]
    metadata: Mapping[str, Any] = field(default_factory=dict)


class SnapshotContractError(ValueError):
    pass


def _validate_snapshot(snapshot: PipelineSnapshot, as_of: pd.Timestamp,
                       where: str) -> None:
    if not isinstance(snapshot, PipelineSnapshot):
        raise SnapshotContractError(f"{where}: runner must return PipelineSnapshot")
    if pd.Timestamp(snapshot.as_of) != as_of:
        raise SnapshotContractError(
            f"{where}: snapshot.as_of={snapshot.as_of} != requested {as_of}")
    missing = [name for name in REQUIRED_STAGES if name not in snapshot.stages]
    if missing:
        raise SnapshotContractError(f"{where}: missing required stages {missing}")
    meta_missing = [name for name in REQUIRED_METADATA if name not in snapshot.metadata]
    if meta_missing:
        raise SnapshotContractError(f"{where}: missing required metadata {meta_missing}")
    training_end = pd.Timestamp(snapshot.metadata["training_end"])
    if pd.isna(training_end) or training_end > as_of:
        raise SnapshotContractError(
            f"{where}: training_end {training_end} is after as_of {as_of}")
    if isinstance(snapshot.metadata["random_seed"], bool) or not isinstance(
            snapshot.metadata["random_seed"], (int, np.integer)):
        raise SnapshotContractError(f"{where}: random_seed must be an integer")
    if not isinstance(snapshot.metadata["hyperparameters"], Mapping):
        raise SnapshotContractError(f"{where}: hyperparameters must be a mapping")
    for stage, value in snapshot.stages.items():
        if value is None:
            raise SnapshotContractError(f"{where}: stage {stage!r} is None")
        if isinstance(value, (pd.Series, pd.DataFrame)):
            if value.index.has_duplicates:
                raise SnapshotContractError(f"{where}: {stage} has duplicate index")
            if isinstance(value.index, pd.DatetimeIndex):
                if value.index.hasnans or not value.index.is_monotonic_increasing:
                    raise SnapshotContractError(
                        f"{where}: {stage} date index must be valid and increasing")
                if len(value) and value.index.max() > as_of:
                    raise SnapshotContractError(
                        f"{where}: {stage} contains future row {value.index.max()}")
            if isinstance(value, pd.DataFrame) and value.columns.has_duplicates:
                raise SnapshotContractError(f"{where}: {stage} has duplicate columns")
    # Empty/all-missing outputs can compare equal without demonstrating that
    # any factor, prediction or signal was actually tested.
    for stage in ("factor_value", "model_prediction", "signal"):
        try:
            arr = np.asarray(snapshot.stages[stage], dtype=np.float64)
        except (TypeError, ValueError):
            raise SnapshotContractError(f"{where}: {stage} must be numeric") from None
        if arr.size == 0 or not np.isfinite(arr).any():
            raise SnapshotContractError(f"{where}: {stage} has no finite values")


def _numeric_compare(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    if a.shape != b.shape:
        return {"equal": False, "reason": "shape_mismatch",
                "left_shape": list(a.shape), "right_shape": list(b.shape)}
    try:
        aa = np.asarray(a, dtype=np.float64)
        bb = np.asarray(b, dtype=np.float64)
    except (TypeError, ValueError):
        ao = np.asarray(a, dtype=object)
        bo = np.asarray(b, dtype=object)
        ma, mb = pd.isna(ao), pd.isna(bo)
        mismatch = ma ^ mb
        comparable = ~(ma | mb)
        if comparable.any():
            try:
                mismatch[comparable] |= ao[comparable] != bo[comparable]
            except (TypeError, ValueError):
                return {"equal": False, "reason": "uncomparable_object_values",
                        "mismatch_count": int(a.size)}
        eq = not bool(mismatch.any())
        return {"equal": eq, "reason": "exact_object_compare",
                "mismatch_count": int(mismatch.sum())}
    nan_mismatch = np.isnan(aa) ^ np.isnan(bb)
    inf_mismatch = np.isinf(aa) ^ np.isinf(bb)
    inf_sign = np.isinf(aa) & np.isinf(bb) & (aa != bb)
    finite = np.isfinite(aa) & np.isfinite(bb)
    # Tolerance must be local to each cell: a huge unrelated observation must
    # not mask a material difference in a small-valued factor or prediction.
    scale = np.maximum(np.maximum(np.abs(aa), np.abs(bb)), 1.0)
    tol = np.maximum(1e-12, 64 * np.finfo(np.float64).eps * scale)
    diff = np.zeros_like(aa, dtype=float)
    diff[finite] = np.abs(aa[finite] - bb[finite])
    numeric_bad = finite & (diff > tol)
    bad = nan_mismatch | inf_mismatch | inf_sign | numeric_bad
    return {
        "equal": not bool(bad.any()),
        "max_tolerance": float(tol[finite].max()) if finite.any() else None,
        "mismatch_count": int(bad.sum()),
        "max_abs_diff": float(diff[finite].max()) if finite.any() else 0.0,
        "nan_mismatch": int(nan_mismatch.sum()),
        "inf_mismatch": int((inf_mismatch | inf_sign).sum()),
    }


def _compare_value(left: Any, right: Any) -> dict[str, Any]:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if set(left) != set(right):
            return {"equal": False, "reason": "mapping_keys_mismatch"}
        children = {str(k): _compare_value(left[k], right[k]) for k in left}
        return {"equal": all(x["equal"] for x in children.values()), "children": children}
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return {"equal": False, "reason": "sequence_length_mismatch"}
        children = [_compare_value(a, b) for a, b in zip(left, right)]
        return {"equal": all(x["equal"] for x in children), "children": children}
    if isinstance(left, pd.DataFrame) and isinstance(right, pd.DataFrame):
        if not left.index.equals(right.index) or not left.columns.equals(right.columns):
            return {"equal": False, "reason": "dataframe_axes_mismatch",
                    "left_shape": list(left.shape), "right_shape": list(right.shape)}
        return _numeric_compare(left.to_numpy(), right.to_numpy())
    if isinstance(left, pd.Series) and isinstance(right, pd.Series):
        if not left.index.equals(right.index) or left.name != right.name:
            return {"equal": False, "reason": "series_axis_mismatch",
                    "left_size": int(left.size), "right_size": int(right.size)}
        return _numeric_compare(left.to_numpy(), right.to_numpy())
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return _numeric_compare(left, right)
    try:
        same = _stable_json(left) == _stable_json(right)
    except (TypeError, ValueError):
        # Repr can truncate arrays/estimators and hide differing fitted state.
        return {"equal": False, "reason": "unsupported_artifact_type"}
    return {"equal": bool(same), "reason": "canonical_exact_compare"}


def _compare_snapshots(left: PipelineSnapshot, right: PipelineSnapshot) -> dict[str, Any]:
    stages = {name: (_compare_value(left.stages[name], right.stages[name])
                    if name in left.stages and name in right.stages
                    else {"equal": False, "reason": "stage_missing"})
              for name in sorted(set(left.stages) | set(right.stages) | set(REQUIRED_STAGES))}
    # Fitted choices are evidence too: seed, selected hyperparameters and version
    # must be invariant. training_end is allowed to be the same as as_of only;
    # it is compared explicitly so a hidden full-sample fit cannot be described
    # as a different harmless metadata value.
    metadata = {name: _compare_value(left.metadata[name], right.metadata[name])
                if name in left.metadata and name in right.metadata
                else {"equal": False, "reason": "metadata_key_missing"}
                for name in sorted(set(left.metadata) | set(right.metadata))}
    equal = all(x["equal"] for x in stages.values()) and all(
        x["equal"] for x in metadata.values())
    return {"equal": equal, "stages": stages, "metadata": metadata}


FIT_STAGES = ("filled", "winsorized", "standardized", "neutralized",
              "selected_features", "pca_features", "model_prediction",
              "hyperparameter_selection", "model_selection")


def validate_temporal_contract(snapshot: PipelineSnapshot) -> None:
    """Validate declared per-fit timing and version/availability artifacts.

    This is not an attestation that a vendor retained authentic old revisions.
    The runner must construct these from its source ledger, not invent them.
    """
    meta = snapshot.metadata
    decision = pd.Timestamp(meta.get("decision_time"))
    if pd.isna(decision) or decision.normalize() != pd.Timestamp(snapshot.as_of).normalize():
        raise SnapshotContractError("missing or inconsistent decision_time")
    raw = snapshot.stages["raw_data"]
    if not isinstance(raw, pd.DataFrame):
        raise SnapshotContractError("strict replay needs raw_data DataFrame")
    available = meta.get("input_available_at")
    versions = meta.get("input_version_ids")
    for label, table in (("input_available_at", available), ("input_version_ids", versions)):
        if not isinstance(table, pd.DataFrame) or not table.index.equals(raw.index) or not table.columns.equals(raw.columns):
            raise SnapshotContractError(f"{label} must cover raw_data axes exactly")
    for i, j in zip(*np.where(raw.notna().to_numpy())):
        stamp = pd.Timestamp(available.iat[i, j])
        version = versions.iat[i, j]
        if pd.isna(stamp) or stamp > decision:
            raise SnapshotContractError("raw input unavailable at decision_time")
        if not isinstance(version, str) or not version.strip():
            raise SnapshotContractError("raw input lacks historical version identity")
    scopes = meta.get("fit_scope")
    if not isinstance(scopes, Mapping) or set(scopes) != set(FIT_STAGES):
        raise SnapshotContractError("fit_scope must declare every fit/selection stage")
    for stage, scope in scopes.items():
        if not isinstance(scope, Mapping):
            raise SnapshotContractError(f"{stage}: invalid fit scope")
        if scope.get("mode") == "not_used":
            if not str(scope.get("reason", "")).strip():
                raise SnapshotContractError(f"{stage}: not_used requires reason")
            continue
        events = scope.get("events")
        if scope.get("mode") != "fitted" or not isinstance(events, list) or not events:
            raise SnapshotContractError(f"{stage}: missing fitted events")
        for event in events:
            fit_time = pd.Timestamp(event.get("fit_time"))
            feature_time = pd.Timestamp(event.get("max_feature_available_at"))
            if pd.isna(fit_time) or pd.isna(feature_time) or feature_time > fit_time or fit_time > decision:
                raise SnapshotContractError(f"{stage}: feature/fit timing violation")
            if type(event.get("uses_labels")) is not bool:
                raise SnapshotContractError(f"{stage}: uses_labels must be explicit")
            if event["uses_labels"]:
                label_time = pd.Timestamp(event.get("max_label_available_at"))
                if pd.isna(label_time) or label_time > fit_time:
                    raise SnapshotContractError(f"{stage}: training label not mature at fit")
            if "validation_start" in event:
                validation_start = pd.Timestamp(event["validation_start"])
                if pd.isna(validation_start) or fit_time >= validation_start:
                    raise SnapshotContractError(f"{stage}: fit touches validation boundary")
            state = event.get("state_sha256", "")
            if not isinstance(state, str) or len(state) != 64 or any(c not in "0123456789abcdef" for c in state):
                raise SnapshotContractError(f"{stage}: missing fitted-state SHA256")


def select_probe_dates(index: pd.DatetimeIndex, n_probes: int = 12,
                       seed: int = 20261018, min_history: int = 20) -> list[pd.Timestamp]:
    idx = pd.DatetimeIndex(index)
    if idx.hasnans or idx.has_duplicates or not idx.is_monotonic_increasing:
        raise ValueError("input dates must be valid, unique and increasing")
    if len(idx) <= min_history:
        raise ValueError(f"need more than min_history={min_history} rows")
    candidates = np.arange(min_history, len(idx), dtype=int)
    k = min(max(int(n_probes), 1), len(candidates))
    rng = np.random.default_rng(int(seed))
    chosen = set(rng.choice(candidates, size=k, replace=False).tolist())
    # Boundary and last date are always represented; they catch warm-up and
    # off-by-one leakage that purely random probes can miss.
    chosen.update({int(candidates[0]), int(candidates[-1])})
    return [pd.Timestamp(idx[i]) for i in sorted(chosen)]


def audit_full_pipeline(
    runner: Callable[[pd.DataFrame, pd.Timestamp], PipelineSnapshot],
    raw_data: pd.DataFrame,
    probe_dates: Sequence[pd.Timestamp] | None = None,
    *,
    n_probes: int = 12,
    seed: int = 20261018,
    min_history: int = 20,
    check_determinism: bool = True,
    require_temporal_contract: bool = False,
    expected_factor: pd.DataFrame | None = None,
    strict_training_replay: bool = False,
    deny_external_io: bool = False,
    check_future_perturbation: bool = False,
) -> dict[str, Any]:
    """Run complete-history versus prefix replays at several decision dates.

    ``runner`` receives ``(explicit_data, as_of)``.  The first execution gets
    all rows; the second gets only rows ``<= as_of``.  Both must return all
    required stages.  A third prefix run checks random-state determinism.
    Exceptions, missing stages and nondeterminism are ``not_evaluated`` rather
    than being silently treated as a successful no-leak result.
    """
    started = time.time()
    base = {
        "schema": "certalpha-full-pipeline-lookahead-v1",
        "checked_scope": list(REQUIRED_STAGES),
        "proof_boundary": (
            "black-box explicit-input replay in the current worker; arbitrary runner "
            "external I/O is not sandboxed and must be controlled by the manifest-bound "
            "isolated execution environment"
        ),
        "runner": f"{getattr(runner, '__module__', '')}:{getattr(runner, '__qualname__', repr(runner))}",
        "seed": int(seed),
        "determinism_checked": bool(check_determinism),
        "temporal_contract_required": bool(require_temporal_contract),
        "source_revision_authenticity": "NOT_ESTABLISHED_BY_REPLAY",
        "end_to_end_no_lookahead_certified": False,
        "production_factor_bound": expected_factor is not None,
        "strict_training_replay": strict_training_replay,
        "external_io_guard": "PYTHON_AUDIT_EVENTS_ONLY" if deny_external_io else "NONE",
        "os_native_io_isolation": "NOT_ESTABLISHED",
        "future_perturbation_checked": check_future_perturbation,
        "verdict": "not_evaluated",
        "lookahead": None,
        "points": [],
        "violations": [],
        "errors": [],
    }
    def invoke(data, as_of):
        if deny_external_io:
            from .replay_io_guard import deny_external_io as guard
            with guard():
                snapshot = runner(data, as_of)
        else:
            snapshot = runner(data, as_of)
        if strict_training_replay:
            required = {"preprocessing_state", "hyperparameter_selection", "model_state", "orders"}
            missing = required.difference(snapshot.stages)
            if missing:
                raise SnapshotContractError(f"strict training/decision stages missing: {sorted(missing)}")
            if not require_temporal_contract or not deny_external_io or not check_future_perturbation:
                raise SnapshotContractError("strict replay requires temporal contract, I/O guard and future perturbation")
        return snapshot
    try:
        if not isinstance(raw_data, pd.DataFrame) or raw_data.empty:
            raise ValueError("raw_data must be a non-empty DataFrame")
        if not isinstance(raw_data.index, pd.DatetimeIndex):
            raise TypeError("raw_data index must be DatetimeIndex")
        if raw_data.index.hasnans or raw_data.index.has_duplicates \
                or not raw_data.index.is_monotonic_increasing:
            raise ValueError("raw_data dates must be valid, unique and increasing")
        dates = ([pd.Timestamp(x) for x in probe_dates] if probe_dates is not None
                 else select_probe_dates(raw_data.index, n_probes, seed, min_history))
        if not dates:
            raise ValueError("no probe dates")
        if len(set(dates)) != len(dates):
            raise ValueError("probe dates must be unique")
        unknown = [str(x) for x in dates if x not in raw_data.index]
        if unknown:
            raise ValueError(f"probe dates not found in input: {unknown[:3]}")
        if not any(x < raw_data.index[-1] for x in dates):
            raise ValueError("at least one probe must precede the final date")
        if not check_determinism:
            raise ValueError("determinism check is required for a passing audit")
        base["input_hash"] = _frame_hash(raw_data)
        base["input_rows"] = int(len(raw_data))
        base["probe_dates"] = [x.isoformat() for x in dates]
        for as_of in dates:
            point = {"as_of": as_of.isoformat(),
                     "prefix_hash": _frame_hash(raw_data.loc[:as_of])}
            try:
                full = invoke(raw_data.copy(deep=True), as_of)
                cut = invoke(raw_data.loc[:as_of].copy(), as_of)
                _validate_snapshot(full, as_of, f"full[{as_of.date()}]")
                _validate_snapshot(cut, as_of, f"cut[{as_of.date()}]")
                if expected_factor is not None:
                    if not isinstance(expected_factor, pd.DataFrame):
                        raise SnapshotContractError("expected_factor must be production DataFrame")
                    for name, snapshot in (("full", full), ("cut", cut)):
                        binding = _compare_value(expected_factor.loc[:as_of], snapshot.stages["factor_value"])
                        if not binding["equal"]:
                            raise SnapshotContractError(f"{name}: replay factor does not match production factor")
                if require_temporal_contract:
                    validate_temporal_contract(full)
                    validate_temporal_contract(cut)
                deterministic = True
                det_report = None
                if check_determinism:
                    cut2 = invoke(raw_data.loc[:as_of].copy(), as_of)
                    _validate_snapshot(cut2, as_of, f"cut_repeat[{as_of.date()}]")
                    if require_temporal_contract:
                        validate_temporal_contract(cut2)
                    det_report = _compare_snapshots(cut, cut2)
                    deterministic = bool(det_report["equal"])
                    if not deterministic:
                        raise SnapshotContractError(
                            f"prefix replay is nondeterministic at {as_of.date()}")
                cmp = _compare_snapshots(full, cut)
                if check_future_perturbation:
                    perturbed = raw_data.copy(deep=True)
                    future = perturbed.index > as_of
                    rng = np.random.default_rng(seed)
                    numeric = perturbed.select_dtypes(include=[np.number]).columns
                    values = rng.normal(size=(int(future.sum()), len(numeric)))
                    values[rng.random(values.shape) < 0.2] = np.nan
                    perturbed.loc[future, numeric] = values
                    changed = invoke(perturbed, as_of)
                    _validate_snapshot(changed, as_of, "future_perturbation")
                    if require_temporal_contract:
                        validate_temporal_contract(changed)
                    mutation = _compare_snapshots(full, changed)
                    point["future_perturbation"] = mutation
                    if not mutation["equal"]:
                        base["violations"].append({"as_of": as_of.isoformat(),
                            "kind": "future_perturbation", "changed_stages": [k for k,v in mutation["stages"].items() if not v["equal"]],
                            "changed_metadata": [k for k,v in mutation["metadata"].items() if not v["equal"]]})
                point.update({"deterministic": deterministic,
                              "determinism": det_report, "comparison": cmp,
                              "equal": bool(cmp["equal"]) and point.get("future_perturbation", {}).get("equal", True)})
                if not cmp["equal"]:
                    changed = [name for name, result in cmp["stages"].items()
                               if not result["equal"]]
                    changed_meta = [name for name, result in cmp["metadata"].items()
                                    if not result["equal"]]
                    base["violations"].append({
                        "as_of": as_of.isoformat(),
                        "changed_stages": changed,
                        "changed_metadata": changed_meta,
                    })
            except Exception as exc:  # fail closed; retain all earlier points
                point.update({"equal": None, "error": f"{type(exc).__name__}: {exc}"})
                base["errors"].append({"as_of": as_of.isoformat(),
                                       "error": point["error"]})
            base["points"].append(point)
        if base["violations"]:
            base.update(verdict="failed", lookahead=True,
                        acceptance="FAIL: at least one as-of artifact changed after truncation or future perturbation")
        elif base["errors"]:
            base.update(verdict="not_evaluated", lookahead=None,
                        acceptance=("FAIL: replay incomplete, nondeterministic, or stage "
                                    "contract violated"))
        else:
            base.update(verdict="passed", lookahead=False,
                        acceptance=("PASS within sampled dates and declared proof boundary: "
                                    "all required as-of artifacts are prefix invariant"))
    except Exception as exc:
        base["errors"].append({"error": f"{type(exc).__name__}: {exc}"})
        base["acceptance"] = "FAIL: audit did not complete"
    base["elapsed_s"] = round(time.time() - started, 6)
    base["checked_points"] = sum(p.get("equal") is not None for p in base["points"])
    base["requested_points"] = len(base.get("probe_dates", []))
    return base


@dataclass(frozen=True)
class StaticFinding:
    code: str
    severity: str
    path: str
    line: int
    message: str
    requires_manual_review: bool = False


def _negative_number(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) \
            and isinstance(node.operand, ast.Constant) \
            and isinstance(node.operand.value, (int, float)):
        return -float(node.operand.value)
    return None


def scan_python_source(source: str, path: str = "<memory>") -> list[StaticFinding]:
    """AST scan for explicit leakage and patterns requiring human inspection.

    Static analysis is a gate, not a proof of absence.  Direct future access is
    blocking; ambiguous fit/selection patterns are marked review-required and
    must be cleared by the dynamic replay or a documented fold-scope review.
    """
    findings: list[StaticFinding] = []
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return [StaticFinding("PYTHON_PARSE_ERROR", "blocking", path,
                              int(exc.lineno or 0), str(exc))]

    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    def enclosing_function(node: ast.AST) -> str:
        cur = parents.get(node)
        while cur is not None:
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return cur.name.lower()
            cur = parents.get(cur)
        return ""

    def add(node: ast.AST, code: str, severity: str, message: str,
            manual: bool = False) -> None:
        findings.append(StaticFinding(code, severity, path,
                                      int(getattr(node, "lineno", 0)), message, manual))

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fname = ""
            if isinstance(node.func, ast.Attribute):
                fname = node.func.attr
            elif isinstance(node.func, ast.Name):
                fname = node.func.id
            if fname in {"shift", "delay", "diff", "pct_change"} and node.args:
                val = _negative_number(node.args[0])
                if val is not None and val < 0:
                    fn = enclosing_function(node)
                    label_context = any(x in fn for x in (
                        "label", "return", "portfolio", "metric", "forward", "target"))
                    if label_context:
                        add(node, "NEGATIVE_SHIFT_LABEL_REVIEW", "review",
                            f"{fname}({val:g}) appears in {fn}; prove it constructs only a "
                            "future target/realized return and never an as-of feature", True)
                    else:
                        add(node, "NEGATIVE_TIME_SHIFT", "blocking",
                            f"{fname}({val:g}) explicitly reads a future row")
            if fname == "rolling":
                for kw in node.keywords:
                    if kw.arg == "center" and isinstance(kw.value, ast.Constant) \
                            and kw.value.value is True:
                        add(node, "CENTERED_ROLLING", "blocking",
                            "rolling(center=True) includes future observations")
            if fname in {"fit", "fit_transform"}:
                rendered = ast.unparse(node.func) if hasattr(ast, "unparse") else fname
                add(node, "FIT_SCOPE_REVIEW", "review", (
                    f"{rendered} must be proved to receive training-prefix data only; "
                    "full-sample scaler/PCA/model fit is leakage"), True)
            if fname in {"quantile", "percentile", "nanpercentile"}:
                rendered = ast.unparse(node.func) if hasattr(ast, "unparse") else fname
                # Rolling/cross-sectional quantiles can be causal.  Static AST
                # alone cannot determine the data scope, so this is not a
                # blocking accusation.
                add(node, "QUANTILE_SCOPE_REVIEW", "review",
                    f"verify {rendered} is per-date or prefix-only, not full-sample", True)
            if fname in {"SelectKBest", "SelectFromModel", "RFE", "RFECV",
                         "mutual_info_regression", "mutual_info_classif"}:
                add(node, "FEATURE_SELECTION_SCOPE_REVIEW", "review",
                    "feature selection must use training-prefix labels only", True)

        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            target_names: list[str] = []
            for target in targets:
                if isinstance(target, ast.Name):
                    target_names.append(target.id.lower())
                elif isinstance(target, ast.Attribute):
                    target_names.append(target.attr.lower())
            target_text = " ".join(target_names)
            value_text = ast.unparse(node.value).lower() if node.value is not None else ""
            decision_target = any(token in target_text for token in (
                "best", "direction", "threshold", "hyper", "param", "window",
                "formula", "universe", "model", "cost", "portfolio_rule"))
            scoped_value_text = value_text.replace("unsealed", "")
            holdout_value = any(token in scoped_value_text for token in (
                "holdout", "final_val", "sealed"))
            if decision_target and holdout_value:
                add(node, "HOLDOUT_SELECTION_RISK", "blocking",
                    "a research choice is assigned from sealed/holdout information")
        if isinstance(node, ast.Call):
            text = ast.unparse(node).lower() if hasattr(ast, "unparse") else ""
            call_name = ""
            if isinstance(node.func, ast.Name):
                call_name = node.func.id.lower()
            elif isinstance(node.func, ast.Attribute):
                call_name = node.func.attr.lower()
            if any(x in text for x in ("holdout", "final_val", "sealed")) and any(
                    x in call_name for x in (
                        "argmax", "idxmax", "nlargest", "select", "optimize", "search")):
                add(node, "HOLDOUT_SELECTION_RISK", "blocking",
                    "a selection/optimization call consumes sealed/holdout information")
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.Call, ast.If)):
            text = (ast.unparse(node).lower() if hasattr(ast, "unparse") else "")
            if ("future" in text or "forward" in text or "label" in text) and any(
                    token in text for token in ("select", "feature", "importance", "topk")):
                add(node, "FUTURE_LABEL_SELECTION_REVIEW", "review",
                    "verify feature selection labels are purged training-prefix labels", True)
    # Stable de-duplication: the broad context rule can see the same line twice.
    unique: dict[tuple[str, int, str], StaticFinding] = {}
    for finding in findings:
        unique[(finding.code, finding.line, finding.message)] = finding
    return sorted(unique.values(), key=lambda x: (x.path, x.line, x.code))


def scan_python_files(paths: Iterable[str | Path]) -> dict[str, Any]:
    findings: list[StaticFinding] = []
    scanned: list[str] = []
    errors: list[dict[str, str]] = []
    for raw in paths:
        path = Path(raw)
        try:
            source = path.read_text(encoding="utf-8")
            findings.extend(scan_python_source(source, str(path)))
            scanned.append(str(path))
        except Exception as exc:
            errors.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
    rows = [f.__dict__ for f in findings]
    blocking = [x for x in rows if x["severity"] == "blocking"]
    review = [x for x in rows if x["requires_manual_review"]]
    verdict = "not_evaluated" if errors else ("failed" if blocking else (
        "review_required" if review else "passed"))
    return {"schema": "certalpha-static-lookahead-v1", "verdict": verdict,
            "scanned": scanned, "errors": errors, "findings": rows,
            "blocking_count": len(blocking), "review_count": len(review),
            "note": "no static finding is not proof of no leakage; dynamic replay is required"}


class SelectionAuditTrail:
    """Append-only, hash-chained record of holdout views and later choices."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _read_rows_unlocked(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows = []
        for lineno, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"selection audit invalid JSON at line {lineno}") from exc
            rows.append(row)
        return rows

    @staticmethod
    def _event_hash(payload: Mapping[str, Any]) -> str:
        return _sha256_json({k: v for k, v in payload.items() if k != "event_hash"})

    def verify(self) -> dict[str, Any]:
        try:
            rows = self._read_rows_unlocked()
            prev = "0" * 64
            for expected_seq, row in enumerate(rows, 1):
                if row.get("seq") != expected_seq:
                    raise ValueError(f"line {expected_seq}: non-contiguous seq")
                if row.get("prev_hash") != prev:
                    raise ValueError(f"line {expected_seq}: prev_hash mismatch")
                got = self._event_hash(row)
                if row.get("event_hash") != got:
                    raise ValueError(f"line {expected_seq}: event_hash mismatch")
                prev = got
            return {"valid": True, "events": len(rows), "head_hash": prev}
        except Exception as exc:
            return {"valid": False, "events": None,
                    "error": f"{type(exc).__name__}: {exc}"}

    def _append(self, event_type: str, run_id: str, actor: str,
                payload: Mapping[str, Any]) -> dict[str, Any]:
        if not str(run_id).strip() or not str(actor).strip():
            raise ValueError("run_id and actor are required")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self.path, timeout=10.0) as locked:
            if not locked:
                raise TimeoutError("selection audit lock unavailable; refuse unaudited event")
            rows = self._read_rows_unlocked()
            # Verify existing history before extending it.
            prev = "0" * 64
            for expected_seq, old in enumerate(rows, 1):
                if old.get("seq") != expected_seq or old.get("prev_hash") != prev \
                        or old.get("event_hash") != self._event_hash(old):
                    raise ValueError("existing selection audit chain is invalid")
                prev = old["event_hash"]
            event = {
                "schema": "certalpha-selection-audit-v1",
                "seq": len(rows) + 1,
                "timestamp_ns": time.time_ns(),
                "event_type": event_type,
                "run_id": str(run_id),
                "actor": str(actor),
                "payload": dict(payload),
                "prev_hash": prev,
            }
            event["event_hash"] = self._event_hash(event)
            with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(_stable_json(event) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            return event

    def record_holdout_view(self, run_id: str, actor: str, *, scope: str,
                            reason: str, artifact_hash: str) -> dict[str, Any]:
        if len(str(artifact_hash)) < 16:
            raise ValueError("artifact_hash must identify the viewed holdout artifact")
        return self._append("holdout_view", run_id, actor, {
            "scope": str(scope), "reason": str(reason),
            "artifact_hash": str(artifact_hash),
        })

    def record_change(self, run_id: str, actor: str, *, field: str,
                      before: Any, after: Any, reason: str) -> dict[str, Any]:
        if field not in SELECTION_FIELDS:
            raise ValueError(f"field must be one of {sorted(SELECTION_FIELDS)}")
        return self._append("research_change", run_id, actor, {
            "field": field, "before": before, "after": after, "reason": str(reason),
        })

    def record_configuration(self, run_id: str, actor: str,
                             configuration: Mapping[str, Any], *,
                             reason: str = "research configuration observed"
                             ) -> list[dict[str, Any]]:
        """Record a config snapshot and derive field-level changes automatically.

        This is the operational bridge for UI/CLI workers: callers submit the
        complete current choice set; the ledger derives changes relative to the
        preceding snapshot.  If the holdout has already been viewed, those
        change events are later rejected by :meth:`post_holdout_changes`.
        """
        unknown = set(configuration) - SELECTION_FIELDS
        if unknown:
            raise ValueError(f"unknown research configuration fields: {sorted(unknown)}")
        if not str(run_id).strip() or not str(actor).strip():
            raise ValueError("run_id and actor are required")
        current = {name: configuration.get(name) for name in sorted(SELECTION_FIELDS)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self.path, timeout=10.0) as locked:
            if not locked:
                raise TimeoutError("selection audit lock unavailable; refuse unaudited config")
            rows = self._read_rows_unlocked()
            prev_hash = "0" * 64
            for expected_seq, old in enumerate(rows, 1):
                if old.get("seq") != expected_seq or old.get("prev_hash") != prev_hash \
                        or old.get("event_hash") != self._event_hash(old):
                    raise ValueError("existing selection audit chain is invalid")
                prev_hash = old["event_hash"]
            previous = None
            for row in reversed(rows):
                if row.get("run_id") == str(run_id) \
                        and row.get("event_type") == "research_config":
                    previous = row.get("payload", {}).get("configuration")
                    break
            specs: list[tuple[str, dict[str, Any]]] = []
            if isinstance(previous, Mapping):
                for name in sorted(SELECTION_FIELDS):
                    if _stable_json(previous.get(name)) != _stable_json(current.get(name)):
                        specs.append(("research_change", {
                            "field": name, "before": previous.get(name),
                            "after": current.get(name), "reason": str(reason)}))
            specs.append(("research_config", {
                "configuration": current, "reason": str(reason)}))
            events: list[dict[str, Any]] = []
            for offset, (event_type, payload) in enumerate(specs, 1):
                event = {
                    "schema": "certalpha-selection-audit-v1",
                    "seq": len(rows) + offset,
                    "timestamp_ns": time.time_ns(),
                    "event_type": event_type,
                    "run_id": str(run_id),
                    "actor": str(actor),
                    "payload": payload,
                    "prev_hash": prev_hash,
                }
                event["event_hash"] = self._event_hash(event)
                prev_hash = event["event_hash"]
                events.append(event)
            with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
                for event in events:
                    fh.write(_stable_json(event) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            return events

    def post_holdout_changes(self, run_id: str | None = None) -> dict[str, Any]:
        chain = self.verify()
        if not chain["valid"]:
            return {"verdict": "not_evaluated", "chain": chain, "violations": []}
        rows = self._read_rows_unlocked()
        views: dict[str, int] = {}
        violations = []
        for row in rows:
            rid = str(row["run_id"])
            if run_id is not None and rid != str(run_id):
                continue
            if row["event_type"] == "holdout_view":
                views[rid] = int(row["seq"])
            elif row["event_type"] == "research_change" and rid in views \
                    and int(row["seq"]) > views[rid]:
                violations.append({
                    "run_id": rid,
                    "holdout_view_seq": views[rid],
                    "change_seq": row["seq"],
                    "field": row["payload"].get("field"),
                    "actor": row["actor"],
                    "reason": row["payload"].get("reason", ""),
                })
        return {
            "verdict": "failed" if violations else "passed",
            "chain": chain,
            "violations": violations,
            "rule": ("after holdout view, formula/direction/window/threshold/universe/model/"
                     "cost/portfolio changes invalidate independent holdout status"),
        }


def record_holdout_view_from_env(*, scope: str, artifact_hash: str,
                                 reason: str = "holdout opened") -> dict[str, Any] | None:
    """Optional hook for formal workers; no path means no implicit real-ledger write."""
    path = os.environ.get("CERTALPHA_SELECTION_AUDIT_PATH")
    if not path:
        return None
    run_id = os.environ.get("CERTALPHA_RUN_ID", "")
    actor = os.environ.get("CERTALPHA_ACTOR", "system")
    if not run_id:
        raise RuntimeError("CERTALPHA_RUN_ID is required when selection audit is enabled")
    return SelectionAuditTrail(path).record_holdout_view(
        run_id, actor, scope=scope, reason=reason, artifact_hash=artifact_hash)


def record_configuration_from_env(configuration: Mapping[str, Any], *,
                                  reason: str = "research configuration observed"
                                  ) -> list[dict[str, Any]]:
    path = os.environ.get("CERTALPHA_SELECTION_AUDIT_PATH")
    if not path:
        return []
    run_id = os.environ.get("CERTALPHA_RUN_ID", "")
    actor = os.environ.get("CERTALPHA_ACTOR", "system")
    if not run_id:
        raise RuntimeError("CERTALPHA_RUN_ID is required when selection audit is enabled")
    return SelectionAuditTrail(path).record_configuration(
        run_id, actor, configuration, reason=reason)


def runner_source_hash(runner: Callable[..., Any]) -> str:
    """Best-effort code identity for reports/manifests; never a security signature."""
    try:
        source = inspect.getsource(runner).encode("utf-8")
    except (OSError, TypeError):
        source = repr(runner).encode("utf-8")
    return hashlib.sha256(source).hexdigest()

