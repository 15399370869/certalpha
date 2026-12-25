"""Development-only failure memory for constrained GP.

This module never reads a final holdout.  A surrogate is usable only after a
chronological, batch-disjoint predictive check.  Otherwise search stays on
the original GP path and the reason is recorded.
"""
from __future__ import annotations

import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .static_checks import depth, complexity

FAILURES = tuple(f"F{i:02d}" for i in range(1, 10))
FAILURE_NAMES = {
    "F01": "INVALID", "F02": "DATA_INVALID", "F03": "LOW_SIGNAL",
    "F04": "UNSTABLE", "F05": "REDUNDANT", "F06": "LOW_INCREMENT",
    "F07": "HIGH_COST", "F08": "COMPLEXITY", "F09": "OVERFIT",
}
FIELDS = ("open", "high", "low", "close", "volume", "amount")
OPS = ("rank", "abs", "delay", "ts_mean", "ts_std", "ts_delta",
       "ts_sum", "ts_max", "ts_min", "ts_rank", "corr", "wma", "resi")


def structural_features(expression: str) -> dict[str, float]:
    """Fixed V1 AST fingerprint; invalid syntax gets a bounded zero vector."""
    names = ["depth", "node_count", "call_count", "max_window", "division_count"]
    names += [f"op_{x}" for x in OPS] + [f"field_{x}" for x in FIELDS]
    out = {name: 0.0 for name in names}
    try:
        tree = ast.parse(str(expression), mode="eval")
    except SyntaxError:
        return out
    nodes = list(ast.walk(tree))
    out["depth"] = float(depth(tree))
    out["node_count"] = float(len(nodes))
    out["call_count"] = float(complexity(tree))
    out["division_count"] = float(sum(
        isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) for n in nodes))
    for n in nodes:
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            key = f"op_{n.func.id}"
            if key in out:
                out[key] += 1.0
            if n.args and isinstance(n.args[-1], ast.Constant):
                value = n.args[-1].value
                if isinstance(value, int) and not isinstance(value, bool):
                    out["max_window"] = max(out["max_window"], float(value))
        elif isinstance(n, ast.Name) and n.id in FIELDS:
            out[f"field_{n.id}"] += 1.0
    return out


def failure_codes(record: dict) -> list[str]:
    """Multi-label development failure taxonomy; never infer from final OOS."""
    status = str(record.get("status") or "")
    reason = str(record.get("rejection_reason") or "").lower()
    m = record.get("metrics") or {}
    validation = record.get("validation_metrics") or {}
    codes: set[str] = set()
    if status in {"proposal_invalid", "static_rejected", "lookahead_rejected"}:
        codes.add("F01")
    if status in {"insufficient_metrics", "data_rejected"} or "coverage" in reason or "nonfinite" in reason:
        codes.add("F02")
    if record.get("evaluated") is True and ("ic" in reason or "predict" in reason):
        codes.add("F03")
    if record.get("evaluated") is True and ("stability" in reason or "worst_state" in reason or "worst_month" in reason):
        codes.add("F04")
    if status == "duplicate_rejected" or "novelty" in reason or "redundan" in reason:
        codes.add("F05")
    if record.get("full_validation_complete") is True and ("marginal" in reason or "delta_u" in reason):
        codes.add("F06")
    if record.get("evaluated") is True and ("turnover" in reason or "cost" in reason):
        codes.add("F07")
    if "complexity" in reason or "depth" in reason:
        codes.add("F08")
    if (record.get("full_validation_complete") is True
            and record.get("validation_scope") == "inner_development"
            and ("inner_validation_decay" in reason
                 or m.get("inner_validation_decay") is True
                 or validation.get("inner_validation_decay") is True)):
        codes.add("F09")
    return sorted(codes)


def label_observed(record: dict, code: str) -> bool:
    """A rejected proposal is never a negative predictive example."""
    if code in {"F01", "F08"}:
        return True
    if code == "F02":
        return (record.get("evaluated") is True
                or record.get("status") in {"data_rejected", "insufficient_metrics"})
    if code == "F05":
        return (record.get("status") == "duplicate_rejected"
                or record.get("semantic_dedup_symbolic") is not None
                or record.get("semantic_dedup_behavior") is not None)
    if code in {"F03", "F04", "F07"}:
        return record.get("evaluated") is True
    if code in {"F06", "F09"}:
        return (record.get("full_validation_complete") is True
                and record.get("validation_scope") == "inner_development")
    raise ValueError(f"unknown failure code: {code}")


def eligible_history(record: dict) -> bool:
    """Only development records with a complete scope can train a surrogate."""
    scope = ("data_hash", "protocol_sha16", "universe", "date_range",
             "code_version", "batch")
    if any(record.get(k) is None for k in scope):
        return False
    if record.get("stage") not in {"mine", "inner_development"}:
        return False
    return bool(record.get("expression"))


def load_history(paths: list[str | Path], *, data_hash: str,
                 protocol_sha16: str, universe: str,
                 date_range: str | None = None,
                 code_version: str | None = None,
                 before_time: datetime | None = None) -> list[dict]:
    """Read complete attempt ledgers; fail closed on incompatible scope."""
    rows: list[dict] = []
    seen_sources: set[str] = set()
    for path in paths:
        raw = Path(path).read_text(encoding="utf-8")
        source = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        if source in seen_sources:
            continue
        seen_sources.add(source)
        for line in raw.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not eligible_history(row):
                continue
            if (row["data_hash"] != data_hash
                    or row["protocol_sha16"] != protocol_sha16
                    or row["universe"] != universe):
                raise ValueError("failure history scope differs from current search")
            if date_range is not None and row["date_range"] != date_range:
                raise ValueError("failure history date range differs from current search")
            if code_version is not None and row["code_version"] != code_version:
                raise ValueError("failure history code version differs from current search")
            if before_time is not None:
                created = row.get("created_at")
                if not created:
                    raise ValueError("failure history lacks creation time")
                timestamp = datetime.fromisoformat(str(created))
                if timestamp.tzinfo is None:
                    raise ValueError("failure history creation time lacks timezone")
                if timestamp.astimezone(timezone.utc) >= before_time.astimezone(timezone.utc):
                    raise ValueError("failure history is not earlier than this run")
            rows.append({**row, "_history_source": source})
    return rows


def _one_scope(rows: list[dict]) -> None:
    keys = ("data_hash", "protocol_sha16", "universe", "date_range", "code_version")
    scopes = {tuple(json.dumps(r[k], sort_keys=True, default=str) for k in keys)
              for r in rows}
    if len(scopes) > 1:
        raise ValueError("surrogate history mixes incompatible data/protocol scopes")


def _ordered_batch_keys(rows: list[dict]) -> list[tuple[str, int]]:
    """Keep batch identities distinct across source ledgers."""
    grouped: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        key = (str(row.get("_history_source") or "direct"), int(row["batch"]))
        grouped.setdefault(key, []).append(row)
    bounds = {}
    def order(key):
        timestamps = [r.get("created_at") for r in grouped[key]]
        if all(timestamps):
            parsed = [datetime.fromisoformat(str(t)) for t in timestamps]
            if any(t.tzinfo is None for t in parsed):
                raise ValueError("history batch time lacks timezone")
            parsed = [t.astimezone(timezone.utc) for t in parsed]
            earliest = min(parsed)
            bounds[key] = (earliest, max(parsed))
            return (earliest.isoformat(), key[0], key[1])
        if any(timestamps):
            raise ValueError("history batch mixes timed and untimed records")
        return ("", key[0], key[1])
    ordered = sorted(grouped, key=order)
    for earlier, later in zip(ordered, ordered[1:]):
        if earlier in bounds and later in bounds and bounds[earlier][1] > bounds[later][0]:
            raise ValueError("historical search batches overlap chronologically")
    by_source: dict[str, list[tuple[str, int]]] = {}
    for key in grouped:
        by_source.setdefault(key[0], []).append(key)
    for keys in by_source.values():
        numeric_order = sorted(keys, key=lambda key: key[1])
        for earlier, later in zip(numeric_order, numeric_order[1:]):
            if (earlier in bounds and later in bounds
                    and bounds[earlier][1] > bounds[later][0]):
                raise ValueError("historical search batches overlap chronologically")
    return ordered


def _chronological_partition(rows: list[dict], batches: list[tuple[str, int]],
                             *, min_slice: int = 15):
    """Use whole adjacent batches for calibration and the later check window.

    A search batch can contain fewer than ``min_slice`` attempts (the current
    GP uses ten). Never split a batch, and never mix later observations into
    the training window merely to reach a sample threshold.
    """
    counts = {key: 0 for key in batches}
    for row in rows:
        counts[_batch_key(row)] += 1
    remaining = list(batches)
    windows = []
    for _ in range(2):
        selected = []
        count = 0
        while remaining and count < min_slice:
            key = remaining.pop()
            selected.append(key)
            count += counts[key]
        if count < min_slice:
            return None
        windows.append(set(selected))
    train_keys = set(remaining)
    if len(train_keys) < 2 or sum(counts[key] for key in train_keys) < 40:
        return None
    return train_keys, windows[1], windows[0]


def _batch_key(row: dict) -> tuple[str, int]:
    return (str(row.get("_history_source") or "direct"), int(row["batch"]))


class _PlattRiskModel:
    """Use a disjoint historical batch to map raw risks to probabilities."""

    def __init__(self, base, calibrator):
        self.base = base
        self.calibrator = calibrator

    @staticmethod
    def _logits(probabilities):
        p = np.clip(probabilities, 1e-5, 1 - 1e-5)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def predict_proba(self, x):
        raw = self.base.predict_proba(x)[:, 1]
        return self.calibrator.predict_proba(self._logits(raw))


class FailureSurrogate:
    """Chronologically calibrated risk proxy with explicit abstain."""

    def __init__(self):
        self.ready = False
        self.reason = "not_fitted"
        self.models = {}
        self.quality = None
        self.feature_names = list(structural_features("close"))
        self.batch_validation = {}
        self.history_hash = None

    def _x(self, rows: list[dict]) -> np.ndarray:
        return np.array([[structural_features(r["expression"])[k]
                          for k in self.feature_names] for r in rows], dtype=float)

    def fit(self, rows: list[dict], *, min_rows: int = 100,
            min_batches: int = 4) -> "FailureSurrogate":
        self.ready = False
        self.reason = "insufficient_development_history"
        self.models = {}
        self.quality = None
        self.batch_validation = {}
        self.history_hash = None
        rows = [r for r in rows if eligible_history(r)]
        _one_scope(rows)
        batches = _ordered_batch_keys(rows)
        if len(rows) < min_rows or len(batches) < min_batches:
            return self
        partition = _chronological_partition(rows, batches)
        if partition is None:
            return self
        train_keys, calibration_keys, check_keys = partition
        train = [r for r in rows if _batch_key(r) in train_keys]
        calibrate = [r for r in rows if _batch_key(r) in calibration_keys]
        check = [r for r in rows if _batch_key(r) in check_keys]
        if len(train) < 40 or len(calibrate) < 15 or len(check) < 15:
            return self
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import brier_score_loss

        models, diagnostics = {}, {}
        for code in FAILURES:
            train_known = [r for r in train if label_observed(r, code)]
            calibration_known = [r for r in calibrate if label_observed(r, code)]
            check_known = [r for r in check if label_observed(r, code)]
            if len(calibration_known) < 15 or len(check_known) < 15:
                continue
            xx = self._x(train_known)
            xa = self._x(calibration_known)
            xc = self._x(check_known)
            yy = np.array([code in failure_codes(r) for r in train_known], dtype=int)
            ya = np.array([code in failure_codes(r) for r in calibration_known], dtype=int)
            yc = np.array([code in failure_codes(r) for r in check_known], dtype=int)
            if (yy.sum() < 8 or (len(yy) - yy.sum()) < 8
                    or ya.sum() < 3 or len(ya) - ya.sum() < 3):
                continue
            candidates = {
                "logistic": make_pipeline(StandardScaler(), LogisticRegression(
                    max_iter=1000, random_state=17)),
                "forest": RandomForestClassifier(
                    n_estimators=80, min_samples_leaf=5, random_state=17, n_jobs=1),
            }
            scores, calibrated = {}, {}
            for name, model in candidates.items():
                model.fit(xx, yy)
                p_cal = model.predict_proba(xa)[:, 1]
                platt = LogisticRegression(max_iter=1000, random_state=29)
                platt.fit(_PlattRiskModel._logits(p_cal), ya)
                calibrated[name] = _PlattRiskModel(model, platt)
                scores[name] = float(brier_score_loss(
                    yc, calibrated[name].predict_proba(xc)[:, 1]))
            baseline = float(brier_score_loss(yc, np.full(len(yc), yy.mean())))
            winner = min(scores, key=scores.get)
            diagnostics[code] = {"brier": scores[winner], "baseline_brier": baseline,
                                 "model": winner,
                                 "calibration_batches": sorted(map(str, calibration_keys)),
                                 "validation_batches": sorted(map(str, check_keys)),
                                 "calibration_batch": str(sorted(map(str, calibration_keys))),
                                 "validation_batch": str(sorted(map(str, check_keys))),
                                 "n_train_observed": len(train_known),
                                 "n_calibration_observed": len(calibration_known),
                                 "n_check_observed": len(check_known)}
            if scores[winner] < baseline:
                models[code] = calibrated[winner]
        quality_train = [(r, float(r["reward"])) for r in train
                         if r.get("reward_update_eligible") is True
                         and r.get("reward") is not None
                         and np.isfinite(float(r["reward"]))]
        quality_check = [(r, float(r["reward"])) for r in check
                         if r.get("reward_update_eligible") is True
                         and r.get("reward") is not None
                         and np.isfinite(float(r["reward"]))]
        if len(quality_train) >= 30 and len(quality_check) >= 15:
            candidate_quality = RandomForestRegressor(
                n_estimators=80, min_samples_leaf=5, random_state=19, n_jobs=1)
            candidate_quality.fit(self._x([r for r, _ in quality_train]),
                                  [v for _, v in quality_train])
            observed_quality = np.array([v for _, v in quality_check])
            predicted_quality = candidate_quality.predict(
                self._x([r for r, _ in quality_check]))
            mse = float(np.mean((observed_quality - predicted_quality) ** 2))
            baseline_mse = float(np.mean((observed_quality - np.mean(
                [v for _, v in quality_train])) ** 2))
            diagnostics["quality"] = {"mse": mse, "baseline_mse": baseline_mse,
                                      "validation_batches": sorted(map(str, check_keys))}
            if mse < baseline_mse:
                self.quality = candidate_quality
        self.models = models
        self.batch_validation = diagnostics
        self.history_hash = hashlib.sha256(json.dumps(
            rows, sort_keys=True, default=str, ensure_ascii=False).encode()).hexdigest()
        self.ready = bool(models or self.quality)
        self.reason = "ready" if self.ready else "failed_batch_validation"
        return self

    def predict(self, expression: str) -> dict:
        if not self.ready:
            return {"state": "abstain", "reason": self.reason}
        row = {"expression": expression}
        x = self._x([row])
        risks = {code: float(model.predict_proba(x)[0, 1])
                 for code, model in self.models.items()}
        if self.quality is None:
            quality, uncertainty = None, None
        else:
            trees = np.array([tree.predict(x)[0]
                              for tree in self.quality.estimators_])
            quality, uncertainty = float(trees.mean()), float(trees.std())
        return {"state": "ready", "failure_risk": risks,
                "quality": quality, "uncertainty": uncertainty,
                "history_hash": self.history_hash,
                "batch_validation": self.batch_validation}


def gate_profile(record: dict) -> dict:
    """Inspectable evidence vector, not a probability of truth."""
    status = str(record.get("status") or "")
    m = record.get("metrics") or {}
    return {
        "validity": "fail" if status in {"proposal_invalid", "static_rejected",
                                             "lookahead_rejected", "engineering_failed",
                                             "minimum_legality_rejected"}
                    else "pass" if status in {"mine_passed", "mine_rejected",
                                              "cheap_accepted", "strict_trust_rejected",
                                              "full_passed", "full_rejected"}
                    else "insufficient",
        "predictability": m.get("ic_mean"),
        "stability": m.get("stability", m.get("state_consistency")),
        "novelty": m.get("novelty"),
        "tradability": m.get("turnover"),
        "failure_codes": failure_codes(record),
        "scope": {k: record.get(k) for k in
                  ("data_hash", "protocol_sha16", "universe", "date_range",
                   "code_version")},
    }


CHEAP_FEATURES = ("train_ic", "train_icir", "train_turnover", "train_coverage",
                  "train_stability", "novelty")


class CheapPerformanceSurrogate:
    """Stage B: use cheap development metrics to prioritize full validation.

    Only rows with an observed inner-development full-validation outcome train
    this model.  Unselected candidates remain unlabeled, not failed.
    """

    def __init__(self):
        self.ready = False
        self.reason = "not_fitted"
        self.model = None
        self.diagnostics = {}
        self.feature_names = list(structural_features("close")) + list(CHEAP_FEATURES)

    def _features(self, row: dict) -> list[float]:
        cheap = row.get("cheap_metrics") or {}
        if any(cheap.get(k) is None or not np.isfinite(float(cheap[k]))
               for k in CHEAP_FEATURES):
            raise ValueError("complete finite cheap development metrics required")
        structure = structural_features(row["expression"])
        return [structure[k] for k in structure] + [float(cheap[k]) for k in CHEAP_FEATURES]

    def fit(self, rows: list[dict], *, min_rows: int = 100) -> "CheapPerformanceSurrogate":
        self.ready = False
        self.reason = "insufficient_fully_validated_development_history"
        self.model = None
        self.diagnostics = {}
        observed = [r for r in rows if eligible_history(r)
                    and r.get("full_validation_complete") is True
                    and r.get("validation_scope") == "inner_development"
                    and type(r.get("full_validation_passed")) is bool]
        _one_scope(observed)
        usable = []
        for row in observed:
            try:
                usable.append((row, self._features(row)))
            except (ValueError, TypeError, KeyError):
                continue
        batches = _ordered_batch_keys([r for r, _ in usable])
        if len(usable) < min_rows or len(batches) < 4:
            return self
        partition = _chronological_partition([r for r, _ in usable], batches)
        if partition is None:
            return self
        train_keys, calibration_keys, check_keys = partition
        train = [(r, x) for r, x in usable if _batch_key(r) in train_keys]
        calibrate = [(r, x) for r, x in usable if _batch_key(r) in calibration_keys]
        check = [(r, x) for r, x in usable if _batch_key(r) in check_keys]
        if len(train) < 40 or len(calibrate) < 15 or len(check) < 15:
            return self
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import brier_score_loss
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        y = np.array([int(r["full_validation_passed"]) for r, _ in train])
        ya = np.array([int(r["full_validation_passed"]) for r, _ in calibrate])
        yc = np.array([int(r["full_validation_passed"]) for r, _ in check])
        if (y.sum() < 8 or len(y) - y.sum() < 8
                or ya.sum() < 3 or len(ya) - ya.sum() < 3):
            self.reason = "single_class_or_rare_outcome"
            return self
        model = make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=1000, random_state=23))
        model.fit(np.asarray([x for _, x in train]), y)
        p_cal = model.predict_proba(np.asarray([x for _, x in calibrate]))[:, 1]
        platt = LogisticRegression(max_iter=1000, random_state=29)
        platt.fit(_PlattRiskModel._logits(p_cal), ya)
        calibrated = _PlattRiskModel(model, platt)
        brier = float(brier_score_loss(
            yc, calibrated.predict_proba(np.asarray([x for _, x in check]))[:, 1]))
        baseline = float(brier_score_loss(yc, np.full(len(yc), y.mean())))
        self.diagnostics = {"brier": brier, "baseline_brier": baseline,
                            "calibration_batches": sorted(map(str, calibration_keys)),
                            "validation_batches": sorted(map(str, check_keys)),
                            "calibration_batch": str(sorted(map(str, calibration_keys))),
                            "validation_batch": str(sorted(map(str, check_keys))),
                            "n_train": len(train),
                            "n_calibration": len(calibrate),
                            "n_check": len(check)}
        if brier >= baseline:
            self.reason = "failed_batch_validation"
            return self
        self.model = calibrated
        self.ready = True
        self.reason = "ready"
        return self

    def predict(self, row: dict) -> dict:
        if not self.ready:
            return {"state": "abstain", "reason": self.reason}
        x = np.asarray([self._features(row)])
        p = float(self.model.predict_proba(x)[0, 1])
        return {"state": "ready", "pass_probability": p,
                "uncertainty": 1.0 - abs(2.0 * p - 1.0),
                "validation": self.diagnostics}


def select_full_validation(candidates: list[dict], model: CheapPerformanceSurrogate,
                           *, budget: int, rng, exploration_fraction: float = 0.25,
                           beta: float = 0.25) -> list[dict]:
    """Select real full evaluations; return draw probabilities for audit.

    Sequential probabilities are conditional on the remaining pool at each
    draw. They are not unconditional inclusion probabilities.
    """
    if not 0 <= exploration_fraction <= 1 or budget < 0:
        raise ValueError("invalid full-validation budget or exploration fraction")
    remaining = list(candidates)
    selected = []
    random_slots = round(min(budget, len(remaining)) * exploration_fraction)
    for slot in range(min(budget, len(remaining))):
        explore = slot < random_slots or not model.ready
        if explore:
            index = rng.randrange(len(remaining))
            priority = None
            branch = "uniform_exploration"
            draw_probability = 1.0 / len(remaining)
        else:
            ranked = []
            for index_, row in enumerate(remaining):
                prediction = model.predict(row)
                cost = float(row.get("estimated_full_cost_s", 1.0))
                if not np.isfinite(cost) or cost <= 0:
                    raise ValueError("positive finite full-evaluation cost required")
                priority_ = (prediction["pass_probability"]
                             + beta * prediction["uncertainty"]) / cost
                ranked.append((priority_, index_))
            priority, index = max(ranked)
            branch = "surrogate_priority"
            draw_probability = 1.0
        row = remaining.pop(index)
        selected.append({"candidate": row, "selection_branch": branch,
                         "conditional_draw_probability": draw_probability,
                         "acquisition": priority, "slot": slot})
    return selected
