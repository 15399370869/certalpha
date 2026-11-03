"""Causal A/B/C/D experiment design for tsfresh and optional GA.

The module deliberately separates four questions: the hand-crafted baseline,
raw tsfresh information, diversity-pruned tsfresh information, and the marginal
value of genetic combinations.  Feature extraction is unsupervised; every
label-aware operation must be fitted on a supplied training fold.  The sealed
holdout is not a valid input to this module.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROTOCOL = (ROOT / "profiles" / "pku_certalpha" /
                    "tsfresh_abcd_protocol_v1.json")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class TSFreshExperimentError(RuntimeError):
    """The staged tsfresh experiment violates its frozen design."""


@dataclass(frozen=True)
class FeatureGenome:
    """Auditable nonlinear combination of two arm-C features.

    This is the compatibility layer between tsfresh columns and the project's
    existing gene-splice discipline.  It deliberately does not widen the
    factor-expression DSL: genomes may only reference columns admitted by arm
    C and one of the frozen, bounded operators below.
    """

    operator: str
    left: str
    right: str
    fitness: float = float("nan")
    direction: int = 1

    @property
    def expression(self) -> str:
        return f"{self.operator}({self.left},{self.right})"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"expression": self.expression}


_GA_OPERATORS = ("product", "abs_difference", "minimum", "maximum")


def transform_feature_genomes(features: pd.DataFrame,
                              genomes: Sequence[FeatureGenome]) -> pd.DataFrame:
    """Apply already selected genomes without fitting or reading a target."""
    x = _numeric_frame(features)
    columns: dict[str, pd.Series] = {}
    for genome in genomes:
        if genome.operator not in _GA_OPERATORS:
            raise TSFreshExperimentError(f"unsupported feature genome: {genome.operator}")
        if genome.left not in x or genome.right not in x:
            raise TSFreshExperimentError("feature genome references a non-arm-C column")
        left, right = x[genome.left], x[genome.right]
        if genome.operator == "product":
            value = left * right
        elif genome.operator == "abs_difference":
            value = (left - right).abs()
        elif genome.operator == "minimum":
            value = pd.concat([left, right], axis=1).min(axis=1)
        else:
            value = pd.concat([left, right], axis=1).max(axis=1)
        columns[f"ga::{genome.expression}"] = value * int(genome.direction)
    return pd.DataFrame(columns, index=x.index)


class FeatureSpaceGASearch:
    """Fixed-budget, train-only GA adapter for precomputed tsfresh features.

    The population/tournament/crossover/mutation mechanics mirror the current
    gene-splice search, while its genes are arm-C feature names instead of raw
    OHLC DSL fragments.  Test/outer targets are structurally absent.
    """

    def __init__(self, features_train: pd.DataFrame, target_train: pd.Series,
                 dates_train: pd.Series, *, population: int = 40,
                 generations: int = 12, seed: int = 42,
                 max_output: int = 20, tournament: int = 4):
        if not (features_train.index.equals(target_train.index)
                and features_train.index.equals(dates_train.index)):
            raise TSFreshExperimentError("GA train inputs must share one index")
        if features_train.shape[1] < 2:
            raise TSFreshExperimentError("GA requires at least two arm-C features")
        if population < 4 or generations < 1 or max_output < 1:
            raise TSFreshExperimentError("invalid GA budget")
        self.x = _numeric_frame(features_train)
        self.y = pd.to_numeric(target_train, errors="coerce")
        self.dates = pd.to_datetime(dates_train)
        self.population = int(population)
        self.generations = int(generations)
        self.max_output = int(max_output)
        self.tournament = int(tournament)
        self.rng = random.Random(int(seed))
        self.attempts: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []

    def _random_spec(self) -> FeatureGenome:
        left, right = self.rng.sample(list(self.x.columns), 2)
        return FeatureGenome(self.rng.choice(_GA_OPERATORS), left, right)

    def _fitness(self, spec: FeatureGenome) -> FeatureGenome:
        raw = transform_feature_genomes(self.x, [spec]).iloc[:, 0]
        daily: list[float] = []
        for _, positions in self.dates.groupby(self.dates).groups.items():
            loc = list(positions)
            value = _spearman(raw.loc[loc].to_numpy(dtype=float),
                              self.y.loc[loc].to_numpy(dtype=float))
            if value is not None:
                daily.append(float(value))
        signed = float(np.mean(daily)) if daily else float("nan")
        direction = 1 if not math.isfinite(signed) or signed >= 0 else -1
        fitness = abs(signed) if math.isfinite(signed) else -math.inf
        out = FeatureGenome(spec.operator, spec.left, spec.right,
                            fitness=fitness, direction=direction)
        self.attempts.append({
            "expression": out.expression,
            "fitness_abs_mean_daily_rankic": (None if not math.isfinite(fitness)
                                                else fitness),
            "direction": direction,
        })
        return out

    def _child(self, a: FeatureGenome, b: FeatureGenome) -> FeatureGenome:
        child = FeatureGenome(
            operator=self.rng.choice([a.operator, b.operator]),
            left=self.rng.choice([a.left, b.left]),
            right=self.rng.choice([a.right, b.right]),
        )
        if child.left == child.right or self.rng.random() < 0.35:
            field = self.rng.choice(["operator", "left", "right"])
            if field == "operator":
                child = FeatureGenome(self.rng.choice(_GA_OPERATORS), child.left, child.right)
            elif field == "left":
                child = FeatureGenome(child.operator, self.rng.choice(list(self.x.columns)), child.right)
            else:
                child = FeatureGenome(child.operator, child.left, self.rng.choice(list(self.x.columns)))
        if child.left == child.right:
            child = self._random_spec()
        return child

    def run(self) -> dict[str, Any]:
        population = [self._fitness(self._random_spec())
                      for _ in range(self.population)]
        for generation in range(self.generations):
            population.sort(key=lambda g: (-g.fitness, g.expression))
            elite_n = max(2, self.population // 4)
            next_population = population[:elite_n]
            while len(next_population) < self.population:
                k = min(self.tournament, len(population))
                parent_a = max(self.rng.sample(population, k=k), key=lambda g: g.fitness)
                parent_b = max(self.rng.sample(population, k=k), key=lambda g: g.fitness)
                next_population.append(self._fitness(self._child(parent_a, parent_b)))
            population = next_population
            best = max(population, key=lambda g: g.fitness)
            self.history.append({"generation": generation,
                                 "best_fitness": best.fitness,
                                 "best_expression": best.expression})
        unique: dict[str, FeatureGenome] = {}
        for genome in sorted(population, key=lambda g: (-g.fitness, g.expression)):
            unique.setdefault(genome.expression, genome)
        selected = list(unique.values())[:self.max_output]
        return {
            "schema": "certalpha.tsfresh-feature-ga/v1",
            "scope": "training_fold_only",
            "population": self.population,
            "generations": self.generations,
            "proposal_attempt_count": len(self.attempts),
            "selected": [genome.to_dict() for genome in selected],
            "history": self.history,
            "claim_boundary": (
                "The GA saw only the supplied training fold. Selection does not "
                "establish outer-fold or sealed-holdout improvement."),
        }


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str).encode("utf-8")


def content_hash(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def load_protocol(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path or DEFAULT_PROTOCOL)
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise TSFreshExperimentError(f"cannot load tsfresh protocol: {p}: {exc}") from exc
    if doc.get("schema") != "certalpha.tsfresh-abcd-protocol/v1":
        raise TSFreshExperimentError("unsupported tsfresh experiment schema")
    if doc.get("status") != "registered_design_not_executed":
        raise TSFreshExperimentError("tsfresh experiment is not a registered design")
    arms = doc.get("arms") or {}
    if list(arms) != ["A", "B", "C", "D"]:
        raise TSFreshExperimentError("arms must be ordered A/B/C/D")
    if doc.get("sealed_holdout", {}).get("access_allowed") is not False:
        raise TSFreshExperimentError("design must not access the sealed holdout")
    if arms["D"].get("execution_default") != "BLOCKED_PENDING_BC_GATE":
        raise TSFreshExperimentError("GA must be blocked until B/C evidence passes")
    doc["_protocol_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return doc


def _validate_panels(panels: Mapping[str, pd.DataFrame], required: Sequence[str]) -> None:
    missing = [name for name in required if name not in panels]
    if missing:
        raise TSFreshExperimentError(f"missing source panels: {missing}")
    first = panels[required[0]]
    if not isinstance(first, pd.DataFrame) or first.empty:
        raise TSFreshExperimentError("source panels must be non-empty DataFrames")
    if first.index.has_duplicates or first.columns.has_duplicates:
        raise TSFreshExperimentError("source panel labels must be unique")
    idx = pd.DatetimeIndex(first.index)
    if not idx.is_monotonic_increasing:
        raise TSFreshExperimentError("source panel dates must be increasing")
    for name in required[1:]:
        frame = panels[name]
        if not frame.index.equals(first.index) or not frame.columns.equals(first.columns):
            raise TSFreshExperimentError(f"source panel misalignment: {name}")


def build_causal_windows(
    panels: Mapping[str, pd.DataFrame], *,
    asof_dates: Sequence[Any] | None = None,
    lookback: int = 60,
    minimum_observations: int = 40,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build tsfresh samples using observations no later than each sample as-of.

    Returns a wide tsfresh input table and a sample map.  Targets and future
    returns are intentionally not accepted by this function.
    """
    required = ("close", "high", "low", "volume", "amount")
    _validate_panels(panels, required)
    if int(lookback) < 2 or int(minimum_observations) < 2:
        raise TSFreshExperimentError("lookback/minimum_observations must be >= 2")
    if int(minimum_observations) > int(lookback):
        raise TSFreshExperimentError("minimum_observations exceeds lookback")
    close = panels["close"].astype(float)
    high, low = panels["high"].astype(float), panels["low"].astype(float)
    volume, amount = panels["volume"].astype(float), panels["amount"].astype(float)
    signals = {
        "return_1d": close.pct_change(fill_method=None),
        "abs_return_1d": close.pct_change(fill_method=None).abs(),
        "log_volume_change": np.log1p(volume.clip(lower=0)).diff(),
        "log_amount_change": np.log1p(amount.clip(lower=0)).diff(),
        "high_low_range": (high - low) / close.where(close.abs() > 1e-12),
    }
    index = pd.DatetimeIndex(close.index)
    requested = index if asof_dates is None else pd.DatetimeIndex(asof_dates)
    unknown = requested.difference(index)
    if len(unknown):
        raise TSFreshExperimentError(f"asof dates not in source index: {list(unknown[:3])}")
    rows: list[pd.DataFrame] = []
    sample_rows: list[dict[str, Any]] = []
    for asof in requested:
        end_pos = int(index.get_loc(asof))
        start_pos = max(0, end_pos - int(lookback) + 1)
        window_dates = index[start_pos:end_pos + 1]
        if len(window_dates) < int(minimum_observations):
            continue
        for code in close.columns:
            part = pd.DataFrame({name: panel.loc[window_dates, code]
                                 for name, panel in signals.items()},
                                index=window_dates)
            # tsfresh rejects missing value columns.  Drop only incomplete
            # historical rows inside this sample window: no forward/backward
            # fill is allowed, so the operation remains prefix-causal.
            part = part.dropna(axis=0, how="any")
            observed = int(len(part))
            if observed < int(minimum_observations):
                continue
            sample_id = f"{pd.Timestamp(asof).isoformat()}|{code}"
            part.insert(0, "time", part.index)
            part.insert(0, "sample_id", sample_id)
            rows.append(part.reset_index(drop=True))
            sample_rows.append({
                "sample_id": sample_id,
                "asof": pd.Timestamp(asof),
                "security_id": str(code),
                "window_start": pd.Timestamp(window_dates[0]),
                "window_end": pd.Timestamp(window_dates[-1]),
                "n_calendar_rows": int(len(window_dates)),
                "n_observed_rows": observed,
            })
    if not rows:
        raise TSFreshExperimentError("no causal windows satisfy the frozen requirements")
    long = pd.concat(rows, ignore_index=True)
    sample_map = pd.DataFrame(sample_rows).set_index("sample_id", drop=False)
    if (sample_map["window_end"] > sample_map["asof"]).any():
        raise TSFreshExperimentError("future observation entered a tsfresh window")
    return long, sample_map


def extract_tsfresh_features(long: pd.DataFrame, *,
                             protocol: Mapping[str, Any] | None = None,
                             n_jobs: int = 0) -> pd.DataFrame:
    """Extract unsupervised features with the exact registered tsfresh version."""
    protocol = dict(protocol or load_protocol())
    required = {"sample_id", "time"}
    if not required <= set(long.columns):
        raise TSFreshExperimentError(f"tsfresh input lacks {sorted(required-set(long.columns))}")
    if any(name.lower() in {"target", "label", "y", "future_return"}
           for name in long.columns):
        raise TSFreshExperimentError("targets cannot enter unsupervised feature extraction")
    try:
        package = importlib.import_module("tsfresh")
        extraction = importlib.import_module("tsfresh.feature_extraction")
    except ImportError as exc:
        raise TSFreshExperimentError(
            "tsfresh is not installed; keep the campaign plan-only until the "
            "registered optional environment is built") from exc
    expected = str(protocol["dependency"]["version"])
    if str(getattr(package, "__version__", "")) != expected:
        raise TSFreshExperimentError(
            f"tsfresh version mismatch: expected={expected}, "
            f"actual={getattr(package, '__version__', None)!r}")
    settings_name = str(protocol["extraction"]["settings"])
    if settings_name != "EfficientFCParameters":
        raise TSFreshExperimentError("only the registered efficient setting is supported")
    settings = extraction.EfficientFCParameters()
    result = package.extract_features(
        long, column_id="sample_id", column_sort="time",
        default_fc_parameters=settings, disable_progressbar=True,
        n_jobs=int(n_jobs),
    )
    return result.sort_index(axis=0).sort_index(axis=1)


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 3:
        return None
    ar = pd.Series(a[mask]).rank(method="average").to_numpy()
    br = pd.Series(b[mask]).rank(method="average").to_numpy()
    if float(np.std(ar)) <= 1e-12 or float(np.std(br)) <= 1e-12:
        return None
    value = float(np.corrcoef(ar, br)[0, 1])
    return value if math.isfinite(value) else None


def _numeric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.index.has_duplicates:
        raise TSFreshExperimentError("feature sample index must be unique")
    converted = frame.apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan)
    return converted


def assess_tsfresh_novelty(baseline_train: pd.DataFrame,
                           tsfresh_train: pd.DataFrame,
                           target_train: pd.Series, *,
                           max_baseline_abs_corr: float = 0.90,
                           minimum_common: int = 40) -> dict[str, Any]:
    """Measure whether tsfresh has information outside the baseline on train only."""
    if not (baseline_train.index.equals(tsfresh_train.index)
            and baseline_train.index.equals(target_train.index)):
        raise TSFreshExperimentError("novelty inputs must share the same train-only index")
    a, b = _numeric_frame(baseline_train), _numeric_frame(tsfresh_train)
    y = pd.to_numeric(target_train, errors="coerce").to_numpy(dtype=float)
    details: list[dict[str, Any]] = []
    for name in b.columns:
        values = b[name].to_numpy(dtype=float)
        correlations = []
        for base_name in a.columns:
            corr = _spearman(values, a[base_name].to_numpy(dtype=float))
            if corr is not None:
                correlations.append(abs(corr))
        max_corr = max(correlations) if correlations else 0.0
        mask = np.isfinite(values) & np.isfinite(y)
        base_values = a.to_numpy(dtype=float)
        mask &= np.all(np.isfinite(base_values), axis=1)
        residual_ic = None
        if int(mask.sum()) >= int(minimum_common):
            design = np.column_stack([
                np.ones(int(mask.sum())), base_values[mask],
            ])
            coefficients = np.linalg.lstsq(design, values[mask], rcond=None)[0]
            residual = values[mask] - design @ coefficients
            residual_ic = _spearman(residual, y[mask])
        details.append({
            "feature": str(name), "max_abs_corr_to_baseline": float(max_corr),
            "residual_rankic": residual_ic,
            "novel": bool(max_corr <= float(max_baseline_abs_corr)
                          and residual_ic is not None),
        })
    novel = [row for row in details if row["novel"]]
    residuals = [abs(float(row["residual_rankic"])) for row in novel
                 if row["residual_rankic"] is not None]
    return {
        "schema": "certalpha.tsfresh-novelty/v1",
        "scope": "training_fold_only",
        "baseline_feature_count": int(a.shape[1]),
        "tsfresh_feature_count": int(b.shape[1]),
        "novel_feature_count": len(novel),
        "median_abs_residual_rankic": (None if not residuals
                                        else float(np.median(residuals))),
        "thresholds": {
            "max_baseline_abs_corr": float(max_baseline_abs_corr),
            "minimum_common": int(minimum_common),
        },
        "features": details,
        "claim_boundary": (
            "Novelty is conditional on the supplied training fold and baseline. "
            "It is not independent OOS efficacy."),
    }


def select_diverse_features(features_train: pd.DataFrame,
                            target_train: pd.Series, *, max_features: int,
                            max_pair_abs_corr: float = 0.85,
                            minimum_common: int = 40) -> dict[str, Any]:
    """Greedy train-fold-only relevance ordering with correlation pruning."""
    if not features_train.index.equals(target_train.index):
        raise TSFreshExperimentError("diversity selection must use aligned train rows")
    if int(max_features) <= 0:
        raise TSFreshExperimentError("max_features must be positive")
    x = _numeric_frame(features_train)
    y = pd.to_numeric(target_train, errors="coerce").to_numpy(dtype=float)
    scored: list[tuple[float, str, float]] = []
    for name in x.columns:
        values = x[name].to_numpy(dtype=float)
        common = np.isfinite(values) & np.isfinite(y)
        if int(common.sum()) < int(minimum_common):
            continue
        score = _spearman(values, y)
        if score is not None:
            scored.append((abs(score), str(name), float(score)))
    scored.sort(key=lambda row: (-row[0], row[1]))
    selected: list[str] = []
    rejected: list[dict[str, Any]] = []
    for _, name, score in scored:
        if len(selected) >= int(max_features):
            break
        closest = None
        for kept in selected:
            corr = _spearman(x[name].to_numpy(dtype=float),
                             x[kept].to_numpy(dtype=float))
            if corr is not None and (closest is None or abs(corr) > closest[1]):
                closest = (kept, abs(corr))
        if closest is not None and closest[1] > float(max_pair_abs_corr):
            rejected.append({"feature": name, "duplicate_of": closest[0],
                             "abs_corr": float(closest[1])})
            continue
        selected.append(name)
    return {
        "schema": "certalpha.tsfresh-diversity-selection/v1",
        "scope": "training_fold_only",
        "selected_features": selected,
        "selected_count": len(selected),
        "eligible_count": len(scored),
        "rejected_for_redundancy": rejected,
        "max_pair_abs_corr": float(max_pair_abs_corr),
        "feature_target_rankic": {name: score for _, name, score in scored},
    }


def ga_admission(novelty: Mapping[str, Any], diversity: Mapping[str, Any], *,
                 b_mean_inner_rankic: float,
                 c_mean_inner_rankic: float,
                 protocol: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Decide whether arm D may start; it never executes GA itself."""
    protocol = dict(protocol or load_protocol())
    gate = protocol["ga_admission_gate"]
    reasons: list[str] = []
    if int(novelty.get("novel_feature_count", 0)) < int(gate["min_novel_features"]):
        reasons.append("too_few_novel_tsfresh_features")
    residual = novelty.get("median_abs_residual_rankic")
    if residual is None or float(residual) < float(gate["min_median_abs_residual_rankic"]):
        reasons.append("insufficient_residual_information")
    b_count = int(novelty.get("tsfresh_feature_count", 0))
    c_count = int(diversity.get("selected_count", 0))
    if b_count <= 0 or c_count / b_count > float(gate["max_c_to_b_feature_ratio"]):
        reasons.append("diversity_did_not_reduce_feature_count_enough")
    required_retention = float(gate["min_c_to_b_quality_retention"])
    if float(b_mean_inner_rankic) > 0:
        retention = float(c_mean_inner_rankic) / float(b_mean_inner_rankic)
        if retention < required_retention:
            reasons.append("diversity_did_not_retain_quality")
    elif float(c_mean_inner_rankic) < float(b_mean_inner_rankic):
        reasons.append("diversity_worsened_nonpositive_quality")
    return {
        "schema": "certalpha.tsfresh-ga-admission/v1",
        "status": "ADMITTED" if not reasons else "BLOCKED",
        "reasons": reasons,
        "arm_d_execution_allowed": not reasons,
        "claim_boundary": (
            "Admission only authorizes a fixed-budget development experiment; "
            "it is not evidence that GA improves factors."),
    }


def build_experiment_plan(*, data_manifest_sha256: str,
                          split_manifest_sha256: str,
                          baseline_feature_manifest_sha256: str,
                          code_sha256: str,
                          protocol: Mapping[str, Any] | None = None) -> dict[str, Any]:
    protocol = dict(protocol or load_protocol())
    hashes = {
        "data_manifest_sha256": data_manifest_sha256,
        "split_manifest_sha256": split_manifest_sha256,
        "baseline_feature_manifest_sha256": baseline_feature_manifest_sha256,
        "code_sha256": code_sha256,
    }
    bad = [key for key, value in hashes.items() if not _HEX64.fullmatch(str(value))]
    if bad:
        raise TSFreshExperimentError(f"plan hashes must be 64 lowercase hex: {bad}")
    core = {
        "schema": "certalpha.tsfresh-abcd-plan/v1",
        "status": "REGISTERED_NOT_EXECUTED",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol["_protocol_sha256"],
        "bindings": hashes,
        "arms": protocol["arms"],
        "comparison_order": protocol["comparison_order"],
        "sealed_holdout_accessed": False,
        "ga_status": "BLOCKED_PENDING_BC_GATE",
        "authorized_claim": (
            "An A/B/C/D experiment has been preregistered; no performance or "
            "incremental-information result has been established."),
    }
    return {**core, "plan_sha256": content_hash(core)}


def verify_experiment_plan(plan: Mapping[str, Any], *,
                           protocol: Mapping[str, Any] | None = None) -> None:
    protocol = dict(protocol or load_protocol())
    doc = dict(plan)
    stored = str(doc.pop("plan_sha256", ""))
    if not _HEX64.fullmatch(stored) or content_hash(doc) != stored:
        raise TSFreshExperimentError("experiment plan hash mismatch")
    if plan.get("protocol_sha256") != protocol["_protocol_sha256"]:
        raise TSFreshExperimentError("experiment plan protocol mismatch")
    if plan.get("sealed_holdout_accessed") is not False:
        raise TSFreshExperimentError("sealed holdout access invalidates the plan")
    if plan.get("ga_status") != "BLOCKED_PENDING_BC_GATE":
        raise TSFreshExperimentError("GA cannot be pre-authorized")


__all__ = [
    "FeatureGenome", "FeatureSpaceGASearch", "TSFreshExperimentError",
    "assess_tsfresh_novelty", "build_causal_windows",
    "build_experiment_plan", "content_hash", "extract_tsfresh_features",
    "ga_admission", "load_protocol", "select_diverse_features",
    "transform_feature_genomes", "verify_experiment_plan",
]
