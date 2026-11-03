"""Restricted formula DSL for precomputed tsfresh feature columns.

This module intentionally does *not* extend the project's OHLCVA expression
language.  A run-scoped registry maps every extracted tsfresh column to a
stable opaque alias.  The parser accepts only those aliases and a small,
versioned operator whitelist.  Attribute access, subscripts, literals and
arbitrary Python calls are structurally impossible.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import random
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Collection, Mapping, Sequence

import numpy as np
import pandas as pd


class TSFreshFormulaError(ValueError):
    """A formula or registry violates the restricted tsfresh DSL contract."""


UNARY_OPERATORS = ("rank", "abs", "neg")
BINARY_OPERATORS = ("add", "sub", "mul", "min2", "max2")
COMMUTATIVE_OPERATORS = frozenset({"add", "mul", "min2", "max2"})
OPERATOR_ARITY = ({name: 1 for name in UNARY_OPERATORS}
                  | {name: 2 for name in BINARY_OPERATORS})


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str).encode("utf-8")


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def build_feature_registry(columns: Sequence[Any]) -> dict[str, Any]:
    """Create a deterministic alias registry covering every extracted column."""
    names = [str(column) for column in columns]
    if not names or len(names) != len(set(names)):
        raise TSFreshFormulaError("tsfresh feature names must be non-empty and unique")
    ordered = sorted(names)
    width = max(4, len(str(len(ordered) - 1)))
    entries: list[dict[str, Any]] = []
    for ordinal, original_name in enumerate(ordered):
        alias = f"tf_{ordinal:0{width}d}"
        pieces = original_name.split("__", 1)
        entries.append({
            "ordinal": ordinal,
            "alias": alias,
            "original_name": original_name,
            "original_name_sha256": _sha256_text(original_name),
            "source_kind": pieces[0],
            "calculator_spec": pieces[1] if len(pieces) == 2 else "",
        })
    core = {
        "schema": "certalpha.tsfresh-feature-registry/v1",
        "feature_count": len(entries),
        "entries": entries,
    }
    core["registry_sha256"] = hashlib.sha256(_canonical_bytes(core)).hexdigest()
    validate_feature_registry(core)
    return core


def validate_feature_registry(registry: Mapping[str, Any]) -> None:
    if registry.get("schema") != "certalpha.tsfresh-feature-registry/v1":
        raise TSFreshFormulaError("unsupported tsfresh feature registry schema")
    entries = list(registry.get("entries") or [])
    if int(registry.get("feature_count", -1)) != len(entries) or not entries:
        raise TSFreshFormulaError("registry feature count is invalid")
    aliases: set[str] = set()
    names: set[str] = set()
    for ordinal, entry in enumerate(entries):
        if entry.get("ordinal") != ordinal:
            raise TSFreshFormulaError("registry ordinals must be contiguous")
        alias, name = str(entry.get("alias", "")), str(entry.get("original_name", ""))
        if not alias.startswith("tf_") or not alias[3:].isdigit():
            raise TSFreshFormulaError(f"invalid registry alias: {alias}")
        if alias in aliases or name in names:
            raise TSFreshFormulaError("registry aliases and original names must be unique")
        if entry.get("original_name_sha256") != _sha256_text(name):
            raise TSFreshFormulaError(f"feature-name hash mismatch: {alias}")
        aliases.add(alias)
        names.add(name)
    core = {key: value for key, value in registry.items() if key != "registry_sha256"}
    expected = hashlib.sha256(_canonical_bytes(core)).hexdigest()
    if registry.get("registry_sha256") != expected:
        raise TSFreshFormulaError("registry content hash mismatch")


@dataclass(frozen=True)
class CompiledFeatureRegistry:
    """Once-validated immutable lookup used in high-volume formula evaluation."""

    registry_sha256: str
    feature_count: int
    alias_names: Mapping[str, str]
    name_aliases: Mapping[str, str]


def compile_feature_registry(registry: Mapping[str, Any]) -> CompiledFeatureRegistry:
    validate_feature_registry(registry)
    aliases = {str(row["alias"]): str(row["original_name"])
               for row in registry["entries"]}
    return CompiledFeatureRegistry(
        registry_sha256=str(registry["registry_sha256"]),
        feature_count=int(registry["feature_count"]),
        alias_names=MappingProxyType(aliases),
        name_aliases=MappingProxyType({name: alias for alias, name in aliases.items()}),
    )


RegistryLike = Mapping[str, Any] | CompiledFeatureRegistry


def alias_to_name(registry: RegistryLike) -> Mapping[str, str]:
    if isinstance(registry, CompiledFeatureRegistry):
        return registry.alias_names
    return compile_feature_registry(registry).alias_names


def name_to_alias(registry: RegistryLike) -> Mapping[str, str]:
    if isinstance(registry, CompiledFeatureRegistry):
        return registry.name_aliases
    return compile_feature_registry(registry).name_aliases


def _registry_hash(registry: RegistryLike) -> str:
    if isinstance(registry, CompiledFeatureRegistry):
        return registry.registry_sha256
    validate_feature_registry(registry)
    return str(registry["registry_sha256"])


@dataclass(frozen=True)
class FormulaSpec:
    expression: str
    canonical_expression: str
    ast_hash: str
    depth: int
    leaf_count: int
    unique_aliases: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "expression": self.expression,
            "canonical_expression": self.canonical_expression,
            "ast_hash": self.ast_hash,
            "depth": self.depth,
            "leaf_count": self.leaf_count,
            "unique_aliases": list(self.unique_aliases),
        }


def _inspect_node(node: ast.AST, allowed_aliases: Collection[str]) -> tuple[str, int, list[str]]:
    if isinstance(node, ast.Name):
        if node.id not in allowed_aliases:
            raise TSFreshFormulaError(f"unregistered tsfresh alias: {node.id}")
        return node.id, 1, [node.id]
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        raise TSFreshFormulaError("only registered aliases and whitelisted function calls are allowed")
    operator = node.func.id
    if operator not in OPERATOR_ARITY:
        raise TSFreshFormulaError(f"operator is not allowed: {operator}")
    if node.keywords or len(node.args) != OPERATOR_ARITY[operator]:
        raise TSFreshFormulaError(f"invalid arity for {operator}")
    inspected = [_inspect_node(arg, allowed_aliases) for arg in node.args]
    canonical_args = [item[0] for item in inspected]
    if operator in COMMUTATIVE_OPERATORS:
        canonical_args.sort()
    canonical = f"{operator}({','.join(canonical_args)})"
    depth = 1 + max(item[1] for item in inspected)
    aliases = [alias for item in inspected for alias in item[2]]
    return canonical, depth, aliases


def parse_formula(expression: str, registry: RegistryLike, *,
                  max_depth: int = 4, max_leaves: int = 4,
                  max_unique_aliases: int = 4) -> FormulaSpec:
    """Parse and validate one formula without evaluating arbitrary code."""
    if not isinstance(expression, str) or not expression.strip():
        raise TSFreshFormulaError("formula must be a non-empty string")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise TSFreshFormulaError(f"invalid formula syntax: {exc.msg}") from exc
    canonical, depth, aliases = _inspect_node(tree.body, alias_to_name(registry))
    unique = tuple(sorted(set(aliases)))
    if depth > int(max_depth):
        raise TSFreshFormulaError(f"formula depth {depth} exceeds {max_depth}")
    if len(aliases) > int(max_leaves):
        raise TSFreshFormulaError(f"formula leaves {len(aliases)} exceeds {max_leaves}")
    if len(unique) > int(max_unique_aliases):
        raise TSFreshFormulaError("formula references too many distinct features")
    return FormulaSpec(
        expression=expression.strip(), canonical_expression=canonical,
        ast_hash=_sha256_text(canonical), depth=depth,
        leaf_count=len(aliases), unique_aliases=unique,
    )


def _evaluate_node(node: ast.AST, features: pd.DataFrame, dates: pd.Series,
                   aliases: Mapping[str, str]) -> pd.Series:
    if isinstance(node, ast.Name):
        return pd.to_numeric(features[aliases[node.id]], errors="coerce")
    operator = node.func.id  # structurally validated by parse_formula
    values = [_evaluate_node(arg, features, dates, aliases) for arg in node.args]
    if operator == "rank":
        return values[0].groupby(dates).rank(method="average", pct=True)
    if operator == "abs":
        return values[0].abs()
    if operator == "neg":
        return -values[0]
    if operator == "add":
        return values[0] + values[1]
    if operator == "sub":
        return values[0] - values[1]
    if operator == "mul":
        return values[0] * values[1]
    if operator == "min2":
        return pd.Series(np.minimum(values[0], values[1]), index=features.index)
    if operator == "max2":
        return pd.Series(np.maximum(values[0], values[1]), index=features.index)
    raise TSFreshFormulaError(f"operator is not implemented: {operator}")


def evaluate_formula(expression: str, features: pd.DataFrame, dates: pd.Series,
                     registry: RegistryLike, *, max_depth: int = 4,
                     max_leaves: int = 4) -> pd.Series:
    """Evaluate a validated formula against precomputed tsfresh columns."""
    if not features.index.equals(dates.index):
        raise TSFreshFormulaError("feature and date indexes must match")
    aliases = alias_to_name(registry)
    spec = parse_formula(expression, registry, max_depth=max_depth,
                         max_leaves=max_leaves)
    missing = [aliases[alias] for alias in spec.unique_aliases
               if aliases[alias] not in features.columns]
    if missing:
        raise TSFreshFormulaError(f"formula feature is absent from the supplied frame: {missing[0]}")
    tree = ast.parse(spec.expression, mode="eval")
    value = _evaluate_node(tree.body, features, pd.to_datetime(dates), aliases)
    return pd.to_numeric(value, errors="coerce").replace([np.inf, -np.inf], np.nan)


def evaluate_formulas(expressions: Sequence[str], features: pd.DataFrame,
                      dates: pd.Series, registry: RegistryLike, *,
                      max_depth: int = 4, max_leaves: int = 4) -> pd.DataFrame:
    columns: dict[str, pd.Series] = {}
    for expression in expressions:
        spec = parse_formula(expression, registry, max_depth=max_depth,
                             max_leaves=max_leaves)
        key = f"dsl::{spec.ast_hash[:16]}"
        if key not in columns:
            columns[key] = evaluate_formula(
                expression, features, dates, registry,
                max_depth=max_depth, max_leaves=max_leaves)
    return pd.DataFrame(columns, index=features.index)


def identity_formula_frame(original_names: Sequence[str], features: pd.DataFrame,
                           dates: pd.Series, registry: RegistryLike) -> tuple[pd.DataFrame, list[str]]:
    """Round-trip selected original columns through their DSL aliases."""
    inverse = name_to_alias(registry)
    unknown = [name for name in original_names if name not in inverse]
    if unknown:
        raise TSFreshFormulaError(f"feature is not represented in registry: {unknown[0]}")
    expressions = [inverse[name] for name in original_names]
    values = {name: evaluate_formula(alias, features, dates, registry)
              for name, alias in zip(original_names, expressions)}
    return pd.DataFrame(values, index=features.index), expressions


def _spearman(left: pd.Series, right: pd.Series) -> float | None:
    valid = left.notna() & right.notna()
    if int(valid.sum()) < 10 or left[valid].nunique() < 2 or right[valid].nunique() < 2:
        return None
    value = left[valid].corr(right[valid], method="spearman")
    return None if pd.isna(value) else float(value)


@dataclass(frozen=True)
class ScoredFormula:
    spec: FormulaSpec
    signed_mean_daily_rankic: float
    fitness: float
    direction: int

    def to_dict(self) -> dict[str, Any]:
        return (self.spec.to_dict()
                | {"signed_mean_daily_rankic": self.signed_mean_daily_rankic,
                   "fitness_abs_mean_daily_rankic": self.fitness,
                   "direction": self.direction})


class RestrictedFormulaGASearch:
    """Train-fold-only GA over the run-scoped tsfresh formula DSL."""

    def __init__(self, features_train: pd.DataFrame, target_train: pd.Series,
                 dates_train: pd.Series, registry: RegistryLike, *,
                 leaf_aliases: Sequence[str], population: int = 24,
                 generations: int = 8, seed: int = 42, max_output: int = 20,
                 tournament: int = 4, max_depth: int = 3,
                 max_leaves: int = 4):
        if not (features_train.index.equals(target_train.index)
                and features_train.index.equals(dates_train.index)):
            raise TSFreshFormulaError("GA train inputs must share one index")
        if population < 4 or generations < 1 or max_output < 1:
            raise TSFreshFormulaError("invalid restricted-formula GA budget")
        registered = alias_to_name(registry)
        leaves = tuple(dict.fromkeys(str(alias) for alias in leaf_aliases))
        if len(leaves) < 2 or any(alias not in registered for alias in leaves):
            raise TSFreshFormulaError("GA leaves must be at least two registered aliases")
        required = [registered[alias] for alias in leaves]
        if any(name not in features_train.columns for name in required):
            raise TSFreshFormulaError("GA leaf is absent from its training feature frame")
        self.x = features_train
        self.y = pd.to_numeric(target_train, errors="coerce")
        self.dates = pd.to_datetime(dates_train)
        self.registry = registry
        self.leaves = leaves
        self.population = int(population)
        self.generations = int(generations)
        self.max_output = int(max_output)
        self.tournament = int(tournament)
        self.max_depth = int(max_depth)
        self.max_leaves = int(max_leaves)
        self.rng = random.Random(int(seed))
        self.attempts: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []

    def _random_formula(self, depth: int | None = None) -> str:
        depth = self.max_depth if depth is None else int(depth)
        if depth <= 1 or self.rng.random() < 0.24:
            return self.rng.choice(self.leaves)
        if self.rng.random() < 0.28:
            return f"{self.rng.choice(UNARY_OPERATORS)}({self._random_formula(depth - 1)})"
        left = self._random_formula(depth - 1)
        right = self._random_formula(depth - 1)
        return f"{self.rng.choice(BINARY_OPERATORS)}({left},{right})"

    def _score(self, expression: str) -> ScoredFormula | None:
        try:
            spec = parse_formula(expression, self.registry,
                                 max_depth=self.max_depth,
                                 max_leaves=self.max_leaves)
            values = evaluate_formula(expression, self.x, self.dates,
                                      self.registry, max_depth=self.max_depth,
                                      max_leaves=self.max_leaves)
        except TSFreshFormulaError as exc:
            self.attempts.append({"expression": expression, "status": "REJECTED",
                                  "reason": str(exc)})
            return None
        daily: list[float] = []
        for _, positions in self.dates.groupby(self.dates).groups.items():
            labels = list(positions)
            value = _spearman(values.loc[labels], self.y.loc[labels])
            if value is not None:
                daily.append(value)
        signed = float(np.mean(daily)) if daily else float("nan")
        fitness = abs(signed) if math.isfinite(signed) else -math.inf
        direction = 1 if not math.isfinite(signed) or signed >= 0 else -1
        scored = ScoredFormula(spec=spec, signed_mean_daily_rankic=signed,
                               fitness=fitness, direction=direction)
        self.attempts.append({"status": "EVALUATED", **scored.to_dict()})
        return scored

    def _valid_random(self) -> ScoredFormula:
        for _ in range(100):
            scored = self._score(self._random_formula())
            if scored is not None:
                return scored
        raise TSFreshFormulaError("failed to generate a valid formula within 100 attempts")

    def _child(self, left: ScoredFormula, right: ScoredFormula) -> ScoredFormula:
        for _ in range(30):
            if self.rng.random() < 0.30:
                proposal = self._random_formula()
            elif self.rng.random() < 0.25:
                proposal = f"{self.rng.choice(UNARY_OPERATORS)}({self.rng.choice([left.spec.expression, right.spec.expression])})"
            else:
                proposal = (f"{self.rng.choice(BINARY_OPERATORS)}("
                            f"{left.spec.expression},{right.spec.expression})")
            scored = self._score(proposal)
            if scored is not None:
                return scored
        return self._valid_random()

    def run(self) -> dict[str, Any]:
        population = [self._valid_random() for _ in range(self.population)]
        for generation in range(self.generations):
            population.sort(key=lambda item: (-item.fitness,
                                              item.spec.canonical_expression))
            elite_n = max(2, self.population // 4)
            next_population = population[:elite_n]
            while len(next_population) < self.population:
                k = min(self.tournament, len(population))
                parent_a = max(self.rng.sample(population, k=k), key=lambda item: item.fitness)
                parent_b = max(self.rng.sample(population, k=k), key=lambda item: item.fitness)
                next_population.append(self._child(parent_a, parent_b))
            population = next_population
            best = max(population, key=lambda item: item.fitness)
            self.history.append({
                "generation": generation,
                "best_fitness": best.fitness,
                "best_expression": best.spec.expression,
                "best_ast_hash": best.spec.ast_hash,
            })
        unique: dict[str, ScoredFormula] = {}
        evaluated = [item for item in population if math.isfinite(item.fitness)]
        for item in sorted(evaluated, key=lambda row: (-row.fitness,
                                                       row.spec.canonical_expression)):
            unique.setdefault(item.spec.ast_hash, item)
        selected = list(unique.values())[:self.max_output]
        return {
            "schema": "certalpha.tsfresh-restricted-formula-ga/v1",
            "scope": "training_fold_only",
            "registry_sha256": _registry_hash(self.registry),
            "leaf_alias_count": len(self.leaves),
            "operator_whitelist": list(OPERATOR_ARITY),
            "population": self.population,
            "generations": self.generations,
            "proposal_attempt_count": len(self.attempts),
            "evaluated_attempt_count": sum(row["status"] == "EVALUATED" for row in self.attempts),
            "rejected_attempt_count": sum(row["status"] == "REJECTED" for row in self.attempts),
            "selected": [item.to_dict() for item in selected],
            "history": self.history,
            "claim_boundary": (
                "All labels were limited to the supplied training fold. This is "
                "a post-ABC exploratory search and is not sealed-holdout evidence."),
        }


__all__ = [
    "BINARY_OPERATORS", "COMMUTATIVE_OPERATORS", "CompiledFeatureRegistry", "FormulaSpec",
    "OPERATOR_ARITY", "RestrictedFormulaGASearch", "ScoredFormula",
    "TSFreshFormulaError", "UNARY_OPERATORS", "alias_to_name",
    "build_feature_registry", "compile_feature_registry", "evaluate_formula", "evaluate_formulas",
    "identity_formula_frame", "name_to_alias", "parse_formula",
    "validate_feature_registry",
]
