"""Purged inner-CV stability objective for the restricted tsfresh formula DSL.

The evaluator receives already-fitted fold-local feature matrices.  It never
accepts outer or forward labels.  Formula direction and every penalty are
selected solely from the supplied development inner folds.
"""
from __future__ import annotations

import ast
import math
import random
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .tsfresh_formula_dsl import (
    BINARY_OPERATORS, UNARY_OPERATORS, CompiledFeatureRegistry, FormulaSpec,
    TSFreshFormulaError, evaluate_formula, parse_formula,
)


class StabilitySearchError(RuntimeError):
    """The inner-CV stability search violates its frozen contract."""


@dataclass(frozen=True)
class InnerFold:
    fold_id: str
    validation_features: pd.DataFrame
    validation_target: pd.Series
    validation_dates: pd.Series
    purged_train_dates: tuple[str, ...] = ()

    def validate(self) -> None:
        if not (self.validation_features.index.equals(self.validation_target.index)
                and self.validation_features.index.equals(self.validation_dates.index)):
            raise StabilitySearchError(f"inner fold indexes do not align: {self.fold_id}")
        if self.validation_features.empty or self.validation_target.empty:
            raise StabilitySearchError(f"inner fold is empty: {self.fold_id}")


@dataclass(frozen=True)
class StabilityWeights:
    worst_gap: float = 0.50
    fold_std: float = 0.25
    complexity_per_extra_node: float = 0.001
    redundancy_above_threshold: float = 0.02
    missing_share: float = 0.05
    redundancy_threshold: float = 0.85

    def validate(self) -> None:
        values = (
            self.worst_gap, self.fold_std, self.complexity_per_extra_node,
            self.redundancy_above_threshold, self.missing_share,
        )
        if any(value < 0 or not math.isfinite(value) for value in values):
            raise StabilitySearchError("stability weights must be finite and non-negative")
        if not 0 <= self.redundancy_threshold < 1:
            raise StabilitySearchError("redundancy threshold must be in [0, 1)")


@dataclass(frozen=True)
class StabilityScore:
    spec: FormulaSpec
    direction: int
    raw_fold_rankic: tuple[float, ...]
    directed_fold_rankic: tuple[float, ...]
    mean_rankic: float
    worst_fold_rankic: float
    fold_std: float
    node_count: int
    max_leaf_redundancy: float
    missing_share: float
    penalties: Mapping[str, float]
    reward: float
    daily_ic: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return self.spec.to_dict() | {
            "direction": self.direction,
            "raw_fold_rankic": list(self.raw_fold_rankic),
            "directed_fold_rankic": list(self.directed_fold_rankic),
            "mean_rankic": self.mean_rankic,
            "worst_fold_rankic": self.worst_fold_rankic,
            "fold_std": self.fold_std,
            "node_count": self.node_count,
            "max_leaf_redundancy": self.max_leaf_redundancy,
            "missing_share": self.missing_share,
            "penalties": dict(self.penalties),
            "reward": self.reward,
            "daily_ic": list(self.daily_ic),
        }


def _daily_rankic(values: pd.Series, target: pd.Series,
                  dates: pd.Series) -> float | None:
    daily: list[float] = []
    for _, labels in dates.groupby(dates).groups.items():
        positions = list(labels)
        left, right = values.loc[positions], target.loc[positions]
        valid = left.notna() & right.notna() & np.isfinite(left) & np.isfinite(right)
        if int(valid.sum()) < 10 or left[valid].nunique() < 2 or right[valid].nunique() < 2:
            continue
        corr = left[valid].corr(right[valid], method="spearman")
        if pd.notna(corr):
            daily.append(float(corr))
    return float(np.mean(daily)) if daily else None


def _rank_redundancy(values: pd.Series, leaf: pd.Series,
                     dates: pd.Series) -> float | None:
    left = values.groupby(dates).rank(method="average", pct=True)
    right = leaf.groupby(dates).rank(method="average", pct=True)
    valid = left.notna() & right.notna()
    if int(valid.sum()) < 20 or left[valid].nunique() < 2 or right[valid].nunique() < 2:
        return None
    corr = left[valid].corr(right[valid], method="spearman")
    return None if pd.isna(corr) else abs(float(corr))


def _node_count(expression: str) -> int:
    tree = ast.parse(expression, mode="eval")
    return sum(isinstance(node, (ast.Call, ast.Name)) for node in ast.walk(tree))


class StabilityRewardEvaluator:
    """Evaluate one formula on fixed inner folds using the frozen reward."""

    def __init__(self, folds: Sequence[InnerFold],
                 registry: CompiledFeatureRegistry, *,
                 weights: StabilityWeights | None = None,
                 max_depth: int = 3, max_leaves: int = 4):
        if len(folds) < 3:
            raise StabilitySearchError("at least three inner folds are required")
        for fold in folds:
            fold.validate()
        self.folds = tuple(folds)
        self.registry = registry
        self.weights = weights or StabilityWeights()
        self.weights.validate()
        self.max_depth = int(max_depth)
        self.max_leaves = int(max_leaves)

    def evaluate(self, expression: str) -> StabilityScore:
        spec = parse_formula(expression, self.registry,
                             max_depth=self.max_depth,
                             max_leaves=self.max_leaves)
        raw_scores: list[float] = []
        redundancies: list[float] = []
        missing_weighted = 0.0
        sample_count = 0
        daily_ic = []
        for fold in self.folds:
            values = evaluate_formula(
                expression, fold.validation_features, fold.validation_dates,
                self.registry, max_depth=self.max_depth,
                max_leaves=self.max_leaves)
            score = _daily_rankic(values, fold.validation_target,
                                  fold.validation_dates)
            if score is None:
                raise StabilitySearchError(
                    f"formula lacks a valid daily RankIC in {fold.fold_id}")
            raw_scores.append(score)
            for date, labels in fold.validation_dates.groupby(fold.validation_dates).groups.items():
                left, right = values.loc[list(labels)], fold.validation_target.loc[list(labels)]
                valid = left.notna() & right.notna() & np.isfinite(left) & np.isfinite(right)
                corr = (left[valid].corr(right[valid], method="spearman")
                        if valid.sum() >= 10 and left[valid].nunique() >= 2
                        and right[valid].nunique() >= 2 else np.nan)
                daily_ic.append({"fold_id": fold.fold_id,
                    "date": str(pd.Timestamp(date).date()), "valid_count": int(valid.sum()),
                    "sample_count": len(left),
                    "raw_rankic": float(corr) if np.isfinite(corr) else None,
                    "status": "DEFINED" if np.isfinite(corr) else "UNDEFINED"})
            missing_weighted += int(values.isna().sum())
            sample_count += len(values)
            for alias in spec.unique_aliases:
                name = self.registry.alias_names[alias]
                redundancy = _rank_redundancy(
                    values, fold.validation_features[name],
                    fold.validation_dates)
                if redundancy is not None:
                    redundancies.append(redundancy)
        raw_mean = float(np.mean(raw_scores))
        direction = 1 if raw_mean >= 0 else -1
        directed = tuple(float(direction * score) for score in raw_scores)
        mean = float(np.mean(directed))
        worst = float(np.min(directed))
        fold_std = float(np.std(directed, ddof=1))
        nodes = _node_count(spec.expression)
        max_redundancy = max(redundancies, default=0.0)
        missing_share = float(missing_weighted / sample_count) if sample_count else 1.0
        excess_redundancy = max(
            0.0,
            (max_redundancy - self.weights.redundancy_threshold)
            / (1.0 - self.weights.redundancy_threshold),
        )
        penalties = {
            "worst_fold_gap": self.weights.worst_gap * max(0.0, mean - worst),
            "fold_std": self.weights.fold_std * fold_std,
            "complexity": self.weights.complexity_per_extra_node * max(0, nodes - 1),
            "redundancy": self.weights.redundancy_above_threshold * excess_redundancy,
            "missing": self.weights.missing_share * missing_share,
        }
        reward = mean - sum(penalties.values())
        return StabilityScore(
            spec=spec, direction=direction,
            raw_fold_rankic=tuple(raw_scores),
            directed_fold_rankic=directed,
            mean_rankic=mean, worst_fold_rankic=worst,
            fold_std=fold_std, node_count=nodes,
            max_leaf_redundancy=max_redundancy,
            missing_share=missing_share, penalties=penalties,
            reward=float(reward),
            daily_ic=tuple(daily_ic),
        )


class StabilityObjectiveGASearch:
    """Fixed-budget GA whose fitness is the full inner-CV stability reward."""

    def __init__(self, evaluator: StabilityRewardEvaluator, *,
                 leaf_aliases: Sequence[str], population: int = 24,
                 generations: int = 8, seed: int = 42,
                 max_output: int = 20, tournament: int = 4, journal=None):
        leaves = tuple(dict.fromkeys(str(alias) for alias in leaf_aliases))
        if len(leaves) < 2:
            raise StabilitySearchError("GA requires at least two stable leaf aliases")
        if any(alias not in evaluator.registry.alias_names for alias in leaves):
            raise StabilitySearchError("GA leaf is not present in the frozen registry")
        if population < 4 or generations < 1 or max_output < 1:
            raise StabilitySearchError("invalid GA budget")
        self.evaluator = evaluator
        self.leaves = leaves
        self.population = int(population)
        self.generations = int(generations)
        self.max_output = int(max_output)
        self.tournament = int(tournament)
        self.rng = random.Random(int(seed))
        self.seed = int(seed)
        self.journal = journal
        self.generation = -1
        self.score_ids = {}
        self.attempts: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []

    def _random_formula(self, depth: int | None = None) -> str:
        depth = self.evaluator.max_depth if depth is None else int(depth)
        if depth <= 1 or self.rng.random() < 0.24:
            return self.rng.choice(self.leaves)
        if self.rng.random() < 0.28:
            return f"{self.rng.choice(UNARY_OPERATORS)}({self._random_formula(depth - 1)})"
        return (f"{self.rng.choice(BINARY_OPERATORS)}("
                f"{self._random_formula(depth - 1)},"
                f"{self._random_formula(depth - 1)})")

    def _score(self, expression: str, *, parents=(), method="random") -> StabilityScore | None:
        identity = f"seed-{self.seed}-attempt-{len(self.attempts):06d}"
        proposal = dict(candidate_id=identity, expression=expression,
            parent_candidates=list(parents), generation_method=method,
            generation=self.generation, seed=self.seed)
        if self.journal:
            self.journal.append("PROPOSAL", proposal)
        try:
            score = self.evaluator.evaluate(expression)
        except (TSFreshFormulaError, StabilitySearchError) as exc:
            record = {
                **proposal,
                "status": "REJECTED_ENGINEERING",
                "expression": expression,
                "reason": str(exc),
            }
            self.attempts.append(record)
            if self.journal:
                self.journal.append("RESULT", record)
            return None
        except Exception as exc:
            record = {**proposal, "status": "ERROR_ENGINEERING", "reason": type(exc).__name__}
            self.attempts.append(record)
            if self.journal:
                self.journal.append("RESULT", record)
            raise
        record = {**proposal, "status": "EVALUATED", **score.to_dict(),
                  "similarity_cluster": "ast:" + score.spec.ast_hash}
        self.attempts.append(record)
        self.score_ids[id(score)] = identity
        if self.journal:
            self.journal.append("RESULT", record)
        return score

    def _valid_random(self) -> StabilityScore:
        for _ in range(200):
            score = self._score(self._random_formula())
            if score is not None:
                return score
        raise StabilitySearchError("could not generate a valid formula in 200 attempts")

    def _child(self, left: StabilityScore, right: StabilityScore) -> StabilityScore:
        for _ in range(50):
            draw = self.rng.random()
            if draw < 0.30:
                expression = self._random_formula()
                parents, method = (), "random_restart"
            elif draw < 0.55:
                operator = self.rng.choice(UNARY_OPERATORS)
                parent = self.rng.choice([left, right])
                expression = (f"{operator}("
                              f"{parent.spec.expression})")
                parents, method = (self.score_ids[id(parent)],), "unary_mutation"
            else:
                expression = (f"{self.rng.choice(BINARY_OPERATORS)}("
                              f"{left.spec.expression},{right.spec.expression})")
                parents, method = (self.score_ids[id(left)], self.score_ids[id(right)]), "binary_crossover"
            score = self._score(expression, parents=parents, method=method)
            if score is not None:
                return score
        return self._valid_random()

    def run(self) -> dict[str, Any]:
        population = [self._valid_random() for _ in range(self.population)]
        for generation in range(self.generations):
            self.generation = generation
            population.sort(key=lambda item: (-item.reward,
                                              item.spec.canonical_expression))
            elite_n = max(2, self.population // 4)
            next_population = population[:elite_n]
            while len(next_population) < self.population:
                k = min(self.tournament, len(population))
                left = max(self.rng.sample(population, k=k),
                           key=lambda item: item.reward)
                right = max(self.rng.sample(population, k=k),
                            key=lambda item: item.reward)
                next_population.append(self._child(left, right))
            population = next_population
            best = max(population, key=lambda item: item.reward)
            self.history.append({
                "generation": generation,
                "best_reward": best.reward,
                "best_expression": best.spec.expression,
                "best_ast_hash": best.spec.ast_hash,
            })
        unique: dict[str, StabilityScore] = {}
        for score in sorted(population, key=lambda item: (
                -item.reward, item.spec.canonical_expression)):
            unique.setdefault(score.spec.ast_hash, score)
        selected = list(unique.values())[:self.max_output]
        if self.journal:
            chosen = {self.score_ids[id(score)] for score in selected}
            self.journal.append("SELECTION", {"seed": self.seed, "stage": "ga_final_population",
                "decisions": [{"candidate_id": row["candidate_id"],
                    "selected": row["candidate_id"] in chosen,
                    "reason": "final_population_reward_and_ast_dedup"}
                    for row in self.attempts if row["status"] == "EVALUATED"]})
        return {
            "schema": "certalpha.tsfresh-stability-ga/v1",
            "fitness": "frozen_inner_purged_cv_stability_reward",
            "population": self.population,
            "generations": self.generations,
            "leaf_alias_count": len(self.leaves),
            "proposal_attempt_count": len(self.attempts),
            "evaluated_attempt_count": sum(
                row["status"] == "EVALUATED" for row in self.attempts),
            "engineering_rejection_count": sum(
                row["status"] != "EVALUATED" for row in self.attempts),
            "selected": [score.to_dict() for score in selected],
            "history": self.history,
            "claim_boundary": (
                "Search used only registered development inner folds. It did not "
                "read prior outer metrics or any prospective-forward values."),
        }


__all__ = [
    "InnerFold", "StabilityObjectiveGASearch", "StabilityRewardEvaluator",
    "StabilityScore", "StabilitySearchError", "StabilityWeights",
]
