"""Versioned train-inner reward with observable missingness and reference novelty.

V1 remains in tsfresh_stability_search.py for historical method interpretation.
No imputed matrix may enter V2 without its aligned pre-imputation provenance.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .tsfresh_formula_dsl import evaluate_formula, parse_formula
from .tsfresh_stability_search import (
    InnerFold, StabilityScore, StabilitySearchError, _daily_rankic, _node_count,
)

VERSION = 'tsfresh-stability-reward@2.0.0'


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class RewardWeightsV2:
    worst_gap: float
    fold_std: float
    complexity_per_extra_node: float
    redundancy_above_threshold: float
    redundancy_threshold: float
    data_sparsity: float
    imputation_dependency: float
    operation_instability: float

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> 'RewardWeightsV2':
        if set(config) != set(cls.__dataclass_fields__):
            raise StabilitySearchError('V2 reward weights must contain exactly the registered numeric fields')
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in config.values()):
            raise StabilitySearchError('V2 weights must be numbers, not strings or booleans')
        weights = cls(**{k: float(v) for k, v in config.items()})
        weights.validate()
        return weights

    def validate(self) -> None:
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or
               not math.isfinite(v) or v < 0 for v in asdict(self).values()):
            raise StabilitySearchError('V2 weights must be finite and nonnegative')
        if self.redundancy_threshold >= 1:
            raise StabilitySearchError('redundancy_threshold must be below one')


@dataclass(frozen=True)
class ProvenanceFold(InnerFold):
    raw_missing_mask: pd.DataFrame | None = None
    imputed_mask: pd.DataFrame | None = None
    reference_outputs: pd.DataFrame | None = None

    def validate(self) -> None:
        super().validate()
        x = self.validation_features
        if x.index.has_duplicates or x.columns.has_duplicates or self.validation_dates.isna().any():
            raise StabilitySearchError('duplicate samples/features or missing validation dates')
        for name in ('raw_missing_mask', 'imputed_mask'):
            mask = getattr(self, name)
            if mask is None or not mask.index.equals(x.index) or not mask.columns.equals(x.columns):
                raise StabilitySearchError(f'{name} must align exactly with processed features')
            if mask.isna().any().any() or not all(t == bool for t in mask.dtypes):
                raise StabilitySearchError(f'{name} must be a complete boolean matrix')
        if (self.imputed_mask & ~self.raw_missing_mask).any().any():
            raise StabilitySearchError('imputation cannot precede raw missingness')
        finite = pd.DataFrame(np.isfinite(x.to_numpy(dtype=float)), index=x.index, columns=x.columns)
        if not self.imputed_mask.equals(self.raw_missing_mask & finite):
            raise StabilitySearchError('imputed_mask must identify every missing input made finite')
        refs = self.reference_outputs
        if refs is None or refs.empty or not refs.index.equals(x.index) or refs.columns.has_duplicates:
            raise StabilitySearchError('a nonempty aligned frozen reference library is required')


def missing_provenance(raw: pd.DataFrame, transformed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Record pre-fill missingness, including invalid text and +/-infinity."""
    if not raw.index.equals(transformed.index) or not set(transformed.columns).issubset(raw.columns):
        raise StabilitySearchError('raw feature rows/columns do not match preprocessing output')
    numeric = raw.loc[:, transformed.columns].apply(pd.to_numeric, errors='coerce')
    missing = ~pd.DataFrame(np.isfinite(numeric.to_numpy(dtype=float)),
                            index=numeric.index, columns=numeric.columns)
    finite = pd.DataFrame(np.isfinite(transformed.to_numpy(dtype=float)),
                          index=transformed.index, columns=transformed.columns)
    return missing, missing & finite


def daily_abs_rank_similarity(values: pd.Series, references: pd.DataFrame,
                              dates: pd.Series, *, min_stocks: int = 10) -> dict[str, dict]:
    """Mean of absolute daily pairwise Spearman, not abs of a pooled correlation.

    Each pair is reranked on its own finite intersection. Undefined or constant
    days never count as zero similarity; the caller enforces coverage.
    """
    if not values.index.equals(references.index) or not values.index.equals(dates.index):
        raise StabilitySearchError('reference comparison indexes do not align')
    counts = np.zeros(len(references.columns), dtype=int)
    sums = np.zeros(len(references.columns))
    for positions in dates.groupby(dates).indices.values():
        a = np.broadcast_to(values.iloc[positions].to_numpy(dtype=float)[:, None],
                            (len(positions), len(references.columns))).copy()
        b = references.iloc[positions].to_numpy(dtype=float).copy()
        valid = np.isfinite(a) & np.isfinite(b)
        a[~valid] = np.nan
        b[~valid] = np.nan
        ar, br = pd.DataFrame(a).rank().to_numpy(), pd.DataFrame(b).rank().to_numpy()
        n = valid.sum(axis=0)
        ac = ar - np.nansum(ar, axis=0) / np.maximum(n, 1)
        bc = br - np.nansum(br, axis=0) / np.maximum(n, 1)
        denom = np.sqrt(np.nansum(ac * ac, axis=0) * np.nansum(bc * bc, axis=0))
        good = (n >= min_stocks) & (denom > 0)
        rho = np.divide(np.nansum(ac * bc, axis=0), denom,
                        out=np.zeros_like(denom), where=good)
        sums += np.where(good, np.clip(np.abs(rho), 0, 1), 0)
        counts += good
    return {str(name): {'mean_abs_daily_rank_corr': float(sums[i]/counts[i]) if counts[i] else None,
                        'valid_days': int(counts[i]), 'total_days': int(dates.nunique())}
            for i, name in enumerate(references.columns)}


@dataclass(frozen=True)
class RewardScoreV2(StabilityScore):
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return super().to_dict() | dict(self.diagnostics)


class StabilityRewardEvaluatorV2:
    def __init__(self, folds: Sequence[ProvenanceFold], registry, *,
                 weights: RewardWeightsV2, development_window: tuple[str, str],
                 min_reference_day_share: float = 0.5, min_reference_stocks: int = 10,
                 max_depth: int = 3, max_leaves: int = 4):
        if len(folds) < 3:
            raise StabilitySearchError('at least three inner folds are required')
        weights.validate()
        if not 0 < min_reference_day_share <= 1 or min_reference_stocks < 3:
            raise StabilitySearchError('invalid reference coverage policy')
        start, end = map(pd.Timestamp, development_window)
        if start > end:
            raise StabilitySearchError('invalid development window')
        previous_end = None
        for fold in folds:
            fold.validate()
            d = pd.to_datetime(fold.validation_dates)
            if d.min() < start or d.max() > end or (previous_end is not None and d.min() <= previous_end):
                raise StabilitySearchError('inner fold outside development window or overlapping folds')
            previous_end = d.max()
        reference_names = list(folds[0].reference_outputs.columns)
        if any(list(f.reference_outputs.columns) != reference_names for f in folds):
            raise StabilitySearchError('reference identities differ across folds')
        self.folds, self.registry, self.weights = tuple(folds), registry, weights
        self.max_depth, self.max_leaves = max_depth, max_leaves
        self.min_reference_day_share = min_reference_day_share
        self.min_reference_stocks = min_reference_stocks
        self._baseline = tuple(f.reference_outputs.copy(deep=True) for f in folds)
        self._base_hashes = [hashlib.sha256(pd.util.hash_pandas_object(f, index=True).values.tobytes()).hexdigest()
                             for f in self._baseline]
        self.set_selected([])

    def set_selected(self, expressions: Sequence[str]) -> None:
        """Change context only between GA runs or greedy selection rounds.

        Never reuse population rewards after this changes; the runner constructs
        a fresh GA and reranks all remaining candidates in each greedy round.
        """
        expressions = tuple(dict.fromkeys(expressions))
        specs = [parse_formula(e, self.registry, max_depth=self.max_depth,
                               max_leaves=self.max_leaves) for e in expressions]
        self.references = []
        for fold, base in zip(self.folds, self._baseline):
            refs = base.copy()
            for spec in specs:
                refs['selected::'+spec.ast_hash] = evaluate_formula(
                    spec.expression, fold.validation_features, fold.validation_dates,
                    self.registry, max_depth=self.max_depth, max_leaves=self.max_leaves)
            self.references.append(refs)
        self.reference_pool_id = digest({'baseline_names': list(self._baseline[0].columns),
                                          'baseline_hashes': self._base_hashes,
                                          'selected': [s.ast_hash for s in specs]})
        self.selected_count = len(specs)

    def evaluate(self, expression: str) -> RewardScoreV2:
        spec = parse_formula(expression, self.registry, max_depth=self.max_depth,
                             max_leaves=self.max_leaves)
        leaves = [self.registry.alias_names[a] for a in spec.unique_aliases]
        raw_scores, details, ref_sums, ref_days, daily_ic = [], [], {}, {}, []
        totals = dict(raw_cells=0, cells=0, filled_rows=0, output_missing=0,
                      operation_missing=0, operation_eligible=0, raw_output_missing=0, samples=0)
        leaf_max = 0.0
        for fold, refs in zip(self.folds, self.references):
            x, dates = fold.validation_features, fold.validation_dates
            values = evaluate_formula(expression, x, dates, self.registry,
                                      max_depth=self.max_depth, max_leaves=self.max_leaves)
            score = _daily_rankic(values, fold.validation_target, dates)
            if score is None:
                raise StabilitySearchError(f'no valid daily RankIC: {fold.fold_id}')
            raw_scores.append(score)
            for day, ids in dates.groupby(dates).groups.items():
                left, right = values.loc[ids], fold.validation_target.loc[ids]
                valid = np.isfinite(left) & np.isfinite(right)
                rho = (left[valid].corr(right[valid], method='spearman')
                       if valid.sum() >= 10 and left[valid].nunique() > 1 and right[valid].nunique() > 1 else None)
                daily_ic.append({'fold_id':fold.fold_id, 'date':str(pd.Timestamp(day).date()),
                                 'n_pairs':int(valid.sum()), 'raw_rankic':float(rho) if rho is not None and pd.notna(rho) else None})
            raw_mask, fill_mask = fold.raw_missing_mask[leaves], fold.imputed_mask[leaves]
            eligible = np.isfinite(x[leaves].to_numpy(dtype=float)).all(axis=1)
            raw_values = evaluate_formula(expression, x[leaves].mask(raw_mask), dates, self.registry,
                                          max_depth=self.max_depth, max_leaves=self.max_leaves)
            counts = {'raw_cells': int(raw_mask.to_numpy().sum()), 'cells': int(raw_mask.size),
                      'filled_rows': int(fill_mask.any(axis=1).sum()),
                      'output_missing': int(values.isna().sum()),
                      'operation_missing': int((values.isna().to_numpy() & eligible).sum()),
                      'operation_eligible': int(eligible.sum()),
                      'raw_output_missing': int(raw_values.isna().sum()), 'samples': len(x)}
            for k, n in counts.items(): totals[k] += n
            sims = daily_abs_rank_similarity(values, refs, dates, min_stocks=self.min_reference_stocks)
            for name, info in sims.items():
                if info['valid_days'] < math.ceil(info['total_days'] * self.min_reference_day_share):
                    raise StabilitySearchError(f'insufficient reference overlap: {fold.fold_id}/{name}')
                ref_sums[name] = ref_sums.get(name, 0.) + info['mean_abs_daily_rank_corr'] * info['valid_days']
                ref_days[name] = ref_days.get(name, 0) + info['valid_days']
            leaf_sims = daily_abs_rank_similarity(values, x[leaves], dates, min_stocks=self.min_reference_stocks)
            leaf_max = max(leaf_max, max((v['mean_abs_daily_rank_corr'] or 0 for v in leaf_sims.values()), default=0))
            details.append({'fold_id': fold.fold_id, **counts, 'references': sims})
        direction = 1 if np.mean(raw_scores) >= 0 else -1
        directed = tuple(float(direction * s) for s in raw_scores)
        mean, worst, std = float(np.mean(directed)), min(directed), float(np.std(directed, ddof=1))
        ref_scores = {k: ref_sums[k]/ref_days[k] for k in ref_sums}
        nearest = max(ref_scores, key=ref_scores.get)
        redundancy = ref_scores[nearest]
        sparse = totals['raw_cells']/totals['cells']
        imputed = totals['filled_rows']/totals['samples']
        unstable = totals['operation_missing']/totals['operation_eligible'] if totals['operation_eligible'] else 1.
        missing = totals['output_missing']/totals['samples']
        w, nodes = self.weights, _node_count(spec.expression)
        penalties = {
            'worst_fold_gap': w.worst_gap * max(0., mean-worst),
            'fold_std': w.fold_std * std,
            'complexity': w.complexity_per_extra_node * max(0,nodes-1),
            'redundancy': w.redundancy_above_threshold * max(0.,(redundancy-w.redundancy_threshold)/(1-w.redundancy_threshold)),
            'data_sparsity': w.data_sparsity * sparse,
            'imputation_dependency': w.imputation_dependency * imputed,
            'operation_instability': w.operation_instability * unstable,
        }
        return RewardScoreV2(spec=spec, direction=direction, raw_fold_rankic=tuple(raw_scores),
                            directed_fold_rankic=directed, mean_rankic=mean,
                            worst_fold_rankic=worst, fold_std=std, node_count=nodes,
                            max_leaf_redundancy=leaf_max, missing_share=missing,
                            penalties=penalties, reward=mean-sum(penalties.values()), diagnostics={
            'reward_version': VERSION, 'effective_weights': asdict(w), 'weights_sha256': digest(asdict(w)),
            'data_sparsity_share': sparse, 'imputation_dependency_share': imputed,
            'formula_output_missing_share': missing, 'operation_instability_share': unstable,
            'raw_formula_output_missing_share': totals['raw_output_missing']/totals['samples'],
            'max_reference_redundancy': redundancy, 'nearest_reference': nearest,
            'reference_pool_id': self.reference_pool_id, 'reference_count': len(ref_scores),
            'selected_reference_count': self.selected_count, 'reference_similarities': ref_scores,
            'fold_diagnostics': details,
            'daily_rankic_audit': daily_ic,
            'missing_share_semantics': 'legacy alias of post-formula output missingness; not the data-sparsity penalty',
        })
