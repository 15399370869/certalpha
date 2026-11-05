"""Explicit development transforms. Missing covariates never become reference groups.

Inputs must be available at the signal time. Cross-sectional causality does not
certify source vintages or announcement availability.
"""
from dataclasses import asdict, dataclass
import numpy as np
import pandas as pd
from .evaluation_protocol import content_hash


@dataclass(frozen=True)
class PreprocessingConfig:
    neutralization: str = 'raw'
    winsorization: str = 'none'
    lower: float = .01
    upper: float = .99
    mad_scale: float = 3.
    standardize: bool = False
    order: str = 'winsorize_neutralize_standardize'
    amount_window: int = 20
    min_valid: int = 20
    min_industry_n: int = 3
    condition_limit: float = 1e8

    def validate(self):
        if self.neutralization not in {'raw', 'amount_proxy', 'industry', 'industry_size'}:
            raise ValueError('unknown neutralization')
        if self.winsorization not in {'none', 'quantile', 'mad'}:
            raise ValueError('unknown winsorization')
        if self.order not in {'winsorize_neutralize_standardize', 'neutralize_winsorize_standardize'}:
            raise ValueError('unknown preprocessing order')
        if type(self.standardize) is not bool:
            raise ValueError('standardize must be boolean')
        if any(type(v) is not int or v < 2 for v in (self.amount_window, self.min_valid, self.min_industry_n)):
            raise ValueError('invalid preprocessing sample/window sizes')
        if not all(type(v) in (int, float) and np.isfinite(v) for v in (self.lower, self.upper, self.mad_scale, self.condition_limit)):
            raise ValueError('invalid finite preprocessing thresholds')
        if not (0 <= self.lower < self.upper <= 1 and self.mad_scale > 0 and self.condition_limit > 1):
            raise ValueError('invalid preprocessing thresholds')
        return self

    def snapshot(self):
        self.validate()
        body = {'schema': 'certalpha.preprocessing/v1', 'scope': 'development_only',
                'parameters': asdict(self), 'small_industry_policy': 'exclude_with_diagnostics',
                'missing_policy': 'NaN_never_zero', 'mad_definition': 'median_absolute_deviation_unscaled'}
        return {**body, 'sha256': content_hash(body)}


def apply_preprocessing(factor, panel, config):
    p = config if isinstance(config, PreprocessingConfig) else PreprocessingConfig(**config)
    snapshot = p.snapshot()
    if not factor.index.equals(panel.index) or factor.index.has_duplicates or factor.columns.has_duplicates:
        raise ValueError('preprocessing axes mismatch/duplicates')
    def field(name):
        if name not in panel.columns.get_level_values(0):
            raise ValueError('preprocessing missing required field: ' + name)
        value = panel[name]
        if not value.index.equals(factor.index) or not value.columns.equals(factor.columns):
            raise ValueError('preprocessing field axes mismatch: ' + name)
        return value
    member = field('universe_member')
    if not member.isin([True, False, 0, 1]).all().all():
        raise ValueError('preprocessing universe membership unknown')
    member = member.astype(bool)
    x = factor.astype(float).where(member).replace([np.inf, -np.inf], np.nan)
    stages = {'raw_factor': x.copy()}
    diag = {'preprocessing': snapshot, 'days': [], 'source_vintages_verified': False}
    industry = field('industry') if p.neutralization in {'industry', 'industry_size'} else None
    covariate = None
    if p.neutralization == 'industry_size':
        mv = field('float_mv').astype(float)
        covariate = np.log(mv.where((mv > 0) & np.isfinite(mv)))
    elif p.neutralization == 'amount_proxy':
        amount = field('amount').astype(float)
        covariate = np.log(amount.where((amount > 0) & np.isfinite(amount)).rolling(p.amount_window).mean())
    def clip(values):
        if p.winsorization == 'none':
            return values.copy()
        out = values.copy()
        for d, row in values.iterrows():
            finite = row.dropna()
            if len(finite) < p.min_valid:
                out.loc[d] = np.nan
                continue
            if p.winsorization == 'quantile':
                lo, hi = finite.quantile([p.lower, p.upper])
            elif p.winsorization == 'mad':
                mid = finite.median(); spread = (finite-mid).abs().median()
                # Zero MAD is not a licence to invent a nonzero scale.
                lo, hi = mid-p.mad_scale*spread, mid+p.mad_scale*spread
            else:
                continue
            out.loc[d] = row.clip(lo, hi)
        return out
    def neutralize(values):
        if p.neutralization == 'raw':
            return values
        out = values * np.nan
        for d, row in values.iterrows():
            valid = row.notna()
            record = {'date': str(d), 'feature_valid': int(valid.sum()), 'missing_industry': 0,
                      'missing_size_or_amount': 0, 'small_industry_excluded': 0}
            if industry is not None:
                ind = industry.loc[d]
                known = ind.map(lambda v: isinstance(v, str) and bool(v.strip()))
                record['missing_industry'] = int((valid & ~known).sum())
                valid &= known
            if covariate is not None:
                known = pd.Series(np.isfinite(covariate.loc[d]), index=row.index)
                record['missing_size_or_amount'] = int((row.notna() & ~known).sum())
                valid &= known
            if industry is not None:
                counts = ind[valid].value_counts()
                small = valid & ind.isin(counts[counts < p.min_industry_n].index)
                record['small_industry_excluded'] = int(small.sum())
                valid &= ~small
            record['regression_n'] = int(valid.sum())
            if valid.sum() < p.min_valid:
                record['status'] = 'insufficient_cross_section'; diag['days'].append(record); continue
            columns = [np.ones(valid.sum())]
            if industry is not None:
                groups = sorted(ind[valid].unique())
                columns.extend((ind[valid] == g).to_numpy(float) for g in groups[1:])
            if covariate is not None:
                size = covariate.loc[d, valid].to_numpy(float)
                sd = size.std()
                if sd < 1e-12:
                    record['status'] = 'constant_covariate'; diag['days'].append(record); continue
                columns.append((size-size.mean())/sd)
            design = np.column_stack(columns)
            cond = float(np.linalg.cond(design))
            record['condition_number'] = cond if np.isfinite(cond) else None
            if len(design) <= design.shape[1] or not np.isfinite(cond) or cond > p.condition_limit:
                record['status'] = 'ill_conditioned'; diag['days'].append(record); continue
            y = row[valid].to_numpy(float)
            residual = y-design @ np.linalg.lstsq(design, y, rcond=None)[0]
            if residual.std() < 1e-12:
                record['status'] = 'constant_residual'; diag['days'].append(record); continue
            out.loc[d, valid] = residual
            record['status'] = 'computed'; diag['days'].append(record)
        return out
    steps = [('winsorized', clip), ('neutralized', neutralize)]
    if p.order.startswith('neutralize_'):
        steps.reverse()
    for name, fn in steps:
        x = fn(x); stages[name] = x.copy()
    if p.standardize:
        sd = x.std(axis=1, ddof=0).where(lambda s: s > 1e-12)
        x = x.sub(x.mean(axis=1), axis=0).div(sd, axis=0)
    stages['final_factor'] = x
    stages['cross_section_rank'] = x.rank(axis=1, pct=True)
    diag['valid_fraction_of_universe'] = float(x.notna().sum().sum()/max(1, member.sum().sum()))
    diag['status'] = 'computed' if x.notna().any().any() else 'insufficient_evidence'
    diag['post_winsorization_can_reintroduce_exposure'] = p.order.startswith('neutralize_') and p.winsorization != 'none'
    return x, stages, diag
