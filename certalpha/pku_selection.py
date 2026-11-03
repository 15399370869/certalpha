# -*- coding: utf-8 -*-
"""Portfolio selection primitives for the PKU pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_top_sets(factor: pd.DataFrame, tradable: pd.DataFrame,
                   min_n: int = 100, n_top: int | None = None):
    factor = factor.where(tradable)
    count = factor.notna().sum(axis=1)
    ranks = factor.rank(axis=1, ascending=False)
    k = ((count // 10).clip(lower=1) if n_top is None else
         pd.Series(np.minimum(count.to_numpy(), int(n_top)),
                   index=count.index).clip(lower=1))
    mask = ranks.le(k, axis=0) & factor.notna()
    sets = [set(np.asarray(factor.columns)[row.to_numpy()])
            if int(count.iloc[i]) >= min_n else None
            for i, (_, row) in enumerate(mask.iterrows())]
    return sets, count

