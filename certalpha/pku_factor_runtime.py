# -*- coding: utf-8 -*-
"""Factor expression runtime for the PKU CSMAR pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pku_data


FIELD_MAP = {
    "open": "open", "high": "high", "low": "low", "close": "close",
    "volume": "volume", "amount": "amount",
}


class FactorSpec:
    def __init__(self, expression: str):
        self.expression = expression


_Spec = FactorSpec


def build_multifield_panel(split: str = "train", *, end=None) -> pd.DataFrame:
    base = pku_data.load_panel(split, "close")
    if end is not None:
        base = base.loc[:end]
    blocks = []
    for source_name in FIELD_MAP.values():
        frame = pku_data.load_panel(split, source_name).reindex(
            index=base.index, columns=base.columns)
        blocks.append(frame.to_numpy())
    columns = pd.MultiIndex.from_product(
        [list(FIELD_MAP), base.columns], names=["field", "code"])
    return pd.DataFrame(np.concatenate(blocks, axis=1),
                        index=base.index, columns=columns)


def seed_expressions() -> list[dict[str, str]]:
    """Independent, deterministic baseline catalogue; contains no old scores."""
    out: list[dict[str, str]] = []

    def add(family: str, expression: str) -> None:
        out.append({"family": family, "expression": expression})

    for w in (5, 10, 20, 40, 60):
        add("momentum", f"close / delay(close, {w}) - 1")
        add("momentum", f"close / ts_mean(close, {w}) - 1")
        add("volatility", f"ts_std(close / delay(close, 1) - 1, {w})")
        add("liquidity", f"volume / ts_mean(volume, {w}) - 1")
        add("liquidity", f"amount / ts_mean(amount, {w}) - 1")
        add("price_volume", f"corr(close / delay(close, 1) - 1, volume, {w})")
        add("range", f"ts_mean((high - low) / (close + 1e-9), {w})")
    for w in (5, 10, 20, 40):
        add("candle", f"ts_mean((close - open) / (high - low + 1e-9), {w})")
        add("candle", f"ts_mean((close - low) / (high - low + 1e-9), {w})")
    seen: set[str] = set()
    return [x for x in out if not (x["expression"] in seen or seen.add(x["expression"]))]

