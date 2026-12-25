"""Single-coordinate edits. Only the registered grammar can produce executable code."""
import ast
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .orchestrator import compile_expression
from .economic_hypotheses import HYPOTHESES, hypothesis_for
from .search_evidence_journal import digest

FAMILIES = {
    "reversal": "delay(close,{w})/close",
    "trend": "close/delay(close,{w})",
    "volume": "volume/ts_mean(volume,{w})",
    "low_vol": "-ts_std(close/delay(close,1),{w})",
}
WINDOWS = (3, 5, 8, 12, 16, 20, 30, 40)
CONDITIONS = {
    "quiet": "volume/ts_mean(volume,20)",
    "active": "volume/ts_mean(volume,20)",
    "stable": "ts_std(close/delay(close,1),20)",
    "volatile": "ts_std(close/delay(close,1),20)",
    "orthogonal": "close/delay(close,60)",
}
EDIT = {"window": tuple(range(2, 41)), "smooth": (1, 3, 5, 10),
        "condition": ("none", *CONDITIONS, "neutral"), "curve": ("linear", "tails", "clip")}


@dataclass(frozen=True)
class Formula:
    family: str
    window: int = 5
    smooth: int = 1
    condition: str = "none"
    curve: str = "linear"

    def __post_init__(self):
        if self.family not in FAMILIES or any(
            type(getattr(self, k)) is not type(values[0]) or getattr(self, k) not in values
            for k, values in EDIT.items()
        ):
            raise ValueError("outside registered grammar")

    def expression(self):
        return FAMILIES[self.family].format(w=self.window)

    def code(self):
        expr = self.expression()
        if self.smooth > 1:
            expr = f"ts_mean({expr},{self.smooth})"
        return dict(expression=expr, modifier=CONDITIONS.get(self.condition),
                    condition=self.condition, curve=self.curve)

    @property
    def identity(self):
        code = self.code()
        for k in ("expression", "modifier"):
            if code[k]:
                code[k] = ast.dump(ast.parse(code[k], mode="eval"))
        return digest(code)

    def children(self, neutral=False):
        for key, values in EDIT.items():
            for value in values:
                if value != getattr(self, key) and (value != "neutral" or neutral):
                    yield f"{key}={value}", replace(self, **{key: value})


@dataclass(frozen=True)
class MechanismFormula(Formula):
    mechanism: str = ""

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.mechanism,str) or hypothesis_for(self.mechanism).family != self.family:
            raise ValueError("unregistered family mechanism")

    def expression(self):
        return hypothesis_for(self.mechanism).expression.format(w=self.window,lag=self.window+5)


def restore_formula(spec):
    """Legacy ledgers have no mechanism key and keep their original serialization."""
    return (MechanismFormula if "mechanism" in spec else Formula)(**spec)


def residual(signal, exposure):
    """Daily cross-sectional residual with intercept, preserving missing values."""
    x, y = exposure.where(signal.notna()), signal.where(exposure.notna())
    x, y = x.sub(x.mean(axis=1), axis=0), y.sub(y.mean(axis=1), axis=0)
    denom = x.pow(2).sum(axis=1)
    beta = (x * y).sum(axis=1) / denom.where(denom > 1e-12)
    return y - x.mul(beta, axis=0)


def neutralize(signal, industry, size):
    groups = pd.DataFrame({"value": signal.to_numpy().ravel(),
                           "size": size.to_numpy().ravel(),
                           "industry": industry.to_numpy().ravel(),
                           "day": np.repeat(np.arange(len(signal)), signal.shape[1])})
    groups.loc[groups.isna().any(axis=1), ["value", "size"]] = np.nan
    cols = ["value", "size"]
    within = groups[cols] - groups.groupby(["day", "industry"])[cols].transform("mean")
    return residual(*(pd.DataFrame(within[k].to_numpy().reshape(signal.shape),
                                  index=signal.index, columns=signal.columns) for k in cols))


def execute(formula, panel, eligible, data):
    """Compile time-series legs first. Rank only eligible names on each signal date."""
    if getattr(formula,"mechanism","").startswith("interaction:"):
        panel=pd.concat([panel,pd.concat({"universe_member":eligible.astype(int)},axis=1)],axis=1)
    def leg(expression):
        fn = compile_expression(SimpleNamespace(expression=expression), panel)
        return fn(panel).where(eligible).replace([np.inf, -np.inf], np.nan).rank(axis=1, pct=True)

    code = formula.code()
    x = leg(code["expression"]) - .5
    if formula.curve == "tails":
        x = x ** 3
    elif formula.curve == "clip":
        x = x.clip(-.3, .3)
    mode = formula.condition
    if mode == "neutral":
        x = neutralize(x, data["industry"], data["log_market_cap"])
    elif code["modifier"]:
        z = leg(code["modifier"])
        if mode == "orthogonal":
            x = residual(x, z)
        else:
            x *= (1 - z if mode in ("quiet", "stable") else z)
    # Preserve nonlinear intensity in the blend. Other signals share the V1 percentile scale.
    if formula.curve == "tails":
        return .5 + 4 * x
    if formula.curve == "clip":
        return .5 + x
    return x.rank(axis=1, pct=True)
