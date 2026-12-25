"""Development-only cross-stock research, versions 2.19 through 2.23."""

from dataclasses import asdict

from ..research_contract import GATE

VERSIONS = ("v2.19","v2.20","v2.21","v2.22","v2.23")
DEVELOPMENT = (1, 2, 3)
VALIDATION = (15, 16)
SEARCH = ("2019-01-01", "2020-12-31")
LATER = ("2022-01-01", "2023-08-07")
FAMILIES = ("reversal", "trend", "volume", "low_vol")
POLICY = dict(schema="certalpha.cohort/v1", universe="daily CSMAR members, stock code % 17",
              development=list(DEVELOPMENT), validation=list(VALIDATION),
              development_dates=list(SEARCH), later_dates=list(LATER), later_bucket=1,
              gate={k:v for k,v in asdict(GATE).items() if k.startswith(("min_", "max_"))},
              horizon=5, top=20, blend="50% trend60 plus 50% candidate",
              buy_bp=3, sell_bp=13, stress_bp=10, entries=[1,2],
              stress="cash constrained carry until sellable, no terminal locks",
              standard="unfilled cash, missing exit invalidates cycle",
              bootstrap=dict(draws=5000, block=4, seed=214, lower=.025),
              similarity=.90, structure_tv=.05, structure_gap=.0025, structure_reduction=.5,
              min_event_dates=20, min_event_names=20, min_event_exposures=80,
              min_development_passes=2, validation_required=2,
              research_only=True, pool_admitted=False, forward_validation=False)
