"""Build current-format snapshots with a real reconciled synthetic journal."""
from copy import deepcopy
from functools import lru_cache
from unittest.mock import patch

from certalpha import style_attribution
from certalpha.branch_memory import scope_key
from certalpha.factor_window import SIGNAL_VERSION, SCORE_VERSION
from certalpha.portfolio_execution import run_portfolio_execution
from certalpha.reference_policy import WS_PROTOCOL_VERSION
from certalpha.trading_design import chat_parameters
from test_portfolio_execution_layer import _panel


@lru_cache(maxsize=1)
def _execution():
    scores, panel = _panel(32, 12)
    params = chat_parameters(1)
    design = params["trading_design"]
    design["selection"]["top_n"] = 4
    port = run_portfolio_execution(scores, panel, corporate_actions=[], trading_design=design)
    with patch.object(style_attribution, "exposures", return_value=(scores**2, scores % 3, [])):
        style = style_attribution.compute(scores, panel, [], design, port)
    assert style["status"] == "computed"
    return params, port, style


def snapshot(ident="current"):
    params, port, style = deepcopy(_execution())
    start, end = port["date_start"], port["date_end"]
    comparison = scope_key("csmar", "hs300")
    return dict(runId=ident, kind="prescreen", status="rejected", evaluated=True, reason="explore only",
        factor=dict(family="reversal", expression="rank(delay(close,20)/close)", params=params,
                    data_source="csmar", universe="hs300"),
        data=dict(start=start,end=end,source="csmar",universe="hs300",
                  signal_window=dict(version=SIGNAL_VERSION,input_start=start,evaluation_start=start),
                  signal_quality=dict(ic_consistent=True)),
        metrics=dict(rankic=.01, icir=.02, raw_rankic=.01, raw_icir=.02, coverage=.99,
                     selection_sign=1, direction_declared=True, score_basis=SCORE_VERSION,
                     eval_window_start=start),
        prescreen_selection=dict(policy_hash=comparison["policy"],thresholds=dict(min_icir=.3)),
        research_memory=dict(phase="exploration", metric_interval=dict(start=start,end="2022-02-04"),
            exploration_cutoff="2023-08-31", label_available=end, feedback_allowed=True, holdout_touched=False,
            comparison=comparison,metric_keys=["rankic","icir"]),
        fingerprints=dict(real_byte_verified=True, protocol_name="workspace_prescreen_csmar",
                          protocol_version=WS_PROTOCOL_VERSION, code="a"*64,data="b"*64,protocol="c"*64),
        portfolio_execution=port,style_attribution=style)
