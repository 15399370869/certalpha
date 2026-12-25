import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from certalpha import style_attribution as style


def test_common_cross_section_and_joint_orthogonality():
    dates = pd.date_range("2023-01-03", periods=2)

    def frame(rows):
        return pd.DataFrame(rows, index=dates)

    g = frame([["A", "A", "B", "B", "B", None], ["B", "A", "B", "B", "A", "A"]])
    x = frame([[0, 1, 0, 2, 3, 99], [2, 1, np.nan, 3, 1, 0]])
    y = frame([[1, 6, 2, 8, 15, 25], [3, 1, 1, 7, 9, 0]])
    member = y.notna()
    member.iloc[1, 4] = False
    variants, coverage = style.matched_scores(y, member, x, g)
    assert coverage == dict(eligible=11, matched=9, missing_industry=1, missing_size=1)
    for leg in variants.values():
        pd.testing.assert_frame_equal(leg.isna(), variants["raw"].isna())
    for t in dates:
        raw = variants["raw"].loc[t].dropna()
        z = x.loc[t, raw.index]
        groups = g.loc[t, raw.index]
        for k in ("industry", "joint"):
            assert variants[k].loc[t].groupby(groups).mean().abs().max() < 1e-10
        for k in ("size", "joint"):
            assert abs(z.dot(variants[k].loc[t, raw.index])) < 1e-10


def test_additive_return_attribution_and_history_binding(tmp_path):
    out = style.contributions(dict(raw=0.12, industry=0.06, size=0.08, joint=0.03))
    assert out == pytest.approx(dict(industry=0.055, size=0.035, remaining=0.03))
    path = tmp_path / "report_snapshot.json"
    data = b"original"
    path.with_name("style_attribution.json").write_text(
        json.dumps(
            {
                "snapshot_sha256": hashlib.sha256(data).hexdigest(),
                "result": {"status": "computed"},
            }
        )
    )
    assert style.load_archived(path, data) == {"status": "computed"}
    assert style.load_archived(path, b"changed")["status"] == "unavailable"


def test_all_four_series_share_execution_dates_and_reconcile(monkeypatch):
    from test_portfolio_execution_layer import _panel
    from certalpha.portfolio_execution import run_portfolio_execution

    scores, panel = _panel(n_days=25, n_stocks=12)
    size = pd.DataFrame(
        np.broadcast_to(np.log1p(np.arange(12) ** 2), (25, 12)),
        index=scores.index,
        columns=scores.columns,
    )
    group = pd.DataFrame(
        np.broadcast_to(["A", "B", "C"] * 4, (25, 12)),
        index=scores.index,
        columns=scores.columns,
    )
    monkeypatch.setattr(
        style, "exposures", lambda *args: (size, group, {"fixture": "test"})
    )
    original = run_portfolio_execution(scores, panel, corporate_actions=[])
    result = style.for_run(scores, panel, [], None, original, "csmar")
    assert result["status"] == "computed", result
    assert sum(result["effects"].values()) == pytest.approx(
        result["legs"]["raw"]["net"]
    )
    for leg in result["legs"].values():
        assert len(leg["nav"]) == len(result["dates"])
        assert leg["nav"][0] == 1 and leg["net"] == pytest.approx(leg["nav"][-1] - 1)
