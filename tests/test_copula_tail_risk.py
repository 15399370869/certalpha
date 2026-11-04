from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import integrate, stats

from certalpha.copula_tail_risk import _tail_probability, estimate_tail_risk
from scripts.run_copula_tail_risk import align_returns, main, read_prices


class CopulaTailRiskTests(unittest.TestCase):
    def test_gaussian_independence_and_t_rectangle(self):
        points = stats.qmc.Sobol(d=2, scramble=True, seed=11).random_base2(15)
        bounds = [0.01, 0.02, 0.03]
        np.testing.assert_allclose(_tail_probability(np.eye(3), bounds, points), np.prod(bounds))
        rho, df = 0.63, 5
        x, y = stats.t.ppf(bounds[:2], df)

        def integrand(a):
            scale = np.sqrt((df + a * a) * (1 - rho * rho) / (df + 1))
            return stats.t.pdf(a, df) * stats.t.cdf((y - rho * a) / scale, df + 1)

        expected, _ = integrate.quad(integrand, -np.inf, x)
        actual = _tail_probability(np.array([[1, rho], [rho, 1]]), bounds[:2], points, df)
        np.testing.assert_allclose(actual, expected, rtol=2e-5)

    def test_stress_estimate_counts_and_reproduces(self):
        rng = np.random.default_rng(71)
        correlation = np.array([[1, 0.4, 0.3], [0.4, 1, 0.7], [0.3, 0.7, 1]])
        observations = stats.multivariate_t.rvs(shape=correlation, df=5, size=1200, random_state=rng)
        observations[:, 0] *= -1
        options = dict(shock_q=0.05, crash_quantiles=(0.05,), bootstrap=40, seed=8)
        result = estimate_tail_risk(observations, **options)
        self.assertEqual(result, estimate_tail_risk(observations, **options))
        scenario, = result["scenarios"]
        empirical = scenario["empirical"]
        shock = observations[:, 0] >= np.quantile(observations[:, 0], 0.95)
        crash = (observations[:, 1:] <= np.quantile(observations[:, 1:], 0.05, axis=0)).all(axis=1)
        self.assertEqual(empirical["shock_and_joint_crash_days"], (shock & crash).sum())
        self.assertEqual(empirical["conditional_probability"], (shock & crash).sum() / shock.sum())
        self.assertGreater(scenario["student_t"]["conditional_probability"],
                           scenario["independence_probability"])
        self.assertIsNotNone(scenario["student_t"]["conditional_95pct_interval"])

    def test_invalid_or_sparse_inputs(self):
        with self.assertRaisesRegex(ValueError, "Insufficient sample"):
            estimate_tail_risk(np.ones((100, 3)))
        with self.assertRaisesRegex(ValueError, "finite"):
            estimate_tail_risk([[1, np.nan, 1]])
        with self.assertRaisesRegex(ValueError, "positive-definite"):
            estimate_tail_risk(np.ones((3000, 3)))

    def test_vix_lag_and_asset_calendar(self):
        vix = pd.Series([10, 20, 30, 90], index=pd.to_datetime(
            ["2026-10-28", "2026-10-29", "2026-10-30", "2026-11-02"]
        ))
        index = pd.to_datetime(["2026-10-29", "2026-10-30", "2026-11-02", "2026-11-03"])
        a = pd.Series([20, 22, 11, 10], index=index)
        returns, matched = align_returns(vix, {"a": a, "b": 2 * a})
        self.assertEqual(matched.tolist(), list(vix.index[1:]))
        np.testing.assert_allclose(returns["vix_return"], [1, 0.5, 2])
        np.testing.assert_allclose(returns["a"], [0.1, -0.5, -1 / 11])
        with self.assertRaisesRegex(ValueError, "session dates differ"):
            align_returns(vix, {"a": a, "b": a.drop(index[1])})

    def test_input_rejects_duplicate_dates(self):
        content = b"date,close\n2026-10-30,5\n2026-10-30,6\n"
        with patch("pathlib.Path.read_bytes", return_value=content):
            with self.assertRaisesRegex(ValueError, "duplicate session date"):
                read_prices("duplicate.csv")

    def test_single_index_cli_reports_market_crash(self):
        rng = np.random.default_rng(43)
        dates = pd.date_range("2012-01-02", periods=2200, freq="B")
        vix = pd.Series(20 * np.exp(rng.normal(0, 0.1, len(dates)).cumsum()), index=dates)
        index = pd.Series(1000 * np.exp(rng.normal(0, 0.02, len(dates)).cumsum()), index=dates)
        output = io.StringIO()
        with patch("scripts.run_copula_tail_risk.read_prices",
                   side_effect=[(vix, {}), (index, {})]), redirect_stdout(output):
            main(["--vix", "vix.csv", "--asset", "000985", "index.csv",
                  "--asset-source", "test", "--bootstrap", "0"])

        result = json.loads(output.getvalue())
        self.assertEqual(result["protocol"], "v3.0")
        self.assertEqual(result["columns"], ["vix_return", "000985"])
        self.assertEqual(result["sample"]["rows"], len(dates) - 2)
        scenario = result["scenarios"][0]
        empirical = scenario["empirical"]
        self.assertEqual(empirical["conditional_probability"],
                         empirical["shock_and_crash_days"] / empirical["shock_days"])
        self.assertNotIn("joint_crash_days", empirical)
        self.assertEqual(scenario["student_t"]["unconditional_probability"], 0.01)
