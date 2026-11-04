"""Estimate lower-tail crash risk conditional on an observed stress proxy."""

from itertools import combinations

import numpy as np
from scipy import linalg, optimize, special, stats

DF_BOUNDS = (2.01, 100.0)


def _fit(values):
    """Kendall's tau inversion, then profile pseudo-likelihood for t degrees of freedom."""
    dim = values.shape[1]
    correlation = np.eye(dim)
    for i, j in combinations(range(dim), 2):
        tau = stats.kendalltau(values[:, i], values[:, j]).statistic
        correlation[i, j] = correlation[j, i] = np.sin(np.pi * tau / 2)
    if not np.isfinite(correlation).all() or np.linalg.eigvalsh(correlation)[0] <= 1e-8:
        raise ValueError("Cannot fit a positive-definite copula to these columns")

    ranks = stats.rankdata(values, axis=0) / (len(values) + 1)
    chol = np.linalg.cholesky(correlation)
    whiten = linalg.solve_triangular(chol, np.eye(dim), lower=True)
    log_det_half = np.log(chol.diagonal()).sum()

    def loss(df):
        x = special.stdtrit(df, ranks)
        squared = np.square(x @ whiten.T).sum(axis=1)
        log_joint = (
            special.gammaln((df + dim) / 2) - special.gammaln(df / 2)
            - dim / 2 * np.log(df * np.pi) - log_det_half
            - (df + dim) / 2 * np.log1p(squared / df)
        )
        return float((stats.t.logpdf(x, df).sum(axis=1) - log_joint).sum())

    fit = optimize.minimize_scalar(loss, bounds=DF_BOUNDS, method="bounded")
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError("Student-t degrees of freedom fit failed")
    return correlation, float(fit.x)


def _tail_probability(correlation, probabilities, points, df=None):
    """Integrate a Gaussian or t rectangle by sequential truncated conditionals."""
    chol = np.linalg.cholesky(correlation)
    thresholds = (special.ndtri(probabilities) if df is None
                  else special.stdtrit(df, probabilities))
    dim = len(thresholds)
    innovations = np.zeros((len(points), dim - 1))
    weight = np.ones(len(points))
    squared = np.zeros(len(points))
    for i, threshold in enumerate(thresholds):
        center = innovations[:, :i] @ chol[i, :i]
        scale = 1 if df is None else np.sqrt((df + squared) / (df + i))
        bound = (threshold - center) / (chol[i, i] * scale)
        mass = special.ndtr(bound) if df is None else special.stdtr(df + i, bound)
        weight *= mass
        if i < dim - 1:
            quantile = np.clip(points[:, i] * mass, np.finfo(float).tiny, 1 - 1e-15)
            draw = (special.ndtri(quantile) if df is None
                    else special.stdtrit(df + i, quantile))
            innovations[:, i] = scale * draw
            squared += np.square(innovations[:, i])
    return float(weight.mean())


def _empirical(values, shock_q, crash_q):
    thresholds = np.quantile(values, [shock_q, crash_q], axis=0)
    shock_cut = thresholds[0, 0]
    crash_cuts = thresholds[1, 1:]
    shock = values[:, 0] <= shock_cut
    crash = np.all(values[:, 1:] <= crash_cuts, axis=1)
    shocks = int(shock.sum())
    both = int((shock & crash).sum())
    crash_label = "crash" if values.shape[1] == 2 else "joint_crash"
    return {
        "shock_return_at_cutoff": float(-shock_cut),
        "asset_returns_at_cutoff": crash_cuts.tolist(),
        "shock_days": shocks,
        f"{crash_label}_days": int(crash.sum()),
        f"shock_and_{crash_label}_days": both,
        "conditional_probability": both / shocks,
        "unconditional_probability": float(crash.mean()),
    }


def estimate_tail_risk(
    returns, *, shock_q=0.01, crash_quantiles=(0.01, 0.005),
    bootstrap=300, block_size=10, seed=20261104,
):
    """Use a shock return followed by one or more asset returns per date."""
    returns = np.asarray(returns, dtype=float)
    if (returns.ndim != 2 or returns.shape[1] < 2
            or not np.isfinite(returns).all()):
        raise ValueError("Expected finite aligned returns for one shock and at least one asset")
    quantiles = (shock_q, *crash_quantiles)
    if not crash_quantiles or not all(0 < q < 0.5 for q in quantiles):
        raise ValueError("Quantiles must be between zero and 0.5")
    n, dim = returns.shape
    if n * min(quantiles) < 10:
        raise ValueError("Insufficient sample: need at least ten rows per nominal marginal tail")
    if not 1 <= block_size <= n or bootstrap < 0:
        raise ValueError("Invalid block size or bootstrap count")
    values = returns.copy()
    values[:, 0] *= -1
    correlation, df = _fit(values)

    single_asset = dim == 2

    def probabilities(matrix, degrees, q, points):
        all_bounds = [shock_q] + [q] * (dim - 1)
        return [
            _tail_probability(matrix, all_bounds, points, degrees) / shock_q,
            q if single_asset else _tail_probability(matrix[1:, 1:], all_bounds[1:], points, degrees),
        ]

    sobol = stats.qmc.Sobol(d=dim - 1, scramble=True, seed=seed).random_base2(15)
    rng = np.random.default_rng(seed)
    samples = {q: [] for q in crash_quantiles}
    failed = 0
    blocks = (n + block_size - 1) // block_size
    for _ in range(bootstrap):
        starts = rng.integers(0, n - block_size + 1, blocks)
        rows = (starts[:, None] + np.arange(block_size)).ravel()[:n]
        sample = values[rows]
        try:
            boot_correlation, boot_df = _fit(sample)
        except ValueError:
            failed += 1
            continue
        for q in crash_quantiles:
            modeled = probabilities(boot_correlation, boot_df, q, sobol[:2048])
            observed = _empirical(sample, shock_q, q)["conditional_probability"]
            samples[q].append([*modeled, observed])

    scenarios = []
    event_count = "shock_and_crash_days" if single_asset else "shock_and_joint_crash_days"
    sparse_flag = "few_observed_crash_events" if single_asset else "few_observed_joint_events"
    for q in crash_quantiles:
        empirical = _empirical(values, shock_q, q)
        student = probabilities(correlation, df, q, sobol)
        gaussian = probabilities(correlation, None, q, sobol)
        intervals = None
        if len(samples[q]) >= max(40, 0.9 * bootstrap):
            intervals = np.quantile(samples[q], [0.025, 0.975], axis=0).T.tolist()
        scenarios.append({
            "crash_quantile": q,
            "empirical": empirical,
            "student_t": {
                "conditional_probability": student[0],
                "unconditional_probability": student[1],
                "conditional_95pct_interval": intervals[0] if intervals else None,
                "unconditional_95pct_interval": intervals[1] if intervals else None,
            },
            "gaussian": {"conditional_probability": gaussian[0],
                         "unconditional_probability": gaussian[1]},
            "independence_probability": q ** (dim - 1),
            "empirical_conditional_95pct_interval": intervals[2] if intervals else None,
            sparse_flag: empirical[event_count] < 10,
        })

    pairwise = []
    for i, j in combinations(range(dim), 2):
        rho = correlation[i, j]
        coefficient = 2 * special.stdtr(df + 1, -np.sqrt((df + 1) * (1 - rho) / (1 + rho)))
        pairwise.append({"column_indices": [i, j], "lower_tail_dependence": float(coefficient)})
    return {
        "shock_quantile": shock_q,
        "student_t_df": df,
        "df_near_fit_boundary": min(df - DF_BOUNDS[0], DF_BOUNDS[1] - df) < 0.01,
        "copula_correlation": correlation.tolist(),
        "pairwise_student_t": pairwise,
        "bootstrap": {"requested": bootstrap, "failed": failed,
                      "block_size": block_size, "seed": seed},
        "scenarios": scenarios,
    }
