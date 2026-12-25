"""Fixed-model paired exploration. Predictive metrics only; not a trading certificate."""
from __future__ import annotations

import time
import hashlib
import json
import numpy as np
import pandas as pd


def evaluate_increment(frame: pd.DataFrame, baseline: list[str], candidate: str,
                       protocol: dict, *, execution_panel=None, execution_options=None, extra_candidates=None) -> dict:
    """Long table: date, instrument, label_end, target, and feature columns.

    Fit a fixed ridge model on train, compare both arms on identical validation
    rows. label_end must be the last date used to construct each target.
    Input feature PIT correctness must be checked by the existing factor gates.
    """
    required = {"train_start", "train_end", "valid_start", "valid_end", "holdout_start",
                "universe", "data_version", "code_version", "label", "cost_assumptions", "ridge_alpha"}
    if any(k not in protocol or protocol[k] in (None, "") for k in required):
        raise ValueError("Protocol incomplete: " + ", ".join(sorted(required)))
    alpha = float(protocol["ridge_alpha"])
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("ridge_alpha must be finite and positive")
    ts, te, vs, ve, hs = [pd.Timestamp(protocol[k]) for k in
                        ("train_start", "train_end", "valid_start", "valid_end", "holdout_start")]
    if not ts <= te < vs <= ve < hs:
        raise ValueError("Require train < validation < holdout with disjoint date ranges")
    additions = [candidate] + list(extra_candidates or [])
    reserved = {"date", "instrument", "label_end", "target"}
    if (not baseline or set(additions) & set(baseline) or len(set(additions)) != len(additions) or len(set(baseline)) != len(baseline)
            or reserved.intersection(baseline + additions)):
        raise ValueError("Feature columns must be distinct from each other and labels")
    cols = ["date", "instrument", "label_end", "target"] + baseline + additions
    df = frame.loc[:, cols].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["label_end"] = pd.to_datetime(df["label_end"])
    if df[["date", "instrument", "label_end"]].isna().any().any():
        raise ValueError("Missing row identity or label availability date")
    if df.duplicated(["date", "instrument"]).any():
        raise ValueError("Duplicate date/instrument observations")
    if (df.label_end < df.date).any():
        raise ValueError("label_end precedes observation")
    # Fail closed: this entrypoint cannot receive or consume sealed rows/labels.
    if (df.date >= hs).any() or (df.label_end >= hs).any():
        raise ValueError("Input contains holdout rows or labels extending into holdout")
    numeric = ["target"] + baseline + additions
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="raise")
    n_input = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=numeric)
    df = df.sort_values(["date", "instrument"])
    # Purge training targets that are not available before validation begins.
    train = df[(df.date >= ts) & (df.date <= te) & (df.label_end < vs)]
    valid = df[(df.date >= vs) & (df.date <= ve) & (df.label_end <= ve)]
    if len(train) < max(20, len(baseline) + 3) or valid.date.nunique() < 10:
        raise ValueError("Insufficient training rows or validation dates")

    timings = {}
    def predict(features):
        started = time.perf_counter()
        x = train[features].to_numpy(dtype=float)
        z = valid[features].to_numpy(dtype=float)
        mean, std = x.mean(axis=0), x.std(axis=0)
        std[std < 1e-12] = 1.0
        x, z = (x - mean) / std, (z - mean) / std
        y = train.target.to_numpy(dtype=float)
        coef = np.linalg.solve(x.T @ x + alpha * np.eye(len(features)), x.T @ (y - y.mean()))
        output = z @ coef + y.mean()
        timings[str(len(features))] = time.perf_counter() - started
        return output

    valid = valid.copy()
    valid["baseline_pred"] = predict(baseline)
    valid["augmented_pred"] = predict(baseline + additions)
    daily = []
    for date, group in valid.groupby("date"):
        if len(group) < 5 or group.target.nunique() < 2:
            continue
        row = {"date": str(date.date()), "n": len(group)}
        for arm in ("baseline", "augmented"):
            pred = group[arm + "_pred"]
            row[arm + "_ic"] = pred.corr(group.target)
            row[arm + "_rankic"] = pred.rank().corr(group.target.rank())
        if all(np.isfinite(v) for k, v in row.items() if k not in {"date", "n"}):
            daily.append(row)
    if len(daily) < 10:
        raise ValueError("Fewer than 10 paired finite daily observations")
    d = pd.DataFrame(daily)
    metrics = {arm: {metric: float(d[f"{arm}_{metric}"].mean()) for metric in ("ic", "rankic")}
               for arm in ("baseline", "augmented")}
    delta = {m: metrics["augmented"][m] - metrics["baseline"][m] for m in ("ic", "rankic")}
    rng = np.random.default_rng(int(protocol.get("random_seed", 42)))
    block_len = min(len(d), max(1, int(protocol.get("bootstrap_block_days", 5))))
    uncertainty = {}
    for metric in ("ic", "rankic"):
        values = (d["augmented_"+metric] - d["baseline_"+metric]).to_numpy()
        draws = []
        for _ in range(200):
            starts = rng.integers(0, len(values), size=int(np.ceil(len(values)/block_len)))
            sample = np.concatenate([values[(start + np.arange(block_len)) % len(values)] for start in starts])[:len(values)]
            draws.append(float(sample.mean()))
        uncertainty[metric] = {"low": float(np.quantile(draws,.025)), "high": float(np.quantile(draws,.975)),
            "method": "paired circular block bootstrap", "block_days": block_len, "draws": 200,
            "seed": int(protocol.get("random_seed",42)), "boundary": "descriptive; not adjusted for adaptive search"}
    windows = []
    for block in np.array_split(np.arange(len(d)), min(3, len(d))):
        part = d.iloc[block]
        windows.append({"start": part.date.iloc[0], "end": part.date.iloc[-1], "n_days": len(part),
                        "delta_ic": float((part.augmented_ic-part.baseline_ic).mean()),
                        "delta_rankic": float((part.augmented_rankic-part.baseline_rankic).mean())})
    execution = {"status": "not_evaluated", "reason": "Execution panel/options not supplied"}
    if execution_panel is not None:
        if not execution_options or "corporate_actions" not in execution_options:
            raise ValueError("Explicit execution options and corporate actions are required")
        if execution_panel.index.min() < vs or execution_panel.index.max() > ve:
            raise ValueError("Execution panel must stay within the frozen validation window")
        from .portfolio_execution import run_portfolio_execution
        outputs = {}
        for arm in ("baseline", "augmented"):
            scores = valid.pivot(index="date", columns="instrument", values=arm + "_pred")
            outputs[arm] = run_portfolio_execution(scores, execution_panel.copy(deep=True), **execution_options)
            if outputs[arm].get("status") != "COMPUTED":
                raise ValueError("Incomplete portfolio execution: " + arm)
        if outputs["baseline"].get("protocol_hash") != outputs["augmented"].get("protocol_hash"):
            raise ValueError("Paired execution protocol mismatch")
        fields = ("net_return", "max_drawdown", "turnover")
        summary = {a: dict(outputs[a].get("summary", {})) for a in outputs}
        for a in outputs:
            journal = outputs[a].get("trade_journal") or {}
            if journal.get("complete") is not True:
                raise ValueError("Execution requires a complete trade journal")
            equity = np.array([journal["initial_cash_cents"]] + [r["equity_cents"] for r in journal["daily"]], dtype=float)
            summary[a]["max_drawdown"] = float(np.max(1 - equity / np.maximum.accumulate(equity)))
        differences = {k: summary["augmented"][k] - summary["baseline"][k] for k in fields
                       if all(isinstance(summary[a].get(k), (int,float)) for a in outputs)}
        execution = {"status": "computed", "arms": outputs, "delta_metrics": differences,
                     "metrics": summary, "scope": execution_options, "claim_boundary": "Exploration only; inherited execution assumptions"}
    config = dict(protocol, baseline_features=baseline, candidate=candidate, additional_candidates=additions[1:], model="fixed_ridge_v1")
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    content_hash = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()
    baseline_id = hashlib.sha256(json.dumps({"protocol": protocol, "features": baseline,
        "common_input_hash": content_hash}, sort_keys=True).encode()).hexdigest()
    return {"status": "exploration_only", "baseline_id": baseline_id, "protocol_hash": key, "input_hash": content_hash,
            "scope": config, "metrics": metrics, "delta_metrics": delta,
            "uncertainty": uncertainty, "window_stability": windows,
            "complexity": {"baseline_features": len(baseline), "augmented_features": len(baseline)+len(additions),
                           "fit_predict_seconds": timings, "timing_note": "single-run descriptive timing, not a benchmark"},
            "execution_comparison": execution,
            "n_input": n_input, "n_complete": len(df), "n_train": len(train),
            "n_valid": len(valid), "n_paired_days": len(daily), "daily": daily,
            "limitations": "Exploration only. Trading metrics require execution_comparison.status=computed. No independent certification; validation participates in search."}


def decision_feedback_from_increment(result, *, candidate_id, pool, feedback_scope, expression=''):
    from .decision_feedback import paired_feedback
    ex = result.get('execution_comparison', {})
    if result.get('status') != 'exploration_only' or ex.get('status') != 'computed':
        raise ValueError('Paired exploration execution is not available')
    return paired_feedback(candidate_id, expression=expression, scope=feedback_scope, pool=pool,
        baseline=ex['arms']['baseline']['trade_journal'], augmented=ex['arms']['augmented']['trade_journal'],
        block=int(result['scope'].get('bootstrap_block_days', 5)), seed=int(result['scope'].get('random_seed', 42)),
        risk_metric=result['scope'].get('risk_metric'))


def evaluate_ablation(frame, baseline, candidates, protocol, **kwargs):
    """Freeze the common sample across baseline, full model and each leave-one-out arm."""
    if not candidates or len(set(candidates)) != len(candidates) or set(candidates) & set(baseline):
        raise ValueError("Candidates must be nonempty, unique and disjoint from baseline")
    common = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["target"] + baseline + candidates)
    # Each comparison uses the same ordered full feature set; the removed feature
    # is appended last by evaluate_increment. Ridge is invariant to that ordering.
    full = evaluate_increment(common, baseline, candidates[0], protocol, extra_candidates=candidates[1:], **kwargs)
    pairs = {}
    for candidate in candidates:
        without = baseline + [c for c in candidates if c != candidate]
        pairs[candidate] = evaluate_increment(common, without, candidate, protocol, **kwargs)
    return {"status": "exploration_only", "common_rows": len(common), "candidates": candidates,
            "full_vs_baseline": full, "leave_one_out": pairs, "scope": protocol,
            "note": "Each delta is full model minus full model without this candidate; not additive attribution."}
