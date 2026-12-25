"""Frozen paired comparison of a baseline and baseline-plus-candidate."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .evaluation_protocol import assert_protocol_binding, content_hash
from .prescreen import daily_rank_ic


SCHEMA_VERSION = "certalpha-frozen-incremental-value/1.0.0"


def freeze_incremental_contract(*, protocol_binding: Mapping[str, Any],
                                baseline_factor_ids: list[str], candidate_id: str,
                                folds: list[Mapping[str, Any]], label_definition: Mapping[str, Any],
                                cost_model: Mapping[str, Any], trading_rules: Mapping[str, Any],
                                evidence_track: str) -> dict[str, Any]:
    assert_protocol_binding(protocol_binding)
    if not baseline_factor_ids or not candidate_id or not folds:
        raise ValueError("baseline, candidate and folds are required")
    body = {
        "schema_version": SCHEMA_VERSION,
        "protocol_binding_hash": protocol_binding["binding_hash"],
        "baseline_factor_ids": sorted(set(baseline_factor_ids)),
        "candidate_id": candidate_id,
        "folds": [dict(x) for x in folds],
        "label_definition": dict(label_definition),
        "cost_model": dict(cost_model),
        "trading_rules": dict(trading_rules),
        "evidence_track": evidence_track,
        "comparison": "baseline versus identical baseline plus one frozen candidate",
    }
    return {**body, "contract_sha256": content_hash(body)}


def _block_bootstrap_ci(delta: pd.Series, *, block: int, seed: int,
                        draws: int = 2000) -> list[float] | None:
    values = delta.dropna().to_numpy(float)
    if len(values) < max(20, block * 3):
        return None
    rng = np.random.default_rng(seed)
    starts = np.arange(0, len(values) - block + 1)
    means = []
    for _ in range(draws):
        sampled = []
        while len(sampled) < len(values):
            s = int(rng.choice(starts))
            sampled.extend(values[s:s + block])
        means.append(float(np.mean(sampled[:len(values)])))
    return [float(np.quantile(means, .025)), float(np.quantile(means, .975))]


def evaluate_incremental_value(*, contract: Mapping[str, Any],
                               protocol_binding: Mapping[str, Any],
                               baseline_predictions: Mapping[str, pd.DataFrame],
                               augmented_predictions: Mapping[str, pd.DataFrame],
                               labels: Mapping[str, pd.DataFrame],
                               baseline_net_returns: Mapping[str, pd.Series],
                               augmented_net_returns: Mapping[str, pd.Series],
                               min_stocks: int = 30, seed: int = 20261023) -> dict[str, Any]:
    assert_protocol_binding(protocol_binding)
    core = {k: v for k, v in contract.items() if k != "contract_sha256"}
    if contract.get("contract_sha256") != content_hash(core):
        raise ValueError("incremental contract hash mismatch")
    if contract.get("protocol_binding_hash") != protocol_binding.get("binding_hash"):
        raise ValueError("incremental protocol binding mismatch")
    expected = {str(x["fold_id"]) for x in contract["folds"]}
    collections = (baseline_predictions, augmented_predictions, labels,
                   baseline_net_returns, augmented_net_returns)
    if any(set(map(str, x.keys())) != expected for x in collections):
        raise ValueError("all comparison inputs must contain the frozen folds exactly")
    fold_rows = []
    all_base_net, all_aug_net = [], []
    for fold in sorted(expected):
        b, a, y = baseline_predictions[fold], augmented_predictions[fold], labels[fold]
        if not (b.index.equals(a.index) and b.index.equals(y.index)
                and b.columns.equals(a.columns) and b.columns.equals(y.columns)):
            raise ValueError(f"prediction/label alignment mismatch: {fold}")
        bic = daily_rank_ic(b, y, min_stocks=min_stocks).dropna()
        aic = daily_rank_ic(a, y, min_stocks=min_stocks).dropna()
        common = bic.index.intersection(aic.index)
        br, ar = baseline_net_returns[fold], augmented_net_returns[fold]
        if not br.index.equals(ar.index):
            raise ValueError(f"net return alignment mismatch: {fold}")
        all_base_net.append(br.rename(fold)); all_aug_net.append(ar.rename(fold))
        fold_rows.append({"fold_id": fold, "n_ic_days": int(len(common)),
                          "baseline_mean_rankic": float(bic.loc[common].mean()),
                          "augmented_mean_rankic": float(aic.loc[common].mean()),
                          "delta_mean_rankic": float((aic.loc[common] - bic.loc[common]).mean()),
                          "delta_mean_net_return": float((ar - br).dropna().mean())})
    base_net = pd.concat(all_base_net, axis=0)
    aug_net = pd.concat(all_aug_net, axis=0)
    delta_net = aug_net.to_numpy(float) - base_net.to_numpy(float)
    delta_series = pd.Series(delta_net)
    ci = _block_bootstrap_ci(delta_series, block=max(
        5, int(protocol_binding["protocol"]["holding_period"]["trading_days"])), seed=seed)
    verdict = "insufficient" if ci is None else (
        "positive_increment" if ci[0] > 0 else "no_confirmed_increment")
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_sha256": contract["contract_sha256"],
        "status": "computed" if ci is not None else "insufficient",
        "verdict": verdict,
        "folds": fold_rows,
        "delta_mean_net_return": float(delta_series.mean()),
        "delta_net_return_block_bootstrap_95ci": ci,
        "independent_evidence": contract.get("evidence_track") in {
            "independent_history", "forward"},
        "claim_boundary": (
            "Historical-development and independent/forward evidence must remain separately "
            "reported. A diversity pass is not an incremental-value result."),
    }


__all__ = ["evaluate_incremental_value", "freeze_incremental_contract"]
