"""Replay translatable external formulas on one frozen CSMAR development protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from certalpha import pku_data
from certalpha.accepted_factor_library import AcceptedFactorLibrary, STANDARDIZATION, daily_standardize
from certalpha.csmar_exploration import CSMARExplorationConfig
from certalpha.evaluation_protocol import bind_protocol, content_hash
from certalpha.factor_diversity import (
    daily_cross_section_similarity,
    novelty_against_library,
    predictive_behavior_group_profile,
    predictive_behavior_profile,
)
from certalpha.manifests import code_hash_live
from certalpha.orchestrator import compile_expression
from certalpha.pku_factor_runtime import FactorSpec, build_multifield_panel


ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _regimes(close: pd.DataFrame, labels: pd.DataFrame) -> dict[str, pd.Series]:
    market = labels.mean(axis=1, skipna=True)
    daily = close.pct_change().mean(axis=1, skipna=True)
    vol = daily.rolling(20, min_periods=10).std()
    med = float(vol.dropna().median())
    out = {"bull": market > 0, "bear": market <= 0,
           "high_vol": vol >= med, "low_vol": vol < med}
    for year in sorted(set(close.index.year)):
        out[f"year_{year}"] = pd.Series(close.index.year == year, index=close.index)
    return out


def replay(*, registry_root: Path, accepted_root: Path, limit: int | None = None) -> dict:
    script_sha256 = _sha256(Path(__file__))
    cfg = CSMARExplorationConfig(info_daily_ic=False)
    cards_root = registry_root / "source_cards"
    index = json.loads((cards_root / "index.json").read_text(encoding="utf-8"))
    selected = [x for x in index["items"] if x["import_status"] == "TRANSLATABLE"]
    if limit is not None:
        selected = selected[:limit]
    panel = build_multifield_panel("train", end=cfg.date_end).loc[cfg.date_start:cfg.date_end]
    close = pku_data.load_panel("train", "close").loc[cfg.date_start:cfg.date_end]
    member = pku_data.load_panel("train", "universe_member").loc[cfg.date_start:cfg.date_end]
    tradable = pku_data.load_panel("train", "is_tradable").loc[cfg.date_start:cfg.date_end]
    limit_up = pku_data.load_panel("train", "flag_limit_up").loc[cfg.date_start:cfg.date_end]
    amount = pku_data.load_panel("train", "amount").loc[cfg.date_start:cfg.date_end]
    _, labels = pku_data.development_forward_returns(close, horizon=5)
    eligible = (member.fillna(False).astype(bool) & tradable.fillna(False).astype(bool)
                & limit_up.eq(0).fillna(False) & np.isfinite(close))
    binding = bind_protocol(
        cfg.protocol_ref, universe_id="pku_all_a", universe_type="point_in_time",
        data_source="pku_csmar", date_start=str(close.index.min().date()),
        date_end=str(close.index.max().date()), code_hash=code_hash_live(),
        data_hash=pku_data.batch_data_manifest_hash())
    accepted = AcceptedFactorLibrary(accepted_root).load_all_outputs()
    outputs_root = registry_root / "csmar_replay" / "outputs"
    outputs_root.mkdir(parents=True, exist_ok=True)
    result_rows = []
    output_cache: dict[str, Path] = {}
    analysis_cache: dict[str, tuple[dict, dict, dict]] = {}
    regimes = _regimes(close, labels)
    amount20 = amount.rolling(20, min_periods=10).mean().where(eligible)
    liquidity_pct = amount20.rank(axis=1, pct=True)
    liquidity_groups = {
        "high_liquidity": liquidity_pct >= .7,
        "low_liquidity": liquidity_pct <= .3,
    }
    for item in selected:
        card_path = cards_root / item["path"]
        card = json.loads(card_path.read_text(encoding="utf-8"))
        body = {k: v for k, v in card.items() if k != "source_card_sha256"}
        if card.get("source_card_sha256") != content_hash(body):
            result_rows.append({"candidate_id": item["candidate_id"],
                                "status": "insufficient", "reason": "source_card_hash_mismatch"})
            continue
        expression = card["candidate"]["expression"]
        exact = card["semantic_identity"]["exact_hash"]
        try:
            cache_key = content_hash({"expression_hash": exact,
                                      "protocol_binding_hash": binding["binding_hash"],
                                      "replay_script_sha256": script_sha256,
                                      "standardization": STANDARDIZATION})
            if exact in output_cache:
                path = output_cache[exact]
                standardized = pd.read_parquet(path)
                reused = True
            else:
                path = outputs_root / f"{cache_key}.parquet"
                receipt_path = outputs_root / f"{cache_key}.json"
                if path.is_file():
                    if not receipt_path.is_file():
                        raise RuntimeError("cached_output_has_no_binding_receipt")
                    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                    if (receipt.get("cache_key") != cache_key or
                            receipt.get("output_sha256") != _sha256(path) or
                            receipt.get("replay_script_sha256") != script_sha256 or
                            receipt.get("protocol_binding_hash") != binding["binding_hash"]):
                        raise RuntimeError("cached_output_binding_or_hash_mismatch")
                    standardized = pd.read_parquet(path)
                    reused = True
                else:
                    raw = compile_expression(FactorSpec(expression), panel)(panel)
                    raw = raw.reindex(index=close.index, columns=close.columns).where(eligible)
                    standardized = daily_standardize(raw)
                    tmp_path = path.with_suffix(".parquet.tmp")
                    standardized.to_parquet(tmp_path, compression="zstd")
                    tmp_path.replace(path)
                    receipt = {"cache_key": cache_key,
                               "expression_hash": exact,
                               "protocol_binding_hash": binding["binding_hash"],
                               "replay_script_sha256": script_sha256,
                               "standardization": STANDARDIZATION,
                               "output_sha256": _sha256(path)}
                    receipt_path.write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
                    reused = False
                output_cache[exact] = path
            if exact in analysis_cache:
                novelty, behavior, liquidity_behavior = analysis_cache[exact]
            else:
                novelty = novelty_against_library(
                    standardized, accepted, min_common_stocks=30, min_common_days=20)
                behavior = predictive_behavior_profile(
                    standardized, labels, regimes,
                    min_common_stocks=30, min_regime_days=20)
                liquidity_behavior = predictive_behavior_group_profile(
                    standardized, labels, liquidity_groups, min_common_stocks=30,
                    min_group_days=20, block_length=5, bootstrap_draws=200)
                analysis_cache[exact] = (novelty, behavior, liquidity_behavior)
            result_rows.append({
                "candidate_id": item["candidate_id"], "status": "computed",
                "expression_hash": exact, "output_reused_by_exact_semantics": reused,
                "output_relpath": path.relative_to(registry_root).as_posix(),
                "output_sha256": _sha256(path), "protocol_binding_hash": binding["binding_hash"],
                "accepted_library_n": len(accepted), "accepted_library_novelty": novelty,
                "behavior_profile": behavior,
                "liquidity_behavior_profile": liquidity_behavior,
                "behavior_use": "research_navigation_only",
            })
        except Exception as exc:
            result_rows.append({"candidate_id": item["candidate_id"],
                                "status": "insufficient",
                                "reason": f"runtime_fail_closed:{type(exc).__name__}",
                                "detail": str(exc)[:400]})
    gate = json.loads((ROOT / "profiles" / "pku_certalpha" /
                       "novelty_gate_v2.json").read_text(encoding="utf-8"))
    novelty_threshold = float(gate["selected"]["threshold"])
    exact_ids: dict[str, list[str]] = {}
    for row in result_rows:
        if row["status"] == "computed":
            exact_ids.setdefault(row["expression_hash"], []).append(row["candidate_id"])
    nearest = {key: {"nearest_expression_hash": None, "similarity": 0.0,
                     "novelty": 1.0, "n_rank_dates": 0}
               for key in output_cache}
    keys = sorted(output_cache)
    high_similarity_pairs = []
    # Deterministic approximate-nearest-neighbour retrieval prevents an
    # exhaustive O(F^2*T*N) replay. Exact daily absolute rank correlation is
    # then calculated for the five closest sketch neighbours of every output.
    # The report never describes non-shortlisted pairs as proven dissimilar.
    sample_dates = close.index[np.linspace(0, len(close.index) - 1,
                                           min(120, len(close.index)), dtype=int)]
    coverage_order = close.notna().sum(axis=0).sort_values(ascending=False)
    sample_codes = list(coverage_order.index[:min(300, len(coverage_order))])
    sketches = []
    for key in keys:
        frame = pd.read_parquet(output_cache[key], columns=sample_codes).reindex(sample_dates)
        values = frame.to_numpy(dtype=float)
        valid = np.isfinite(values)
        mean = np.nanmean(values, axis=1, keepdims=True)
        std = np.nanstd(values, axis=1, keepdims=True)
        z = np.where(valid & (std > 1e-12), (values - mean) / std, 0.0)
        sketches.append((z, valid))
    approx = np.eye(len(keys), dtype=float)
    for i in range(len(keys)):
        zi, vi = sketches[i]
        for j in range(i + 1, len(keys)):
            zj, vj = sketches[j]
            common = vi & vj
            n = common.sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                daily = (np.where(common, zi, 0.0) *
                         np.where(common, zj, 0.0)).sum(axis=1) / n
            usable = daily[n >= 30]
            value = float(np.mean(np.abs(usable))) if len(usable) >= 20 else 0.0
            approx[i, j] = approx[j, i] = value
    shortlist: set[tuple[int, int]] = set()
    for i in range(len(keys)):
        order = np.argsort(-approx[i])
        for j in [int(x) for x in order if int(x) != i][:5]:
            shortlist.add((min(i, j), max(i, j)))
    for i, j in sorted(shortlist):
        left_hash, right_hash = keys[i], keys[j]
        left_output = pd.read_parquet(output_cache[left_hash])
        right_output = pd.read_parquet(output_cache[right_hash])
        similarity = daily_cross_section_similarity(
            left_output, right_output,
            min_common_stocks=30, min_common_days=20)
        if similarity["status"] != "computed":
            del left_output, right_output
            continue
        value = float(similarity["mean_abs_cross_section_rank_corr"])
        for this_hash, other_hash in ((left_hash, right_hash),
                                      (right_hash, left_hash)):
            if value > float(nearest[this_hash]["similarity"]):
                nearest[this_hash] = {
                    "nearest_expression_hash": other_hash,
                    "similarity": value, "novelty": 1.0 - value,
                    "n_rank_dates": int(similarity["n_rank_dates"]),
                }
        if 1.0 - value < novelty_threshold:
            high_similarity_pairs.append({
                "left_expression_hash": left_hash,
                "right_expression_hash": right_hash,
                "mean_abs_cross_section_rank_corr": value,
                "novelty": 1.0 - value,
                "n_rank_dates": int(similarity["n_rank_dates"]),
            })
        del left_output, right_output
    if (_sha256(Path(__file__)) != script_sha256 or
            code_hash_live() != binding["runtime"]["code_hash"] or
            pku_data.batch_data_manifest_hash() != binding["runtime"]["data_hash"]):
        raise RuntimeError("source_or_CSMAR_data_changed_during_replay; no manifest sealed")
    output_dedup = {
        "schema_version": "certalpha-external-output-dedup/1.0.0",
        "protocol_binding_hash": binding["binding_hash"],
        "standardization": "daily_cross_section_rank_zscore@1.0.0",
        "novelty_gate_version": gate["gate_version"],
        "novelty_threshold": novelty_threshold,
        "unique_expression_outputs": len(keys),
        "comparison_method": "deterministic_sketch_top5_then_exact_daily_rank_correlation",
        "sketch_dates": len(sample_dates),
        "sketch_securities": len(sample_codes),
        "exact_pair_count": len(shortlist),
        "non_shortlisted_pair_claim": "not_evaluated_exactly; no dissimilarity claim",
        "nearest_by_expression_hash": nearest,
        "candidate_ids_by_expression_hash": {
            key: sorted(value) for key, value in sorted(exact_ids.items())},
        "pairs_below_novelty_threshold": sorted(
            high_similarity_pairs,
            key=lambda x: (x["novelty"], x["left_expression_hash"],
                           x["right_expression_hash"])),
        "claim_boundary": (
            "Output similarity is measured on the bound CSMAR development window. "
            "It is not proof of equal economics or predictive value."),
    }
    output_dedup["report_sha256"] = content_hash(output_dedup)
    (registry_root / "csmar_replay" / "output_dedup_report.json").write_text(
        json.dumps(output_dedup, ensure_ascii=False, indent=2), encoding="utf-8")
    body = {
        "schema_version": "certalpha-external-csmar-replay/1.0.0",
        "protocol_binding": binding,
        "replay_script_sha256": script_sha256,
        "source_index_sha256": index["index_sha256"],
        "accepted_library_n": len(accepted),
        "requested_candidates": len(selected),
        "computed_candidates": sum(x["status"] == "computed" for x in result_rows),
        "insufficient_candidates": sum(x["status"] != "computed" for x in result_rows),
        "unique_output_files": len(output_cache),
        "output_dedup_report_sha256": output_dedup["report_sha256"],
        "results": result_rows,
        "group_coverage": {
            "market_regime": "computed",
            "year": "computed",
            "size": "insufficient_no_point_in_time_size_panel_in_bound_adapter",
            "industry": "insufficient_no_bound_industry_panel_in_adapter",
            "liquidity": "computed_with_20d_amount_cross_section_30pct_groups",
        },
        "multiple_comparison_policy": (
            "Behaviour components are descriptive navigation only; no best subgroup is selected "
            "and no complementarity claim is emitted."),
        "claim_boundary": (
            "External candidates remain EXTERNAL_UNVERIFIED. CSMAR replay output and diversity "
            "do not create accepted or confirmed status."),
    }
    manifest = {**body, "manifest_sha256": content_hash(body)}
    out = registry_root / "csmar_replay" / "manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {k: manifest[k] for k in (
        "requested_candidates", "computed_candidates", "insufficient_candidates",
        "unique_output_files", "accepted_library_n", "manifest_sha256")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry-root", type=Path,
                        default=ROOT / "external_factor_registry")
    parser.add_argument("--accepted-root", type=Path,
                        default=ROOT / "accepted_factor_library")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(json.dumps(replay(registry_root=args.registry_root,
                            accepted_root=args.accepted_root, limit=args.limit),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
