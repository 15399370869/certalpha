from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from certalpha.factor_search.canonicalize import (
    algebraic_canonicalize,
    canonicalize,
    rank_semantic_identity,
)
from certalpha.factor_search.semantic_dedup import (
    BehaviorFingerprint,
    BehaviorThresholds,
    SemanticDeduplicator,
    behavior_sample_sha256,
    compare_behavior,
)


def test_layer1_keeps_associative_commutative_and_double_negative_identity():
    assert canonicalize("close + (open + volume)") == canonicalize(
        "volume + (close + open)")
    assert canonicalize("-(-close)") == canonicalize("close")


def test_layer2_constant_folding_and_neutral_elements():
    assert algebraic_canonicalize("close + (2 + 3)") == \
        algebraic_canonicalize("close + 5")
    assert algebraic_canonicalize("1 * (close + 0)") == \
        algebraic_canonicalize("close")
    assert algebraic_canonicalize("close - close") == "0"


def test_layer2_registered_window_equivalences():
    assert algebraic_canonicalize("delay(delay(close, 5), 10)") == \
        algebraic_canonicalize("delay(close, 15)")
    assert algebraic_canonicalize("ts_sum(close, 20) / 20") == \
        algebraic_canonicalize("ts_mean(close, 20)")


def test_rank_and_scale_equivalence_retains_direction():
    base = rank_semantic_identity("rank(close)")
    positive = rank_semantic_identity("scale(rank(2 * close + 5))")
    negative = rank_semantic_identity("rank(-2 * close + 5)")
    assert base.sha256 == positive.sha256 == negative.sha256
    assert base.orientation == positive.orientation == 1
    assert negative.orientation == -1


def test_symbolic_registry_reports_three_distinct_layers():
    registry = SemanticDeduplicator()
    assert registry.check_and_register_symbolic("e1", "close + open")["duplicate"] is False
    exact = registry.check_and_register_symbolic("e2", "open + close")
    assert (exact["duplicate"], exact["layer"], exact["duplicate_of"]) == \
        (True, "ast_exact", "e1")

    assert registry.check_and_register_symbolic("a1", "volume + 5")["duplicate"] is False
    algebraic = registry.check_and_register_symbolic("a2", "volume + (2 + 3)")
    assert algebraic["layer"] == "algebraic"

    assert registry.check_and_register_symbolic("r1", "rank(high)")["duplicate"] is False
    rank = registry.check_and_register_symbolic("r2", "rank(-2 * high + 5)")
    assert rank["layer"] == "rank_order"
    assert rank["orientation"] == -1


def _frame(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(size=(10, 60)),
        index=pd.date_range("2020-01-01", periods=10),
        columns=[f"S{i:03d}" for i in range(60)],
    )


def _fingerprint(candidate_id: str, frame: pd.DataFrame,
                 *, data_version: str = "data-v1") -> BehaviorFingerprint:
    sha = behavior_sample_sha256(frame.index, frame.columns,
                                 data_version=data_version)
    return BehaviorFingerprint.from_frame(
        candidate_id, frame, sample_id="frozen-mine-sample-v1",
        sample_sha256=sha, data_version=data_version)


def test_behavior_fingerprint_detects_high_correlation_syntax_difference():
    raw = _frame()
    thresholds = BehaviorThresholds(min_common=500, top_k_overlap=0.95)
    registry = SemanticDeduplicator(thresholds=thresholds, top_k=10)
    assert registry.check_and_register_symbolic(
        "b1", "ts_mean(close, 20)")["duplicate"] is False
    assert registry.check_and_register_behavior(
        _fingerprint("b1", raw))["duplicate"] is False
    assert registry.check_and_register_symbolic(
        "b2", "ema(close, 20)")["duplicate"] is False
    decision = registry.check_and_register_behavior(
        _fingerprint("b2", raw * 3.0 + 7.0))
    assert decision["duplicate"] is True
    assert decision["layer"] == "behavior_similarity"
    assert decision["duplicate_of"] == "b1"
    assert decision["orientation"] == 1
    assert decision["metrics"]["rank_abs_corr"] == pytest.approx(1.0)
    assert decision["metrics"]["top_k_overlap"] == pytest.approx(1.0)


def test_behavior_fingerprint_recognises_direction_equivalence():
    raw = _frame()
    left = _fingerprint("left", raw)
    right = _fingerprint("right", -raw)
    metrics = compare_behavior(
        right, left, top_k=10,
        thresholds=BehaviorThresholds(min_common=500, top_k_overlap=0.95))
    assert metrics["duplicate"] is True
    assert metrics["orientation"] == -1
    assert metrics["output_corr"] == pytest.approx(-1.0)
    assert metrics["top_k_overlap"] == pytest.approx(1.0)


def test_missing_pattern_prevents_false_behavior_duplicate():
    raw = _frame()
    changed = raw.copy()
    changed.iloc[:, :20] = np.nan
    metrics = compare_behavior(
        _fingerprint("changed", changed), _fingerprint("raw", raw), top_k=10,
        thresholds=BehaviorThresholds(min_common=300, top_k_overlap=0.90,
                                      observed_mask_jaccard=0.99))
    assert metrics["output_abs_corr"] == pytest.approx(1.0)
    assert metrics["observed_mask_jaccard"] < 0.99
    assert metrics["duplicate"] is False


def test_behavior_comparison_fails_closed_on_sample_mismatch():
    raw = _frame()
    with pytest.raises(ValueError, match="same frozen sample"):
        compare_behavior(
            _fingerprint("a", raw, data_version="v1"),
            _fingerprint("b", raw, data_version="v2"), top_k=10,
            thresholds=BehaviorThresholds(min_common=500))


def test_behavior_fingerprint_recomputes_sample_binding():
    raw = _frame()
    wrong = behavior_sample_sha256(raw.index, raw.columns, data_version="wrong")
    with pytest.raises(ValueError, match="does not match"):
        BehaviorFingerprint.from_frame(
            "x", raw, sample_id="frozen-mine-sample-v1",
            sample_sha256=wrong, data_version="right")
