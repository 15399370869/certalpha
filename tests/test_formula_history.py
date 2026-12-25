"""Formula lookback arithmetic used by forward-account registration."""
import pytest

from certalpha.formula_history import history_requirement


def manifest(*expressions):
    return {'features': [{'feature_id': f'f{i}', 'expression': e}
                         for i, e in enumerate(expressions)]}


def test_rolling_window_counts_its_own_history():
    result = history_requirement(manifest('ts_mean($close, 5)'))
    assert result['formula_sessions'] == 5
    assert result['per_feature'] == {'f0': 5}


def test_nested_shift_and_rolling_add_up():
    result = history_requirement(manifest('ts_mean(Ref($close, 3), 5)'))
    assert result['formula_sessions'] == 8


def test_pairwise_lookback_reads_third_argument():
    result = history_requirement(manifest('Corr($close, $open, 10)'))
    assert result['formula_sessions'] == 10


def test_plain_arithmetic_requires_one_session():
    assert history_requirement(manifest('($close-$open)/$open'))['formula_sessions'] == 1


def test_manifest_maximum_drives_the_requirement():
    result = history_requirement(manifest('ts_mean($close, 3)', 'ts_std($close, 60)'))
    assert result['formula_sessions'] == 60
    assert result['per_feature'] == {'f0': 3, 'f1': 60}


def test_buffer_is_added_to_the_warmup_only():
    result = history_requirement(manifest('ts_mean($close, 5)'), buffer_sessions=20)
    assert result['formula_sessions'] == 5
    assert result['buffer_sessions'] == 20
    assert result['warmup_sessions'] == 25


def test_strict_never_relaxes_a_nonconstant_window():
    with pytest.raises(ValueError):
        history_requirement(manifest('ts_mean($close, n)'), strict=False)


def test_invalid_window_is_rejected():
    for expression in ('ts_mean($close, 0)', 'ts_mean($close, -3)', 'ts_mean($close, 2.5)'):
        with pytest.raises(ValueError):
            history_requirement(manifest(expression))


def test_manifest_without_features_is_rejected():
    for value in ({}, {'features': []}, None):
        with pytest.raises(ValueError):
            history_requirement(value)
