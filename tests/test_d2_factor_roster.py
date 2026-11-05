import pytest

from certalpha.d2_factor_roster import change, create, require_data_gate, validate


def test_factor_can_exit_and_reenter_without_losing_catalog_position():
    ids = ['a', 'b', 'c']
    initial = create(ids, 'manifest-sha')
    removed = change(initial, ids, 'manifest-sha', 'exclude', 'b', 'source review')
    restored = change(removed, ids, 'manifest-sha', 'include', 'b', 'source verified')
    assert removed['active_factor_ids'] == ['a', 'c']
    assert validate(restored, ids, 'manifest-sha') == ids
    assert restored['events'][-1]['previous_sha256'] == removed['sha256']
    assert initial['active_factor_ids'] == ids


def test_roster_rejects_unknown_duplicate_and_tampering():
    ids = ['a', 'b']
    with pytest.raises(ValueError): create(['a', 'a'], 'manifest-sha')
    roster = create(ids, 'manifest-sha')
    with pytest.raises(ValueError): change(roster, ids, 'manifest-sha', 'exclude', 'z', 'reason')
    with pytest.raises(ValueError): change(roster, ids, 'manifest-sha', 'include', 'a', 'reason')
    roster['active_factor_ids'] = ['a']
    with pytest.raises(ValueError): validate(roster, ids, 'manifest-sha')


def test_data_gate_is_bound_to_exact_input_and_validation_flags():
    gate = dict(schema='d2-stock-data-validation/v1', status='PASSED',
                input_manifest_sha256='manifest-sha', panel_sha256='panel-sha',
                point_in_time_verified=True, corporate_actions_verified=True,
                stock_lifecycle_verified=True)
    require_data_gate(gate, 'manifest-sha', 'panel-sha')
    with pytest.raises(ValueError): require_data_gate(gate, 'other', 'panel-sha')
    gate['stock_lifecycle_verified'] = False
    with pytest.raises(ValueError): require_data_gate(gate, 'manifest-sha', 'panel-sha')
