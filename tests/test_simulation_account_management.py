import sqlite3

import pandas as pd
import pytest

from scripts.simulation_dashboard.management import change_accounts, removed_accounts, holding_percentages


def test_removal_is_persistent_scoped_idempotent_and_recoverable(tmp_path):
    path = tmp_path / 'management.sqlite3'
    entry = {'kind': 'json', 'root': str(tmp_path / 'first')}
    other = {**entry, 'root': str(tmp_path / 'second')}
    change_accounts(path, entry, ['a', 'b'], available=['a', 'b', 'c'])
    change_accounts(path, entry, ['a'], available=['a', 'b', 'c'])
    assert removed_accounts(path, entry) == {'a', 'b'}
    assert removed_accounts(path, other) == set()
    change_accounts(path, entry, ['a'], available=['a', 'b', 'c'], restore=True)
    assert removed_accounts(path, entry) == {'b'}
    with sqlite3.connect(path) as db:
        assert db.execute('SELECT count(*) FROM account_actions').fetchone()[0] == 3
    with pytest.raises(ValueError):
        change_accounts(path, entry, ['outside'], available=['a', 'b'])
    assert removed_accounts(path, entry) == {'b'}


def test_percentages_use_all_stocks_and_total_equity_including_cash():
    positions = pd.DataFrame({'market_value_cents': [20000, 30000]})
    result = holding_percentages(positions, 100000)
    assert result['equity_pct'].tolist() == [20., 30.]
    assert result['stock_pct'].tolist() == [40., 60.]
    assert 'equity_pct' not in positions
    assert holding_percentages(positions * 0, 100000)['stock_pct'].isna().all()
    with pytest.raises(ValueError):
        holding_percentages(positions, 0)
