import json

import numpy as np
import pandas as pd
import pytest

from scripts import _ws_run_factor as worker
from scripts import workspace_server as ws


@pytest.fixture
def inputs(monkeypatch):
    monkeypatch.setattr(worker, '_live', lambda *a, **kw: None)
    dates = pd.bdate_range('2022-01-03', periods=45)
    scores = pd.DataFrame(np.tile(np.arange(20.), (45, 1)), index=dates,
                          columns=[f'{i:06d}' for i in range(20)])
    labels = scores * 0 + 0.01
    panel = pd.concat({'open': scores * 0 + 10, 'close': scores * 0 + 10}, axis=1)
    return scores, labels, panel


def chart(inputs, **kw):
    scores, labels, panel = inputs
    return worker._chart_series(lambda p: scores, panel, labels, 'unused', **kw)


def test_benchmark_only_missing_aborts(inputs):
    inputs[1].iloc[5, 0] = np.nan
    with pytest.raises(worker.BacktestDataGapError, match='forward_return') as exc:
        chart(inputs)
    assert exc.value.details['date'] == '2022-01-10'
    assert exc.value.details['codes'] == ['000000']


def test_selected_missing_aborts(inputs):
    inputs[1].iloc[5, -1] = np.nan
    with pytest.raises(worker.BacktestDataGapError):
        chart(inputs)


@pytest.mark.parametrize('horizon', [1, 3, 5, 10])
def test_nav_date_is_label_maturity_not_one_day_later(inputs, horizon):
    scores, _, _ = inputs
    series, _ = chart(inputs, hold=horizon)
    assert series['nav'][0]['d'] == str(scores.index[horizon].date())
    assert len(series['nav']) == (len(scores) - 1) // horizon


@pytest.mark.parametrize('kw', [{'hold': 0}, {'hold': 1.5}, {'top_n': 0},
                               {'chunk': 0}, {'cost': float('nan')}, {'cost': -1}])
def test_invalid_chart_parameters_raise(inputs, kw):
    with pytest.raises(ValueError):
        chart(inputs, **kw)


def test_all_nan_scores_abort(inputs):
    inputs[0].iloc[:] = np.nan
    with pytest.raises(worker.BacktestDataGapError):
        chart(inputs)


def test_midstream_signal_hole_aborts(inputs):
    inputs[0].iloc[5] = np.nan
    with pytest.raises(worker.BacktestDataGapError):
        chart(inputs)


def test_misaligned_labels_raise(inputs):
    scores, labels, panel = inputs
    with pytest.raises(ValueError, match='match factor'):
        chart((scores, labels.iloc[::-1], panel))


def test_duplicate_dates_raise(inputs):
    scores, labels, panel = inputs
    dates = list(scores.index)
    dates[1] = dates[0]
    for frame in inputs:
        frame.index = pd.DatetimeIndex(dates)
    with pytest.raises(ValueError, match='unique'):
        chart(inputs)


def test_infinite_scores_raise(inputs):
    inputs[0].iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match='infinite'):
        chart(inputs)


def test_impossible_returns_raise(inputs):
    inputs[1].iloc[0] = -2.
    with pytest.raises(ValueError, match='收益标签'):
        chart(inputs)


@pytest.mark.parametrize('exit_code', [1, 2, -1])
def test_nonzero_exit_cannot_publish_printed_success(exit_code):
    result = ws._parse_factor_worker_result('##WS_RESULT## ' + json.dumps({
        'status': 'success', 'metrics': {'ann_ret': 99}, 'series': {'nav': [1]}}), exit_code)
    assert result['status'] == 'failed' and not result['evaluated']
    assert result['error_class'] == 'WORKER_NONZERO_EXIT'
    assert 'metrics' not in result and 'series' not in result


def test_zero_exit_still_requires_result_and_preserves_research_rejection():
    assert ws._parse_factor_worker_result('', 0)['status'] == 'failed'
    result = {'status': 'rejected', 'reason': 'IC below threshold'}
    assert ws._parse_factor_worker_result('##WS_RESULT## ' + json.dumps(result), 0) == result


def test_snapshot_keeps_chart_error(tmp_path):
    rec = dict(runId='test-chart-failure', kind='prescreen', status='rejected',
               factor={}, result={'chart_error': 'ValueError: wrong dates'},
               executionMode='test', stdout='', stderr='', exitCode=0,
               startedAt='2022-01-01', finishedAt='2022-01-01')
    runner = object.__new__(ws.ResearchRunner)
    runner._snapshot_report(rec, tmp_path)
    snapshot = json.loads((tmp_path / 'report_snapshot.json').read_text(encoding='utf-8'))
    assert snapshot['chart_error'] == 'ValueError: wrong dates'


def test_invalid_single_security_return_is_not_hidden_by_the_mean(inputs):
    inputs[1].iloc[0, -1] = -2.
    with pytest.raises(ValueError, match='收益标签'):
        chart(inputs)


def test_gap_on_non_rebalance_day_still_aborts(inputs):
    inputs[1].iloc[3, 0] = np.nan
    with pytest.raises(worker.BacktestDataGapError):
        chart(inputs)


def test_terminal_labels_are_not_data_gaps(inputs):
    inputs[1].iloc[-5:] = np.nan
    assert chart(inputs)[0]['nav']


def test_outside_universe_missing_prices_are_excluded(inputs):
    scores, labels, panel = inputs
    mask = scores.notna()
    mask.iloc[:, 0] = False
    panel.loc[:, ('open', '000000')] = np.nan
    labels.iloc[:, 0] = np.nan
    assert chart(inputs, universe_mask=mask)[0]['nav']


def test_data_gap_failure_has_log_artifact_and_no_metrics(inputs, tmp_path, monkeypatch, capsys):
    inputs[1].iloc[3, 0] = np.nan
    reached = []
    def run():
        chart(inputs)
        reached.append('would publish success')
    monkeypatch.setattr(worker, 'main', run)
    monkeypatch.setattr('sys.argv', ['worker', '--workdir', str(tmp_path)])
    code = worker.entrypoint()
    log = capsys.readouterr()
    assert code == 3 and not reached
    assert 'BACKTEST_DATA_GAP' in log.err and '000000' in log.err
    assert '2022-01-06' in log.err
    payload = json.loads((tmp_path/'data_gap_error.json').read_text(encoding='utf-8'))
    assert payload['metrics'] == {} and payload['series'] == {}
    result = ws._parse_factor_worker_result(log.out, code)
    assert result['execution_state'] == 'data_error' and result['status'] == 'failed'
    assert result['data_gap']['field'] == 'forward_return'


def test_success_marker_with_reserved_exit_code_is_still_rejected():
    result = ws._parse_factor_worker_result('##WS_RESULT## {"status":"success"}', 3)
    assert result['error_class'] == 'WORKER_NONZERO_EXIT'


def test_actual_prescreen_entry_stops_before_trial_or_queue(tmp_path, monkeypatch, capsys):
    original = worker._demo_panel
    def broken():
        panel, labels, info = original()
        panel.iloc[100, panel.columns.get_loc(('open', panel['open'].columns[0]))] = np.nan
        return panel, labels, info
    def forbidden(*args, **kwargs):
        pytest.fail('data gap must stop before trial/queue write')
    monkeypatch.setattr(worker, '_demo_panel', broken)
    monkeypatch.setattr(worker, '_record_prescreen_trial', forbidden)
    monkeypatch.setattr(worker, '_append_pending', forbidden)
    monkeypatch.setattr('sys.argv', ['worker', '--mode', 'prescreen', '--factor-id', 'gap_test',
                                    '--expression', 'rank(close)', '--demo', '--workdir', str(tmp_path)])
    assert worker.entrypoint() == 3
    logs = capsys.readouterr()
    assert 'BACKTEST_DATA_GAP' in logs.err
    failure = json.loads((tmp_path/'data_gap_error.json').read_text(encoding='utf-8'))
    assert failure['data_gap']['field'] == 'open'
    assert failure['metrics'] == {} and failure['status'] == 'failed'


def test_research_counts_partial_cells_but_never_changes_members_or_accepts_an_empty_label(inputs):
    from certalpha.backtest_data_guard import require_complete_backtest_inputs as check
    scores, labels, panel = inputs
    labels.iloc[3,0] = np.nan
    panel.iloc[2,0] = np.nan
    membership = scores.notna()
    before = membership.copy()
    counts = {}
    check(panel, labels, hold=5, universe_mask=membership, missing_counts=counts)
    assert counts == {"open": 1, "close": 0, "forward_return": 1}
    pd.testing.assert_frame_equal(membership, before)
    with pytest.raises(worker.BacktestDataGapError, match="forward_return"):
        check(panel, labels * np.nan, hold=5, missing_counts={})
    with pytest.raises(worker.BacktestDataGapError, match="open"):
        check(panel, labels, hold=5)
    with pytest.raises(worker.BacktestDataGapError, match="alignment"):
        check(panel, labels.iloc[1:], hold=5, missing_counts={})
    membership.iloc[1,0] = False
    labels.iloc[2,2] = -2
    with pytest.raises(worker.BacktestDataGapError, match="100%"):
        check(panel, labels, hold=5, universe_mask=membership, missing_counts={})


def test_paper_group_members_do_not_change_when_future_returns_are_missing(inputs, tmp_path):
    from certalpha.pipeline import layer_backtest
    scores, labels, panel = inputs
    labels = scores/100
    all_days, observed_days = [], []
    layer_backtest(scores, labels, exploration_layers=all_days)
    labels.iloc[0, 16:19] = np.nan
    labels.iloc[1, :4] = np.nan
    labels.iloc[-5:] = np.nan
    result = layer_backtest(scores, labels, exploration_layers=observed_days)
    assert [r["members"] for r in observed_days] == [r["members"] for r in all_days]
    assert observed_days[0]["observed"] == [4,4,4,4,1] and observed_days[0]["returns"][-1] == 0.19
    assert observed_days[1]["returns"][0] is None
    check = {"limitations":[]}
    metrics = {}
    series, chart = worker._exploration_chart(tmp_path, labels.iloc[:,9], observed_days, 5, check, metrics)
    assert not series["nav"] and chart["layer_days"] == 39 and result.n_days == 39
    assert metrics["layer_member_observations"] - metrics["layer_observed_returns"] == 7
    assert "不补零" in "".join(check["limitations"])
    assert json.loads((tmp_path/"exploration_layers.json").read_text())["spread"] == "Q1-Q5"
