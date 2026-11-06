import pytest

from scripts.simulation_dashboard.disclosures import collect, read_records, original_url


def row(stock='000001', ident='101', title='关于股东减持计划及风险提示的公告'):
    return dict(secCode=stock, secName='测试股票', announcementId=ident,
                announcementTitle=title, adjunctUrl='finalpage/2026-11-05/' + ident + '.PDF')


class Session:
    def __init__(self, bodies):
        self.bodies = iter(bodies)

    def post(self, *args, **kwargs):
        body = next(self.bodies)
        if isinstance(body, Exception):
            raise body
        class Response:
            def raise_for_status(self):
                pass
            def json(self):
                return body
        return Response()


def page(rows, total, more=False):
    return dict(announcements=rows, totalAnnouncement=total, hasMore=more)


def test_incremental_dedup_keeps_original_observation_time(tmp_path):
    first = collect(tmp_path, '2026-11-05', session=Session([page([row()], 1)]))
    before = read_records(tmp_path)[0]
    second = collect(tmp_path, '2026-11-05', session=Session([page([row(), row('920001', '102', '增持股份公告')], 2)]))
    after = read_records(tmp_path)
    assert first['status'] == second['status'] == 'COMPLETED'
    assert first['new_records'] == second['new_records'] == 1
    assert second['captured'] == len(after) == 2
    assert after[0]['first_seen'] == before['first_seen']
    assert after[0]['categories'] == ['减持', '风险提示']
    assert len(first['raw_files']) == 1


def test_failed_pagination_preserves_prior_records_without_claiming_completion(tmp_path):
    collect(tmp_path, '2026-11-05', session=Session([page([row()], 1)]))
    result = collect(tmp_path, '2026-11-05', session=Session([
        page([row('600001', '200', '收购资产公告')], 2, True), RuntimeError('network interrupted')]))
    assert result['status'] == 'FAILED'
    assert result['new_records'] == 0
    assert len(read_records(tmp_path)) == 1


@pytest.mark.parametrize('bodies', [
    [page([row()], 2)],
    [page([row()], 2, True), page([row('600001', '102')], 3)],
    [page([row()], 2, True), page([row()], 2)],
])
def test_mismatched_source_count_or_drift_does_not_report_complete(tmp_path, bodies):
    result = collect(tmp_path, '2026-11-05', session=Session(bodies))
    assert result['status'] == 'FAILED'
    assert not read_records(tmp_path)


def test_seven_types_and_non_a_shares_filter(tmp_path):
    titles = ['2026年第三季度报告', '重大资产重组进展', '减持计划', '增持计划',
              '权益分派实施公告', '终止上市公告', '风险警示公告']
    rows = [row('600001', str(i + 1), title) for i, title in enumerate(titles)]
    rows += [row('900001', '100'), row('159001', '101'), row('600001', '102', '日常关联交易')]
    result = collect(tmp_path, '2026-11-05', session=Session([page(rows, len(rows))]))
    assert result['status'] == 'COMPLETED'
    assert result['captured'] == 7
    assert len(result['category_counts']) == 7


def test_document_links_cannot_redirect_to_other_hosts():
    with pytest.raises(ValueError):
        original_url('https://example.com/fake.pdf')


def test_two_checkpoints_cover_overnight_and_friday_next_morning():
    from datetime import datetime
    from scripts.decision_reports_daily import scheduled_days
    sessions = ['2026-11-05', '2026-11-06', '2026-11-09']
    def days(stamp):
        return scheduled_days(datetime.fromisoformat(stamp), sessions)
    assert days('2026-11-05T15:40:00+08:00') == ['2026-11-05']
    assert days('2026-11-06T08:40:00+08:00') == ['2026-11-05', '2026-11-06']
    assert days('2026-11-07T08:40:00+08:00') == ['2026-11-06', '2026-11-07']
    assert days('2026-11-07T15:40:00+08:00') == []
    assert days('2026-11-08T08:40:00+08:00') == []
    assert days('2026-11-09T15:40:00+08:00') == ['2026-11-09']
