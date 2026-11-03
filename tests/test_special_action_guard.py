from pathlib import Path
import pytest
from certalpha.special_action_guard import SPECIAL_EVENTS, special_action_reason
from certalpha.csmar_settlement import normalize_dividends


@pytest.mark.parametrize('key', list(SPECIAL_EVENTS))
def test_even_completed_dates_cannot_turn_special_event_into_pro_rata(key):
    row = dict(zip(('Stkcd', 'Finyear', 'Disye', 'Rank'), key))
    row.update(Schedu=3, Ddadt='2016-01-01', Regdt='2016-01-04', Exdistdt='2016-01-05',
               Paydt='2016-01-06', Perspt=0, Pertran=.25, Atperdiv=0,
               source_ref='test#row=0', source_sha256='a'*64)
    result = normalize_dividends([row], dictionary_path=Path(__file__).resolve().parents[1]/'data/shufe_raw/_dicts/CD_Dividend.txt',
        cash_basis='supplier_reported_net', source_files={'test': 'a'*64})
    assert result['accepted_rows'] == 0
    assert any(r.startswith('nonstandard_action:') for r in result['reason_counts'])


def test_new_explicit_non_pro_rata_text_quarantined():
    assert special_action_reason(('600000', '2020', '2', '1'), {'Trfojb': '转增股份不向股东分配'})
    assert special_action_reason(('000155', '2015', '2', '1'), {'Annocont': '每10股转增2股'}) is None


def test_diagnostic_adapter_cannot_bypass_special_event_guard():
    import pandas as pd
    from certalpha.corporate_action_quality import prepare_diagnostic_events
    row = dict(code='000155', Finyear=2016, Disye=3, Rank=1, ex_date='2016-12-14',
        Perspt=0, Pertran=1.702128, Atperdiv=0, Btperdiv=0)
    with pytest.raises(ValueError, match='dedicated settlement'):
        prepare_diagnostic_events(pd.DataFrame([row]))


def test_old_hashed_package_rechecked_at_consumption():
    from certalpha.csmar_settlement import require_settlement_rows
    from certalpha.evaluation_protocol import content_hash
    package = {'schema': 'certalpha.csmar-strict-settlement/v1', 'status': 'MAPPED_FOR_SCENARIO',
        'rejected': [], 'rejected_rows': 0, 'source_rows': 1,
        'rows': [{'event_key': ['000155', '2016', '3', '1'], 'source_fields': {}}]}
    package['sha256'] = content_hash(package)
    with pytest.raises(ValueError, match='nonstandard action in settlement package'):
        require_settlement_rows(package)
