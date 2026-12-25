import hashlib
from pathlib import Path

import pandas as pd
import pytest

from certalpha.csmar_settlement import (
    load_csmar_settlement_package, normalize_dividends, require_settlement_rows,
)
from certalpha.strict_execution_inputs import SettlementBook


DICTIONARY = Path(__file__).resolve().parents[1] / 'data/shufe_raw/_dicts/CD_Dividend.txt'


@pytest.fixture
def source(tmp_path):
    path = tmp_path / 'source.json'
    path.write_text('immutable test source', encoding='utf8')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    row = {'Stkcd': '600036', 'Finyear': 2021, 'Disye': 2, 'Rank': 1, 'Schedu': 3,
           'Ddadt': '2022-06-01', 'Regdt': '2022-06-02', 'Exdistdt': '2022-06-06',
           'Divdt': '2022-06-07', 'Paydt': '2022-06-09', 'Perspt': '0.2',
           'Pertran': '0.3', 'Btperdiv': '0.02', 'Atperdiv': '0.015',
           'source_ref': str(path) + '#row=0', 'source_sha256': digest}
    return row, {str(path): digest}


def build(source, rows=None, basis='supplier_reported_net'):
    row, files = source
    return normalize_dividends([row] if rows is None else rows, dictionary_path=DICTIONARY,
                              cash_basis=basis, source_files=files)


def test_dictionary_dates_and_record_date_entitlements(source):
    package = build(source)
    rows = require_settlement_rows(package)
    assert rows[0]['pay_date'] == '2022-06-07'  # Divdt, NOT Paydt
    assert rows[0]['share_available_date'] == '2022-06-09'
    assert (rows[0]['split_numerator'], rows[0]['split_denominator']) == (3, 2)
    book = SettlementBook(rows, '2022-06-01')
    book.after_close('2022-06-02', {'600036': 100})
    actions, saleable = book.before_open('2022-06-06', {'600036': 100})
    assert book.receivable_cents == 150
    assert actions[0].share_credit_qty == 50 and saleable['600036'] == 100
    assert not book.before_open('2022-06-07', {'600036': 150})[0]
    assert book.before_open('2022-06-08', {'600036': 150})[0][0].cash_amount_cents == 150
    assert book.before_open('2022-06-09', {'600036': 150})[1]['600036'] == 150


@pytest.mark.parametrize('field', ['Perspt', 'Pertran', 'Atperdiv', 'Ddadt', 'Regdt', 'Divdt', 'Paydt'])
def test_missing_is_not_zero_or_a_guessed_date(source, field):
    source[0][field] = None
    package = build(source)
    assert package['accepted_rows'] == 0
    assert 'missing_or_invalid:' + field in package['reason_counts']
    with pytest.raises(ValueError, match='unresolved'):
        require_settlement_rows(package)


def test_explicit_zero_does_not_require_inapplicable_dates(source):
    source[0].update(Perspt=0, Pertran=0, Atperdiv=0, Divdt=None, Paydt=None)
    assert len(require_settlement_rows(build(source))) == 1


def test_cash_basis_has_no_implicit_fallback(source):
    source[0]['Atperdiv'] = None
    assert build(source)['rejected_rows'] == 1
    gross = build(source, basis='supplier_reported_gross')
    assert gross['rows'][0]['cash_dividend_per_share'] == '0.02'
    assert gross['investor_tax_model_certified'] is False


def test_duplicates_block_all_events_and_do_not_sum(source):
    package = build(source, [source[0], dict(source[0], Atperdiv='0.04', Finyear=2021.0, Rank='1.0')])
    assert package['accepted_rows'] == 0 and package['rejected_rows'] == 2
    assert package['reason_counts']['duplicate_event_identity'] == 2


@pytest.mark.parametrize('field,value', [('Ddadt', '2022-06-02'), ('Regdt', '2022-06-00'),
                                       ('Divdt', '2022-06-01'), ('Paydt', '2022-06-01')])
def test_invalid_temporal_semantics_rejected(source, field, value):
    source[0][field] = value
    assert build(source)['rejected_rows'] == 1


def test_package_and_original_file_tampering_rejected(source):
    package = build(source)
    package['rows'][0]['pay_date'] = '2022-06-06'
    with pytest.raises(ValueError, match='modified'):
        require_settlement_rows(package)
    package = build(source)
    Path(next(iter(source[1]))).write_text('changed', encoding='utf8')
    with pytest.raises(ValueError, match='source changed'):
        require_settlement_rows(package)


def test_old_proposal_partition_and_unknown_ex_date_retained(tmp_path, source):
    root = tmp_path
    dic = root / 'data/shufe_raw/_dicts/CD_Dividend.txt'
    dic.parent.mkdir(parents=True)
    dic.write_bytes(DICTIONARY.read_bytes())
    folder = root / 'data_csmar/CD_Dividend'
    folder.mkdir(parents=True)
    row = {k: v for k, v in source[0].items() if not k.startswith('source_')}
    pd.DataFrame([row, dict(row, Stkcd='600000', Exdistdt=None)]).to_parquet(folder / '2018_p000.parquet')
    kwargs = dict(root=root, data_dir=root/'data_csmar', codes=['600036','600000'],
                  start='2022-06-01', end='2022-06-30', cash_basis='supplier_reported_net')
    package = load_csmar_settlement_package(**kwargs)
    assert package['source_rows'] == 2 and package['accepted_rows'] == 1
    assert package['rejected_rows'] == 1
    with pytest.raises(ValueError, match='forward interval'):
        load_csmar_settlement_package(**{**kwargs, 'end': '2026-10-27'})
