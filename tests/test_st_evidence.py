import pandas as pd
import pytest
from certalpha.st_evidence import reconcile_st


def run(names=(), flags=(), days=('2022-01-19', '2022-01-20')):
    p = pd.DataFrame(names, columns=['TradingDate', 'Symbol', 'ShortName'])
    s = pd.DataFrame(flags, columns=['Suspdate', 'Stkcd', 'ST'])
    return reconcile_st(p, s, pd.to_datetime(list(days)), ['600030'])


def test_same_day_only_no_forward_fill():
    out = run(flags=[('2022-01-19', '600030', 'N')])
    assert out['is_st'].iloc[0, 0] == False
    assert out['is_star_st'].iloc[0, 0] == False
    assert pd.isna(out['is_st'].iloc[1, 0])


def test_general_st_does_not_infer_star():
    out = run(flags=[('2022-01-19', '600030', 'Y')])
    assert out['is_st'].iloc[0, 0] == True
    assert pd.isna(out['is_star_st'].iloc[0, 0])


@pytest.mark.parametrize('flag', ['?', '', None, '0', 'UNKNOWN'])
def test_unknown_enum_is_missing(flag):
    assert pd.isna(run(flags=[('2022-01-19', '600030', flag)])['is_st'].iloc[0, 0])


def test_conflicting_evidence_fails():
    with pytest.raises(ValueError, match='conflicting'):
        run([('2022-01-19', '600030', '*ST示例')], [('2022-01-19', '600030', 'N')])
    with pytest.raises(ValueError, match='conflicting'):
        run(flags=[('2022-01-19', '600030', 'N'), ('2022-01-19', '600030', 'Y')])


def test_prefix_and_future_perturbation():
    f = [('2022-01-19', '600030', 'N'), ('2022-01-20', '600030', 'Y')]
    full = run(flags=f)
    short = run(flags=f, days=('2022-01-19',))
    changed = run(flags=[f[0], ('2022-01-20', '600030', 'N')])
    for field in full:
        pd.testing.assert_frame_equal(full[field].iloc[:1], short[field])
        pd.testing.assert_frame_equal(full[field].iloc[:1], changed[field].iloc[:1])


def test_delisting_is_not_normal_or_guessed_star_st():
    out=run([('2022-01-19','600030','示例退')],[('2022-01-19','600030','Y')])
    assert pd.isna(out['is_st'].iloc[0,0])
    assert pd.isna(out['is_star_st'].iloc[0,0])
    assert out['is_delisting_period'].iloc[0,0]
    assert out['is_risk_warning'].iloc[0,0]


def test_exchange_ruling_exact_day_and_source():
    p=pd.DataFrame([['2019-01-08','601975','ST 长油']],columns=['TradingDate','Symbol','ShortName'])
    s=pd.DataFrame([['2019-01-08','601975','N']],columns=['Suspdate','Stkcd','ST'])
    out=reconcile_st(p,s,pd.to_datetime(['2019-01-08']),['601975'])
    assert out['is_st'].iloc[0,0]
    p.loc[0,'ShortName']='长油'
    with pytest.raises(ValueError,match='source values changed'):
        reconcile_st(p,s,pd.to_datetime(['2019-01-08']),['601975'])


def test_bad_ruling_source_digest_fails():
    from certalpha.state_rulings import load_rulings, verify_ruling
    r=dict(load_rulings()[('2019-01-08','601975')]);r['source_sha256']='0'*64
    with pytest.raises(ValueError,match='binding failed'):
        verify_ruling(r,'ST 长油','N')


def test_batched_normalization_duplicate_rows_and_unsorted_axes():
    p = pd.DataFrame([
        ['2021-08-02','2.SZ', ' *st核对 '], ['2021-08-02','000002', '*ST核对'],
        ['2021-08-03','1', '普通'], ['2021-08-03','000002', '  '],
        ['2021-08-09','000001','未来退'], ['2021-08-03','000003', '其他'],
    ], columns=['TradingDate','Symbol','ShortName'], index=[0,0,1,1,3,3])
    s = pd.DataFrame([['2021-08-02','000002','Y'], ['2021-08-03','000002','?']],
                     columns=['Suspdate','Stkcd','ST'])
    dates = pd.to_datetime(['2021-08-03','2021-08-02'])
    codes = ['000002','000001']
    result = reconcile_st(p, s, dates, codes)
    for field, last in [('is_st',True),('is_star_st',True),('is_delisting_period',False),
                        ('is_risk_warning',True)]:
        expected = pd.DataFrame([[None, False],[last,None]], index=dates, columns=codes, dtype='boolean')
        pd.testing.assert_frame_equal(result[field], expected)
