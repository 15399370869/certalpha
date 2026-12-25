"""Price-only continuation replay: raw traded prices, no dividend or split events.

The accepted 11-04..12-09 replay values holdings on a total-return (adjusted)
series. This module builds an independent account set on raw traded prices so
that a daily extension can be appended without an adjustment-factor jump.
"""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from replay_account_opening_week import C, O, R, ROOT, digest, read, save, runtime, run_portfolio_execution
from replay_account_continuation import parquet_fields, FrozenPanel
from certalpha.forward_market_inputs import price_limits
from certalpha.public_factor_values import PublicFactorEvaluator

O2 = ROOT / 'outputs/account_price_replay_v2'
RESULT = O2 / 'continuous'
RESULT.mkdir(parents=True, exist_ok=True)
PRICE_FIELDS = ('open', 'high', 'low', 'close')


def bars_and_rosters(end):
    signal_days = [d for d in C['sessions'] if '2026-11-03' <= d < end][::C['execution']['rebalance_days']][1:]
    dated_rosters = {d: pd.read_csv(O2 / f'baostock_roster_{d}.csv', dtype=str) for d in signal_days}
    rows = []
    for f in sorted((O2 / 'bars').glob('*.csv')):
        with f.open(encoding='utf8') as fh:
            for row in csv.DictReader(fh):
                if row['code'] != f.stem:
                    raise ValueError(f'wrong instrument {f}')
                rows.append(row)
    df = pd.DataFrame(rows)
    df['code'] = df.code.str[3:]
    piv = lambda k: df.pivot(index='date', columns='code', values=k).apply(pd.to_numeric, errors='raise')
    raw = {k: piv(k) for k in ('open', 'high', 'low', 'close', 'volume', 'amount', 'preclose', 'tradestatus', 'isST')}
    dates = sorted(raw['close'].index)
    if dates != [d for d in C['sessions'] if '2026-11-04' <= d <= end]:
        missing = sorted(set(d for d in C['sessions'] if '2026-11-04' <= d <= end) - set(dates))
        raise ValueError('missing trading session: ' + ','.join(missing))
    return signal_days, dated_rosters, raw, dates


def prep(end):
    for k, h in C['code_sha256'].items():
        if digest(runtime / k) != h:
            raise ValueError('runtime mismatch: ' + k)
    if end not in C['sessions']:
        raise ValueError('replay end outside frozen calendar')
    signal_days, dated_rosters, raw, dates = bars_and_rosters(end)
    scope = lambda d: set(d.loc[d.code.str.startswith(('sh.60', 'sh.68', 'sz.00', 'sz.30')) & ~d.code_name.str.contains('退', na=False), 'code'].str[3:])
    for day in dated_rosters:
        if not scope(dated_rosters[day]) <= set(raw['close'].loc[day].dropna().index):
            raise ValueError('incomplete signal universe ' + day)
    roster = read(R / '2026-11-03/roster.json')
    portfolio_roster = ROOT / f'certalpha_runs/factor_forward_accounts_20261103_v1/campaign_455_forward_from_20261120/daily_sources/{end}/current_roster.json'
    if read(portfolio_roster)['day'] != end:
        raise ValueError('listing source date mismatch')
    listed = {r['code']: r['listed_date'] for r in read(portfolio_roster)['roster']}
    listed.update({r['code']: r['listed_date'] for r in roster})
    valid = raw['close'].notna()
    suspended = raw['tradestatus'].eq(0)
    if (valid & ~(raw['isST'].isin([0, 1]) & raw['tradestatus'].isin([0, 1]))).any().any():
        raise ValueError('unknown BaoStock state')
    eligible = {d: sorted(scope(t) & set(raw['isST'].loc[d][raw['isST'].loc[d].eq(0) & raw['tradestatus'].loc[d].eq(1)].index)) for d, t in dated_rosters.items()}
    save(RESULT / 'eligible.json', eligible)
    codes = sorted(raw['close'].columns)
    idx = pd.to_datetime(dates)
    fields = {}
    for k in PRICE_FIELDS:
        fields[k] = raw[k].reindex(columns=codes).set_axis(idx)
    fields['amount'] = raw['amount'].mask(suspended, 0).reindex(columns=codes).set_axis(idx)
    fields['volume'] = raw['volume'].mask(suspended, 0).reindex(columns=codes).set_axis(idx)
    fields['adjustment_factor'] = pd.DataFrame(1.0, index=idx, columns=codes)
    fields['has_market_row'] = valid.reindex(columns=codes).set_axis(idx)
    fields['is_suspended'] = suspended.reindex(columns=codes).set_axis(idx)
    fields['is_st'] = raw['isST'].eq(1).reindex(columns=codes).set_axis(idx)
    fields['universe_member'] = valid.reindex(columns=codes).set_axis(idx)
    fields['is_listed'] = valid.reindex(columns=codes).set_axis(idx)
    fields['is_delisted'] = pd.DataFrame(False, index=idx, columns=codes)
    for d, ro in dated_rosters.items():
        fields['universe_member'].loc[d] = valid.loc[d] & valid.columns.isin(scope(ro))
    fields['listing_date'] = pd.DataFrame([listed] * len(dates), index=idx)
    up = valid.copy() & False
    down = up.copy()
    known = up.copy()
    cs = pd.read_parquet(ROOT / 'data_csmar/TRD_Dalyr/2026_p_uploaded_20261109.parquet')
    cs = cs[cs.Trddt.isin(dates)].set_index(['Trddt', 'Stkcd'])
    for day in dates:
        for code in valid.columns[valid.loc[day]]:
            if code not in listed:
                continue
            if suspended.at[day, code]:
                known.at[day, code] = True
                continue
            if day <= '2026-11-09' and (day, code) in cs.index:
                z = cs.loc[(day, code)]
                hi, lo = z.LimitUp, z.LimitDown
                if pd.isna(hi) or pd.isna(lo):
                    hi, lo, _ = price_limits(code, day, listed[code], C['sessions'], raw['preclose'].at[day, code])
            else:
                hi, lo, _ = price_limits(code, day, listed[code], C['sessions'], raw['preclose'].at[day, code])
            h = raw['high'].at[day, code]
            l = raw['low'].at[day, code]
            if hi is not None and (h > hi + .011 or l < lo - .011):
                continue
            known.at[day, code] = True
            up.at[day, code] = hi is not None and l == h and abs(h - hi) < .005
            down.at[day, code] = lo is not None and l == h and abs(h - lo) < .005
    fields['limit_status_known'] = known.reindex(columns=codes).set_axis(idx)
    fields['is_one_price_limit_up'] = up.reindex(columns=codes).set_axis(idx)
    fields['is_one_price_limit_down'] = down.reindex(columns=codes).set_axis(idx)
    # Warm history keeps trailing operators continuous: rescale the adjusted
    # 11-03 panel to the raw price level using the 11-04 pre-close.
    warm = {}
    for k, frame in parquet_fields('2026-11-03'):
        if k in PRICE_FIELDS:
            base = frame.iloc[-1].astype(float)
            anchor = raw['preclose'].loc['2026-11-04'].reindex(base.index)
            scale = (anchor / base).replace([np.inf, -np.inf], np.nan).fillna(1.0)
            warm[k] = frame.astype(float).mul(scale, axis=1)
        elif k in ('volume', 'amount'):
            warm[k] = frame.astype(float)
    warm['adjustment_factor'] = pd.DataFrame(1.0, index=pd.to_datetime(warm['close'].index), columns=warm['close'].columns)
    # The engine executes the 11-03 target list on the next panel row, so the
    # panel must start at the 11-03 close carried on the raw price level.
    prior_values = {k: warm[k].iloc[-1].reindex(codes).to_numpy(dtype=float) for k in PRICE_FIELDS}
    n = len(codes)
    prior_values['amount'] = warm['amount'].iloc[-1].reindex(codes).fillna(0.0).to_numpy(dtype=float)
    prior_values['volume'] = warm['volume'].iloc[-1].reindex(codes).fillna(0.0).to_numpy(dtype=float)
    prior_values['adjustment_factor'] = np.ones(n)
    for k in ('has_market_row', 'is_suspended', 'is_st', 'universe_member', 'is_listed', 'is_delisted',
              'limit_status_known', 'is_one_price_limit_up', 'is_one_price_limit_down'):
        prior_values[k] = np.full(n, k in ('has_market_row', 'universe_member', 'is_listed', 'limit_status_known'), dtype=bool)
    prior_values['listing_date'] = fields['listing_date'].iloc[0].reindex(codes).to_numpy(dtype=object)
    prior_frame = pd.DataFrame(prior_values)
    prior_frame.index = pd.Index(codes)
    prior = prior_frame.T
    for k in fields:
        row = prior.loc[[k]].copy()
        row.index = [pd.Timestamp('2026-11-03')]
        fields[k] = pd.concat([row, fields[k]])
    for k in fields:
        fields[k].to_pickle(RESULT / (k + '.pkl'))
    for k in ('open', 'high', 'low', 'close', 'volume', 'amount', 'adjustment_factor'):
        warm[k].to_pickle(RESULT / ('history_' + k + '.pkl'))
    print('prepared', len(codes), len(dates), flush=True)


def scores():
    eligible = read(RESULT / 'eligible.json')
    fields = {}
    for k in ('open', 'high', 'low', 'close', 'volume', 'amount', 'adjustment_factor'):
        a = pd.read_pickle(RESULT / ('history_' + k + '.pkl'))
        b = pd.read_pickle(RESULT / (k + '.pkl'))
        fields[k] = pd.concat([a, b.iloc[1:]]).astype(float)
    fields['vwap'] = fields['amount'] / fields['volume'].replace(0, np.nan) * fields['adjustment_factor']
    evaluator = PublicFactorEvaluator(fields)
    score_dir = RESULT / 'signals'
    score_dir.mkdir(exist_ok=True)
    from certalpha.orchestrator import compile_expression
    from certalpha.spec import FactorSpec
    panel = None
    for n, f in enumerate(C['factors']):
        out = score_dir / (f['id'] + '.json')
        if out.exists():
            continue
        if f['kind'] == 'public':
            v = evaluator.evaluate(f['expression'])
        else:
            if panel is None:
                panel = pd.concat({k: fields[k] for k in fields if k != 'vwap'}, axis=1)
            spec = FactorSpec(factor_id=f['id'], hypothesis='Frozen source factor', economic_rationale='Preserve source manifest hypothesis; no outcome-driven change', expression=f['expression'])
            v = compile_expression(spec, panel)(panel)
        result = {}
        for day, names in eligible.items():
            row = (v.loc[pd.Timestamp(day)].reindex(names) * f['direction']).replace([np.inf, -np.inf], np.nan).dropna()
            top = sorted(row.items(), key=lambda x: (-x[1], x[0]))[:30]
            if len(top) != 30:
                raise ValueError('insufficient signals ' + f['id'] + ' ' + day)
            result[day] = [str(code) for code, _ in top]
        save(out, result)
        if n % 25 == 0:
            print('signals', n, flush=True)


def execute(start, stop, end):
    dest = RESULT / 'journals'
    dest.mkdir(exist_ok=True)
    days = [d for d in C['sessions'] if '2026-11-04' <= d <= end]
    fields = {p.stem: pd.read_pickle(p) for p in RESULT.glob('*.pkl') if not p.name.startswith('history_')}
    hist = {k: pd.read_pickle(RESULT / ('history_' + k + '.pkl')).iloc[:-1].tail(21) for k in ('close', 'adjustment_factor', 'amount', 'volume')}
    errs = {}
    for n, f in enumerate(C['factors'][start:stop], start):
        ident = f['id']
        out = dest / (ident + '.json')
        if out.exists():
            try:
                if read(out)['journal'].get('dates') == days and read(out)['journal'].get('complete'):
                    continue
            except Exception:
                pass
        try:
            initial = read(R / 'historical_ledger' / (ident + '.json'))['journal']
            targets = read(RESULT / 'signals' / (ident + '.json'))
            targets['2026-11-03'] = [t['instrument'] for t in sorted(initial['days'][0]['targets'], key=lambda t: t['rank'])]
            codes = sorted(set(c for t in targets.values() for c in t))
            p = pd.concat({k: v.reindex(columns=codes) for k, v in fields.items()}, axis=1)
            p = FrozenPanel(p)
            p.attrs['universe_coverage'] = dict(membership_complete=True, scope='raw price replay; execution targets with carry')
            h = pd.concat({k: v.reindex(columns=codes) for k, v in hist.items()}, axis=1)
            sc = pd.DataFrame(np.nan, index=p.index, columns=codes)
            for day, ts in targets.items():
                for i, c in enumerate(ts):
                    sc.at[pd.Timestamp(day), c] = 30 - i
            res = run_portfolio_execution(sc, p, corporate_actions=[], history_panel=h,
                                          protocol_ref=C['protocol_ref'], protocol_registry_path=str(R / 'historical_contract/registry.json'), **C['execution'])
            j = res['trade_journal']
            assert j['complete'] and len(j['daily']) == len(p) - 1, 'incomplete daily ledger'
            save(out, dict(account=ident, scope='price_only_replay', formal_forward_evidence=False, journal=j,
                           summary=res['summary'], cost_detail=res['cost_detail'], portfolio=res['portfolio'], factor_ic=res['factor_ic']))
        except Exception as e:
            errs[ident] = f'{type(e).__name__}: {e}'
        if n % 30 == 0:
            print('account', n, 'errors', len(errs), list(errs.values())[-1:], flush=True)
    save(dest / f'errors_{start}_{stop}.json', errs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('prep', 'scores', 'execute'))
    parser.add_argument('--end', default='2026-12-15')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--stop', type=int, default=455)
    a = parser.parse_args()
    if a.stage == 'execute':
        execute(a.start, a.stop, a.end)
    elif a.stage == 'scores':
        scores()
    else:
        prep(a.end)
