"""Build source-separated retrospective D2 panels and descriptive factor metrics."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from certalpha.d2_input_assembly import assemble, history_requirement, FIELDS
from certalpha.d2_csmar_contract import training_fields
from certalpha.d2_factor_roster import validate as validate_roster
from certalpha.d2_factor_learning import metrics, research_returns
from certalpha.public_factor_catalog import file_sha, json_sha
from certalpha.hithink_increment import envelope


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def labels(close, opening, eligible, horizon=5):
    # Missing intervening observations cannot create an apparently mature label.
    complete = eligible.rolling(horizon+1, min_periods=horizon+1).sum().shift(-horizon).eq(horizon+1)
    y = (close.shift(-horizon)/close-1).where(complete)
    ret = (opening.shift(-2)/opening.shift(-1)-1).where(eligible.shift(-1).eq(True)&eligible.shift(-2).eq(True))
    return y, ret


def summarize(scores, y, returns, protocol):
    result, _, book = metrics(scores, y, returns, top_k=protocol['top_k'], cost_bps=protocol['cost_bps'])
    empty = int((np.isfinite(scores).sum(axis=1) == 0).sum())
    result['empty_signal_days'] = empty
    if empty or result['valid_ic_days'] < protocol['minimum_ic_days']:
        result['diagnostic_net_return'] = result['diagnostic_net_sharpe'] = None
    result['return_status'] = ('BLOCKED_DATA_GAP' if book['missing_return_days'] or empty else
                               'INSUFFICIENT_SAMPLE' if result['valid_ic_days'] < protocol['minimum_ic_days'] else 'DESCRIPTIVE_ONLY')
    return result


def run(args):
    runner_sha = file_sha(__file__)
    manifest = read(args.inputs/'manifest.json')
    if file_sha(args.inputs/'panels.npz') != manifest['panel_sha256']: raise ValueError('original input hash mismatch')
    with np.load(args.inputs/'panels.npz', allow_pickle=False) as old: stocks = old['stocks'].tolist()
    protocol = read(args.protocol)
    if protocol['minimum_ic_stocks'] != 20 or protocol['horizon'] != 5: raise ValueError('unimplemented protocol threshold')
    ids = manifest['feature_contract']['feature_ids']
    roster = read(args.roster)
    active = validate_roster(roster, ids, file_sha(args.inputs/'manifest.json'))
    sources = {}
    if args.source == 'csmar':
        calendar_path = args.root/'certalpha_runs/d2_external_20261103/capture_v2/calendar.json'
        env = read(calendar_path); payload = env['payload']
        if json_sha(payload) != env['sha256'] or payload['error_code'] != '0': raise ValueError('calendar invalid')
        all_days = [r[0] for r in payload['rows'] if r[1] == '1']
        files = sorted(p for p in (args.root/'data_csmar/TRD_Dalyr').glob('*.parquet') if p.name[:4].isdigit() and int(p.name[:4]) >= 2022)
        cols = ['Stkcd','Trddt','Opnprc','Hiprc','Loprc','Clsprc','Adjprcwd','Dnshrtrd','Dnvaltrd','Markettype']
        rows = pd.concat([pd.read_parquet(p, columns=cols, filters=[('Stkcd','in',stocks)]) for p in files], ignore_index=True)
        end = str(pd.to_datetime(rows.Trddt).max().date())
        dates = pd.DatetimeIndex([d for d in all_days if '2022-01-01' <= d <= end])
        raw, eligible, _, _ = training_fields(rows, dates, stocks)
        sources = {str(p.relative_to(args.root)):file_sha(p) for p in [calendar_path,*files]}
        source_scope = 'CSMAR official adjusted prices and raw volume; current-vintage historical diagnostic'
    else:
        receipt = read(args.capture/'receipt.json'); request = read(args.capture/'request.json')
        if request['codes'] != stocks: raise ValueError('latest capture roster mismatch')
        for name, digest in receipt['files_sha256'].items():
            if file_sha(args.capture/name) != digest: raise ValueError('capture changed: '+name)
        index = envelope(read(args.capture/'index_calendar.json'))
        dates = pd.DatetimeIndex(sorted(pd.to_datetime([r['date_ms'] for r in index['data']['item']],unit='ms',utc=True).tz_convert('Asia/Shanghai').tz_localize(None).normalize()))
        if dates.has_duplicates or str(dates[-1].date()) != request['end']: raise ValueError('latest calendar incomplete')
        raw = {f:pd.DataFrame(np.nan,index=dates,columns=stocks) for f in FIELDS}
        for code in stocks:
            folder = args.capture/code
            if not (folder/'raw.parquet').exists() or not (folder/'backward.json').exists(): continue
            bars = pd.read_parquet(folder/'raw.parquet').set_index('date')
            body = envelope(read(folder/'backward.json')['response'])
            if body['data'].get('thscode','').split('.')[0] != code or body['data'].get('adjust') != 'backward': raise ValueError('adjusted identity mismatch')
            adj = pd.DataFrame(body['data']['item'])
            if adj.empty: continue
            adj['date'] = pd.to_datetime(adj.date_ms,unit='ms',utc=True).dt.tz_convert('Asia/Shanghai').dt.tz_localize(None).dt.normalize()
            if adj.date.duplicated().any() or not adj.date.isin(dates).all(): raise ValueError('adjusted date mismatch')
            adj = adj.set_index('date')
            for f in ('open','high','low','close'): raw[f].loc[adj.index,code] = pd.to_numeric(adj[f+'_price'],errors='raise')
            bars.index = pd.to_datetime(bars.index)
            if not bars.index.isin(dates).all(): raise ValueError('raw off-calendar date')
            for f in ('volume','amount'): raw[f].loc[bars.index,code] = bars[f]
        eligible = np.isfinite(raw['close']) & raw['close'].gt(0)
        sources = {'capture_receipt':file_sha(args.capture/'receipt.json'),'index_calendar':file_sha(args.capture/'index_calendar.json')}
        source_scope = 'Hithink backward-adjusted OHLC with unadjusted shares/CNY; no CSMAR splice; quote availability mask only'
    history = history_requirement(manifest)
    if not dates.is_monotonic_increasing or dates.has_duplicates: raise ValueError('invalid source calendar')
    for f in FIELDS:
        a=raw[f].to_numpy(float)
        if np.isinf(a).any() or ((a<0)&np.isfinite(a)).any(): raise ValueError('invalid raw field: '+f)
    finite_prices = np.isfinite(raw['open'])&np.isfinite(raw['high'])&np.isfinite(raw['low'])&np.isfinite(raw['close'])
    inverted = finite_prices&((raw['low']>raw['open']+1e-7)|(raw['low']>raw['close']+1e-7)|
                             (raw['high']+1e-7<raw['open'])|(raw['high']+1e-7<raw['close']))
    if inverted.any().any(): raise ValueError('inverted adjusted OHLC')
    decision_dates = dates[history['warmup_sessions']:]
    if decision_dates.empty: raise ValueError('insufficient warmup')
    args.out.mkdir(parents=True,exist_ok=False)
    write(args.out/'00_protocol.json',protocol)
    write(args.out/'factor_roster.json',roster)
    pack = assemble(raw,eligible,manifest,decision_dates,stocks,lambda j,n:print(f'features {j}/{n}',flush=True))
    cut=decision_dates[len(decision_dates)//2]
    prefix=assemble({k:v.loc[:cut] for k,v in raw.items()},eligible.loc[:cut],manifest,
                    decision_dates[decision_dates<=cut],stocks)
    np.testing.assert_allclose(prefix['x'],pack['x'][:len(prefix['x'])],atol=1e-6,rtol=1e-6,equal_nan=True)
    y, returns = labels(raw['close'],raw['open'],eligible,protocol['horizon'])
    pack['y'] = y.loc[decision_dates].to_numpy(np.float32)
    pack['returns'] = returns.loc[decision_dates].to_numpy(np.float32)
    np.savez_compressed(args.out/'panels.npz',**pack)
    start = args.start or protocol['evaluation_start']; end = args.end or protocol['evaluation_end']
    requested_end = end
    end = min(end, str(pack['dates'][-protocol['horizon']-1]))
    mask = (pack['dates'] >= start)&(pack['dates'] <= end)
    if not mask.any(): raise ValueError('empty evaluation interval')
    factors = []
    for j,name in enumerate(ids):
        score = np.where(pack['eligible'][mask],pack['x'][mask,:,j],np.nan)
        m = summarize(score,pack['y'][mask],pack['returns'][mask],protocol)
        factors.append(dict(factor_id=name,active=name in active,coverage=float(np.isfinite(score).mean()),metrics=m,
                            latest_finite_stocks=int(np.isfinite(pack['x'][-1,:,j]).sum())))
    frozen = read(args.root/'certalpha_runs/d2_research_v2/development_20261103_v2/report.json')
    weights = {k:v for k,v in frozen['latest']['weights'].items() if k in active}
    w = np.array([weights.get(k,0.) for k in ids]); total = float(w.sum())
    # Require all positive-weight components; missing factors do not become zero scores.
    score = pack['x'][:,:,w>0] @ w[w>0] if total else np.full(pack['eligible'].shape,np.nan)
    score = np.where(pack['eligible'],score,np.nan)
    model = dict(kind='FROZEN_D2_FACTOR_WEIGHTS',weights=weights,source_decision=frozen['latest']['day'],
                 source_report_sha256=file_sha(args.root/'certalpha_runs/d2_research_v2/development_20261103_v2/report.json'),
                 metrics=summarize(score[mask],pack['y'][mask],pack['returns'][mask],protocol),
                 latest_scores={c:float(v) for c,v in zip(stocks,score[-1]) if np.isfinite(v)},
                 weighting='frozen factor scores; Top20 stock diagnostic, no new weight optimization')
    book=research_returns(score[mask],pack['returns'][mask],top_k=protocol['top_k'],cost_bps=protocol['cost_bps'])
    gaps=np.argwhere((book['weights']>0)&~np.isfinite(pack['returns'][mask]))
    pd.DataFrame([dict(signal_date=str(pack['dates'][mask][i]),stock=stocks[j],target_weight=float(book['weights'][i,j]),
                       reason='missing t+1 or t+2 adjusted open; suspension/delisting resolution required') for i,j in gaps],
                 columns=['signal_date','stock','target_weight','reason']).to_csv(args.out/'frozen_d2_return_gaps.csv',index=False)
    pd.DataFrame(dict(stock=stocks,latest_quote_available=pack['eligible'][-1],
                      latest_finite_factors=np.isfinite(pack['x'][-1]).sum(axis=1))).to_csv(args.out/'latest_stock_coverage.csv',index=False)
    report = dict(schema='d2-factor-indicators/v1',status='COMPLETED_RETROSPECTIVE_DIAGNOSTIC',
        scope=dict(start=start,end=end,requested_end=requested_end,stock_count=len(stocks),stocks=stocks,factor_count=len(ids),active_factor_count=len(active),
                   source=source_scope,latest_input=str(pack['dates'][-1]),cost_bps=protocol['cost_bps'],
                   protocol_sha256=json_sha(protocol),input_manifest_sha256=file_sha(args.inputs/'manifest.json'),
                   factor_roster_sha256=file_sha(args.roster),source_hashes=sources,runner_sha256=file_sha(__file__)),
        validation=dict(warmup_sessions=history['warmup_sessions'],decision_sessions=len(decision_dates),evaluation_sessions=int(mask.sum()),
                        latest_observed_stocks=int(pack['eligible'][-1].sum()),
                        stocks_without_observations=[c for c in stocks if not eligible[c].any()],
                        historical_publication_authenticated=False,production_gate='BLOCKED',feature_prefix_reproduced=True,
                        evaluation_stocks_with_quotes=int(pack['eligible'][mask].any(axis=0).sum()),
                        numerical_scope='source-specific retrospective diagnostic; no independent forward evidence'),
        factors=factors,frozen_d2=model,production_use_allowed=False,independent_evaluation=False,
        panel_sha256=file_sha(args.out/'panels.npz'))
    write(args.out/'report.json',report)
    pd.json_normalize(factors,sep='.').to_csv(args.out/'factor_metrics.csv',index=False,encoding='utf-8-sig')
    write(args.out/'manifest.json',dict(schema='d2-indicator-inputs/v1',scope=report['scope'],status='READY_RETROSPECTIVE_DIAGNOSTIC',
                                      feature_contract=manifest['feature_contract'],panel_sha256=report['panel_sha256'],
                                      report_sha256=file_sha(args.out/'report.json')))
    if file_sha(__file__) != runner_sha: raise ValueError('runner changed during computation')
    print(json.dumps({'status':report['status'],'sessions':int(mask.sum()),'latest':str(pack['dates'][-1]),'factors':len(factors)}),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--roster',type=Path,required=True);p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--source',choices=['csmar','hithink'],required=True);p.add_argument('--capture',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--start');p.add_argument('--end')
    run(p.parse_args())
