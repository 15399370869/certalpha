"""Separate daily simulated forward design and actual-time input receipts.

Capture uses the process clock; historical arrivals are never inferred from
file mtimes. A design without a qualified roster is not an active experiment.
"""
from datetime import datetime,timezone,timedelta
import hashlib,json,os
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from .evaluation_protocol import content_hash

BASELINE={'id':'baseline_reversal_5','kind':'reversal','window':5,
          'hypothesis':'short-term price pressure may reverse; comparator quality does not imply positive returns'}
CANDIDATES=[{'id':f'{kind}_{window}','kind':kind,'window':window,
    'hypothesis':hypothesis} for kind,windows,hypothesis in [
    ('reversal',(10,20,60),'temporary price pressure may reverse'),
    ('momentum',(20,60),'medium-horizon information diffusion may persist'),
    ('low_volatility',(20,60),'lower realised risk may improve long-only capital preservation'),
    ('volume_reversal',(20,),'unusual volume may identify temporary price pressure')]
    for window in windows]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_new(path,body):
    body={**body,'sha256':content_hash(body)}
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:
        json.dump(body,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    return body


def verified(path):
    r=json.loads(Path(path).read_text(encoding='utf8'))
    if r.get('sha256')!=content_hash({k:v for k,v in r.items() if k!='sha256'}):raise ValueError('artifact modified')
    return r


def scores(panel,spec):
    close=panel['close'].astype(float);volume=panel['volume'].astype(float)
    w=spec['window'];kind=spec['kind'];ret=close.pct_change(w,fill_method=None)
    if kind=='reversal':value=-ret
    elif kind=='momentum':value=ret
    elif kind=='low_volatility':value=-close.pct_change(fill_method=None).rolling(w,min_periods=w).std()
    elif kind=='volume_reversal':value=-ret*volume.div(volume.rolling(w,min_periods=w).mean())
    else:raise ValueError('unregistered factor kind')
    return value.where(panel['universe_member'].eq(True)).replace([np.inf,-np.inf],np.nan)


def design():
    return {'schema':'certalpha.daily-sim-design/v1',
      'target':'daily cost-and-friction simulated forward; not brokerage account replication',
      'baseline':BASELINE,'search_roster':CANDIDATES,
      'facts':['CSMAR raw daily quotes, price limits, exchange reference price',
               'source-bound point-in-time membership and implemented corporate actions'],
      'assumptions':{'capital_cny':1000000.,'top_n':30,'rebalance_days':5,'participation_rate':.01,
        'primary_stress':{'extra_ticks':1,'capacity_fraction':.1,'max_buy_gap':.03},
        'secondary_stress':{'extra_ticks':2,'capacity_fraction':.1,'max_buy_gap':.03},
        'cash_dividends':'gross cash per original share; dated receivable/payment/share release',
        'utility_tax_scope':'after trading costs, before investor-specific dividend tax; no tax-exempt-investor assertion',
        'capacity':'prior-close ADV20 times 10%; no observed auction fill claim'},
      'missing_corporate_action':'whole paired evaluation insufficient; never zero-fill or remove events/stocks using future evidence',
      'development_screen':{'start':'2022-02-01','end':'2023-08-31','mean_rankic_min':.01,
        'mean_valid_coverage_min':.8,'max_execution_shortlist':3,
        'selection':'top positive direction-fixed mean RankIC, candidate-id tie-break; then both cost scenarios',
        'execution_all_required':['candidate net compounded return > 0','candidate minus baseline > 0 in both scenarios'],
        'claim':'development selection only; no independent significance'},
      'forward':{'signal_sessions':126,'label_horizon_sessions':5,
        'label':'adjusted_close(t+5)/adjusted_open(t+1)-1',
        'window':'first 126 verified market sessions; missing signals stay missing, never replace dates',
        'required_inputs':['same-day saved signals','actual-time input/label dependency receipts','complete dated company actions','verified session calendar'],
        'acceptance':'all shortlisted candidates tested once; net return > 0 and delta U > 0 in primary and secondary scenarios',
        'statistics':'descriptive registered-window acceptance; no population significance claim',
        'failure':'negative result or insufficient evidence is retained; no retuning, direction flips or roster replacement'},
      'broker_replication':'separate optional evidence track; actual brokerage tax/fill receipts not required for simulated target'}


def register_roster(directory,design_path,screen_path):
    d=verified(design_path);s=verified(screen_path)
    if s['design_sha256']!=d['sha256']:raise ValueError('screen/design mismatch')
    if not s['selected_ids']:raise ValueError('no candidate passed frozen development screen; cannot register empty forward roster')
    if any(not s['results'][key]['passed'] for key in s['selected_ids']):raise ValueError('unqualified candidate')
    now=datetime.now(timezone.utc);tomorrow=(now.astimezone(ZoneInfo('Asia/Shanghai')).date()+timedelta(days=1)).isoformat()
    root=Path(__file__).resolve().parents[1]
    files={str(p.relative_to(root)):sha(p) for p in sorted((root/'certalpha').rglob('*.py'))}
    return save_new(Path(directory)/'contract.json',{'schema':'certalpha.daily-sim-forward/v1',
        'registered_at_utc':now.isoformat(),'first_signal_date':tomorrow,
        'design_sha256':d['sha256'],'screen_sha256':s['sha256'],'baseline':d['baseline'],
        'candidates':[r for r in d['search_roster'] if r['id'] in s['selected_ids']],
        'forward':d['forward'],'code_files_sha256':files,'status':'REGISTERED_WAITING_FOR_FUTURE_INPUTS',
        'formal_delta_u':None,'old_campaigns_replaced':False})


def capture_now(directory,source_panel,*,contract_path=None):
    """Record first observed source version now, even when the market date is old.

    Old source versions can be archived, but never become same-day signals.
    """
    now=datetime.now(timezone.utc);local=now.astimezone(ZoneInfo('Asia/Shanghai'))
    source=Path(source_panel);data=source.read_bytes();digest=hashlib.sha256(data).hexdigest()
    root=Path(directory);target=root/'sources'/f'{digest}.parquet';target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        with target.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    receipt=root/'source_receipts'/f'{digest}.json'
    if receipt.exists():return verified(receipt)
    panel=pd.read_parquet(target)
    ix=pd.DatetimeIndex(panel.index)
    if ix.empty or ix.has_duplicates or not ix.is_monotonic_increasing:raise ValueError('invalid source dates')
    maxday=ix.max().date().isoformat()
    if maxday>local.date().isoformat():raise ValueError('future-dated source')
    body={'schema':'certalpha.actual-time-panel-receipt/v1','observed_at_utc':now.isoformat(),
      'source_sha256':digest,'source_snapshot':str(target.resolve()),'original_path':str(source.resolve()),
      'market_date_max':maxday,'historical_arrival_time_inferred':False,
      'signal_status':'NO_ACTIVE_ROSTER' if contract_path is None else 'WAITING_FOR_CURRENT_DAY_DATA'}
    if contract_path is not None:
        c=verified(contract_path);repo=Path(__file__).resolve().parents[1]
        current={str(p.relative_to(repo)):sha(p) for p in sorted((repo/'certalpha').rglob('*.py'))}
        if current!=c['code_files_sha256']:raise ValueError('registered code inventory changed')
        today=local.date().isoformat()
        if maxday==today and today>=c['first_signal_date'] and local.hour>=15:
            specs=[c['baseline']]+c['candidates'];values={}
            for spec in specs:
                row=scores(panel,spec).iloc[-1]
                values[spec['id']]={str(k):float(v) for k,v in row.items() if np.isfinite(v)}
            signal=save_new(root/'signals'/f'{today}.json',{'contract_sha256':c['sha256'],
                'recorded_at_utc':now.isoformat(),'signal_date':today,'source_sha256':digest,
                'source_snapshot':str(target.resolve()),'scores':values})
            body.update(signal_status='SAVED_CURRENT_DAY',signal_sha256=signal['sha256'])
        # Compute labels only for previously saved signals. Current source
        # observation is a conservative dependency arrival time, never mtime.
        produced=0
        if 'open' in panel.columns.get_level_values(0):
            for signal_path in sorted((root/'signals').glob('*.json')):
                old=verified(signal_path)
                if old['contract_sha256']!=c['sha256']:raise ValueError('mixed campaign signals')
                day=pd.Timestamp(old['signal_date'])
                if day not in ix:continue
                pos=ix.get_loc(day);h=c['forward']['label_horizon_sessions']
                if pos+h>=len(ix):continue
                end=ix[pos+h]
                for ident,values in old['scores'].items():
                    for code in values:
                        sample=f'{ident}|{day.date()}|{code}'
                        dest=root/'label_receipts'/(hashlib.sha256(sample.encode()).hexdigest()+'.json')
                        if dest.exists():continue
                        price=panel.at[ix[pos+1],('open',code)]
                        last=panel.at[end,('close',code)]
                        value=float(last/price-1) if np.isfinite(price) and price>0 and np.isfinite(last) else None
                        finished=datetime.now(timezone.utc).isoformat()
                        original=Path(old['source_snapshot'])
                        if sha(original)!=old['source_sha256']:raise ValueError('original signal source changed')
                        save_new(dest,{'sample_id':sample,'contract_sha256':c['sha256'],
                            'signal_sha256':old['sha256'],'interval_end_at':str(end.date())+'T15:00:00+08:00',
                            'computed_at':finished,'available_at':finished,
                            'dependency_available_at':[old['recorded_at_utc'],now.isoformat()],
                            'source_files_sha256':{str(original):old['source_sha256'],str(target.resolve()):digest},
                            'label':value,'value_status':'valid' if value is not None else 'missing',
                            'calendar_basis':'observed source sessions; separate verified calendar required at final evaluation',
                            'backdated':False})
                        produced+=1
        body['new_label_receipts']=produced
    return save_new(receipt,body)
