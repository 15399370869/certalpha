"""Bind existing AKShare captures and optional verified states; never fetch or backdate."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from certalpha.daily_sim_campaign import verified
from certalpha.strategy_agent import timestamp, digest


def prepare(capture, codes, output, states_path=None):
    from certalpha.strategy_agent import validate_task
    at = datetime.now(timezone.utc).isoformat()
    today = datetime.now(timezone.utc).date().isoformat()
    validate_task(dict(stocks=codes, signal_date=today, as_of=at, horizon_sessions=5, strategies=['reversal_20']))
    root = Path(capture).resolve()
    out = Path(output).resolve()
    if out.exists():raise FileExistsError('输出目录已存在；禁止覆盖旧输入版本')
    bindings = []; sources = []; frames = {}; snapshots = {}
    def keep(path, content, name):
        sources.append((name,content))
        bindings.append({'path':name,'sha256':hashlib.sha256(content).hexdigest()})
    for code in codes:
        folder=root/'stocks'/code
        receipt_bytes=(folder/'receipt.json').read_bytes()
        receipt=verified(folder/'receipt.json')
        if receipt != json.loads(receipt_bytes):raise ValueError('采集凭证读取时变化')
        if (receipt['instrument']!=code or receipt.get('price_ffill') is not False
                or receipt.get('missing_values_zero_filled') is not False
                or receipt.get('source')!='AKShare/Sina raw decoder'):
            raise ValueError('采集身份、来源或缺失语义不符合契约')
        received=timestamp(receipt['observed_at_utc'])
        if received > timestamp(at):raise ValueError('采集时间晚于实际准备时间')
        raw=(folder/'bars.parquet').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=receipt['sha256_bars']:raise ValueError('原始行情指纹不符')
        bars=pd.read_parquet(io.BytesIO(raw))
        if set(bars['instrument'].astype(str))!={code}:raise ValueError('行情标的与凭证不一致')
        dates=pd.to_datetime(bars['date'])
        if dates.duplicated().any() or not dates.is_monotonic_increasing:raise ValueError('行情日期非法')
        if len(bars)!=receipt['rows'] or str(dates.max().date())!=receipt['latest_date']:raise ValueError('行数或末日与采集凭证不一致')
        last_close=dates.iloc[-1].tz_localize('Asia/Shanghai').tz_convert('UTC')+pd.Timedelta(hours=15)
        if received < last_close:raise ValueError('采集发生在末日日线收盘前，不能当成完整收盘价')
        close=bars['close'].to_numpy(dtype=float);factor=bars['adjustment_factor'].to_numpy(dtype=float)
        if not np.isfinite(factor).all() or (factor<=0).any():raise ValueError('复权因子非法或缺失')
        adjusted=close*factor
        frame=pd.DataFrame({'close':adjusted,'available_at':at,'is_suspended':pd.array([pd.NA]*len(bars),dtype='boolean'),
            'has_market_row':np.isfinite(close)&(close>0)},index=pd.DatetimeIndex(dates))
        frames[code]=frame; snapshots[code]=receipt['observed_at_utc']
        keep(folder/'receipt.json',receipt_bytes,f'sources/{code}_receipt.json')
        keep(folder/'bars.parquet',raw,f'sources/{code}_bars.parquet')
    if states_path:
        from certalpha.forward_state_evidence import verified_states
        statepath=Path(states_path).resolve();states=verified_states(statepath)
        for path, expected in states['sources_sha256'].items():
            raw=Path(path).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('状态来源变化')
            keep(path,raw,f'sources/state_{len(bindings):05d}.json')
        state_bytes=statepath.read_bytes()
        if json.loads(state_bytes)!=states:raise ValueError('状态凭证在验证后变化')
        keep(statepath,state_bytes,'sources/verified_states.json')
        for row in states['rows']:
            if row['code'] not in frames or row['status']!='STATE_READY' or row['problems']:continue
            if type(row.get('is_suspended')) is not bool:continue
            day=pd.Timestamp(row['day']);frame=frames[row['code']]
            if day in frame.index:frame.at[day,'is_suspended']=row['is_suspended']
            elif row['is_suspended']:
                frame.loc[day]=dict(close=np.nan,available_at=at,is_suspended=True,has_market_row=False)
                frames[row['code']]=frame.sort_index()
    at=datetime.now(timezone.utc).isoformat()
    for frame in frames.values():frame['available_at']=at
    panel=pd.concat(frames,axis=1).swaplevel(0,1,axis=1).sort_index(axis=1)
    # No writes occur until source identity checks complete. New artifacts are immutable.
    out.mkdir(parents=True,exist_ok=False);(out/'sources').mkdir()
    for name,content in sources:(out/name).write_bytes(content)
    panel.to_parquet(out/'panel.parquet')
    doc={'schema':'strategy-market-bundle/v2','source':'AKShare/Sina captured history',
         'data_version':digest(bindings),'price_basis':'close * captured backward adjustment_factor; no investor tax',
         'panel':{'path':'panel.parquet','sha256':hashlib.sha256((out/'panel.parquet').read_bytes()).hexdigest()},
         'source_files':bindings}
    (out/'bundle.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf8')
    report={'prepared_at_utc':at,'capture_times':snapshots,'unknown_current_states':[
        c for c,f in frames.items() if pd.isna(f.iloc[-1]['is_suspended'])],
        'availability_policy':'All imported rows first usable no earlier than preparation time; no historical arrival claim',
        'bundle_sha256':hashlib.sha256((out/'bundle.json').read_bytes()).hexdigest()}
    (out/'admission.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--capture',required=True);p.add_argument('--codes',required=True)
    p.add_argument('--output',required=True);p.add_argument('--states')
    a=p.parse_args();print(json.dumps(prepare(a.capture,a.codes.split(','),a.output,a.states),ensure_ascii=False))
