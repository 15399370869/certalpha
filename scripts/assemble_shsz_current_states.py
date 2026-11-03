"""Replay captured source bytes into an immutable, scoped current-state bundle."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.current_shsz_universe import assemble_roster, attach_trade_states, suspension_observations


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--metadata', type=Path, required=True)
    p.add_argument('--limit-up', type=Path, required=True)
    p.add_argument('--factor-manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--asof', required=True)
    p.add_argument('--state-day', required=True)
    a = p.parse_args()
    inputs = {}

    def read(path):
        data = json.loads(path.read_text(encoding='utf-8'))
        inputs[str(path.resolve())] = sha(path)
        return data

    def capture(name):
        folder = a.capture / name
        success = read(folder / 'success.json')
        if success['data_sha256'] != sha(folder / 'data.json'):
            raise ValueError('capture hash mismatch: ' + name)
        return read(folder / 'data.json')

    def table(data):
        t = data['table']
        return [dict(zip(t['columns'], r)) for r in t['data']]

    sources = {k: capture(k) for k in ['sh_main', 'sh_star', 'sz', 'st', 'suspension', 'limit_down', 'baostock_states']}
    roster, excluded = assemble_roster({k: table(sources[k]) for k in ['sh_main', 'sh_star', 'sz']}, a.asof)
    codes = {r['code'] for r in roster}
    bs = sources['baostock_states']
    if bs['error_code'] != '0' or bs['requested_day'] != a.state_day:
        raise ValueError('invalid trade-state source/date')
    states = attach_trade_states(roster, [dict(zip(bs['columns'], r)) for r in bs['rows']], a.state_day)
    st_codes = {r['代码'] for r in table(sources['st'])}
    down = {r['代码'] for r in table(sources['limit_down'])}
    for source in ['limit_down', 'suspension']:
        if sources[source]['parameters']['date'] != a.state_day.replace('-', ''):
            raise ValueError('source request date mismatch')
    up_payload = read(a.limit_up)
    up = up_payload['response']
    if up.get('code') != 0:
        raise ValueError('limit-up service failure')
    pg = up['data']['pagination']
    if pg['pages'] != 1 or pg['total'] != len(up['data']['item']):
        raise ValueError('limit-up source pagination incomplete')
    import zoneinfo
    up_day = datetime.fromtimestamp(up_payload['request']['date_ms']/1000, tz=zoneinfo.ZoneInfo('Asia/Shanghai')).date().isoformat()
    if up_day != a.state_day:
        raise ValueError('limit-up date mismatch')
    up_codes = {r['ticker'] for r in up['data']['item']}
    for r in states:
        r.update(st_pool_observed=r['code'] in st_codes,
            st_pool_retrieved_at=sources['st']['retrieved_at'],
            st_historical_status='UNKNOWN',
            limit_up_pool_member=r['code'] in up_codes,
            limit_down_pool_member=r['code'] in down,
            limit_pool_date=a.state_day,
            limit_up_source='Hithink/limit_up_pool',
            limit_down_source='AKShare/stock_zt_pool_dtgc_em',
            limit_reference_price_status='UNKNOWN',
            corporate_action_state='UNKNOWN')
    suspensions = suspension_observations(table(sources['suspension']), a.state_day, codes)
    metadata_payload = read(a.metadata)['response']
    if metadata_payload.get('code') != 0:
        raise ValueError('metadata service failure')
    meta = metadata_payload['data']['item']
    meta_codes = {r['ticker'] for r in meta if r['exchange'] in {'SH', 'SZ'}}
    factors = read(a.factor_manifest)
    feature_ids = factors['feature_contract']['feature_ids']
    if len(feature_ids) != 455 or len(set(feature_ids)) != 455:
        raise ValueError('expected frozen 455-feature roster')
    summary = dict(scope='CURRENT_SHSZ_A_EXCLUDING_DELISTING', roster_asof=a.asof,
        state_day=a.state_day, primary_exchange_rows=sum(len(table(sources[k])) for k in ['sh_main','sh_star','sz']),
        stock_count=len(roster), exchanges=dict(Counter(r['exchange'] for r in roster)),
        exclusions=excluded, trade_states=dict(Counter(r['trade_state'] for r in states)),
        st_pool_members=len(codes & st_codes), limit_up_pool_members=len(codes & up_codes),
        limit_down_pool_members=len(codes & down), suspension_observations=len(suspensions),
        suspension_start_date_mismatches=sum(not r['matches_requested_start_day'] for r in suspensions),
        official_only=sorted(codes-meta_codes), metadata_only=sorted(meta_codes-codes),
        excluded_bj=True, excluded_delisting=True, full_historical_pit_certified=False,
        historical_independence='NOT_ESTABLISHED', independent_oos_effect=None,
        forward_effect=None, formal_delta_u=None, trading_authorized=False,
        feature_count=len(feature_ids), source_hashes=inputs,
        semantics={'trade_states':'Vendor dated trading/suspended observation; not execution authorization',
                   'st_pool_observed':'Current positive pool membership; false is absence, not proof of non-ST',
                   'limit_pools':'Dated vendor pool membership; not limit reference or order executability',
                   'survivorship':'Current survivor universe; excludes historical delisted stocks by user request'})
    a.out.mkdir(parents=True, exist_ok=False)
    def save(name, value):
        (a.out/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    save('current_roster.json', roster)
    save('current_states.json', states)
    save('suspension_observations.json', suspensions)
    save('scope_and_coverage.json', summary)
    save('frozen_feature_manifest.json', factors)
    import pandas as pd
    pd.DataFrame(states).to_csv(a.out/'current_states.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(states).to_parquet(a.out/'current_states.parquet', index=False)
    save('bundle_integrity.json', {f.name: sha(f) for f in a.out.iterdir() if f.is_file()})
    print(json.dumps({k:v for k,v in summary.items() if k not in {'source_hashes','semantics'}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
