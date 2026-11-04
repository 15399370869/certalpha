"""Independently classify missing liquidity warmup observations by source state."""
import argparse
import json
from pathlib import Path

import pandas as pd

from certalpha.daily_sim_campaign import save_new, sha


def main(manifest, output):
    mpath = Path(manifest).resolve()
    m = json.loads(mpath.read_text(encoding='utf8'))
    source = Path(m['inputs']['execution_panel'])
    panel = pd.read_parquet(source).loc[m['start']:m['end']]
    start = pd.Timestamp(m['combination_start'])
    warm = panel.loc[panel.index < start].tail(20)
    fields = ('close','adjustment_factor','volume','amount')
    classified=[]
    for field in fields:
        for date,code in zip(*warm[field].isna().to_numpy().nonzero()):
            day = warm.index[date]
            name = warm[field].columns[code]
            listing = warm.at[day,('listing_date',name)]
            before_listing = pd.notna(listing) and day < pd.Timestamp(listing)
            state = [warm.at[day,(key,name)] for key in ('is_suspended','has_market_row','is_listed')]
            suspended = all(pd.notna(value) for value in state) and list(map(bool,state)) == [True,False,True]
            classified.append({'date':day.date().isoformat(),'code':name,'field':field,
                               'cause':'pre_listing' if before_listing else 'source_suspension' if suspended else 'unexplained'})
    unexplained=[row for row in classified if row['cause']=='unexplained']
    report={'schema':'certalpha.factor-quality-warmup-audit/v1','manifest_sha256':sha(mpath),
            'execution_panel_sha256':sha(source),'warmup_start':str(warm.index[0].date()),
            'warmup_end':str(warm.index[-1].date()),'warmup_sessions':len(warm),
            'missing_cells':classified,'unexplained_count':len(unexplained),
            'verdict':'PASS' if not unexplained else 'BLOCKED'}
    save_new(Path(output),report)
    print(json.dumps({'verdict':report['verdict'],'missing_cells':len(classified),'unexplained':len(unexplained)}))
    if unexplained:raise ValueError('unexplained liquidity warmup gaps')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();main(a.manifest,a.output)
