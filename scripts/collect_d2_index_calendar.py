"""Archive CSI300 sessions independently from the frozen stock capture."""
import argparse
from pathlib import Path
import pandas as pd
from scripts.collect_hithink_d2_increment import MCP, save
from certalpha.hithink_increment import envelope

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path)
    p.add_argument('--start',required=True);p.add_argument('--end',required=True);a=p.parse_args()
    result=MCP('a-share-index').call('get_a_share_index_prices_historical',dict(
        thscode='000300.SH',interval='1d',start=int(pd.Timestamp(a.start,tz='Asia/Shanghai').timestamp()*1000),
        end=int((pd.Timestamp(a.end,tz='Asia/Shanghai')+pd.Timedelta(hours=23,minutes=59)).timestamp()*1000)))
    body=envelope(result)
    if not body['data']['item']:raise ValueError('index calendar empty')
    save(a.out,result)
    print('archived index sessions',len(body['data']['item']))
