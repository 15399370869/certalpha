"""Materialize a bounded PIT snapshot for the development campaign only."""
from pathlib import Path
from hashlib import sha256
import json
import os

import pandas as pd

from certalpha.industry_pit import industry_pit_asof
from scripts import validation_study as v


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(folder):
    start, end = '2021-09-01', '2023-07-31'
    v.check_window(start, end)
    if end >= v.DEFAULT_HOLDOUT_START:
        raise ValueError('封存期越界')
    folder.mkdir(parents=True,exist_ok=False)
    bundle,panel,data = v._real_panel('csmar',start,end,'hs300','close+volume')
    member = panel['universe_member']
    if (data['universe_type']!='point_in_time' or not member.eq(True).sum(axis=1).eq(300).all()
            or not member.index.is_monotonic_increasing or member.index.has_duplicates
            or member.columns.has_duplicates or str(member.index[-1].date())!=end):
        raise ValueError('PIT 行情不完整')
    v.study.write_once(folder/'attrs.json',panel.attrs)
    v.study.write_once(folder/'events.json',bundle.corporate_actions)
    panel.attrs = {}
    panel.to_parquet(folder/'panel.parquet')
    data['panel_sha256'] = sha256(pd.util.hash_pandas_object(panel,index=True).values.tobytes()
                                  +repr(panel.columns.tolist()).encode()).hexdigest()
    root = Path(os.environ.get('CERTALPHA_CSMAR_DIR') or v.ROOT/'data_csmar')
    records = pd.concat([pd.read_parquet(p, filters=[('IndustryClassificationID','=','P0218')])
                         for p in sorted((root/'STK_INDUSTRYCLASS').glob('*.parquet'))
                         if p.name[:4].isdigit() and 2021<=int(p.name[:4])<=2023])
    records = records[pd.to_datetime(records.ImplementDate)<=end].drop_duplicates()
    if records.groupby(['Symbol','ImplementDate']).IndustryCode.nunique().gt(1).any():
        raise ValueError('同日行业冲突')
    industry,meta = industry_pit_asof(records,member.index,member.columns,'P0218')
    industry = industry.apply(lambda col:col.astype('string').str.slice(0,2)).reindex_like(member)
    industry.to_parquet(folder/'industry.parquet')
    data['industry'] = dict(meta, level=1, start='2021-07-30',
                            missing_members=int((member.eq(True)&industry.isna()).sum().sum()),
                            min_groups=int(industry.where(member.eq(True)).nunique(axis=1).min()))
    parts = [pd.read_parquet(p, columns=['Trddt','Stkcd','Dsmvtll'],
                            filters=[('Trddt','>=',start),('Trddt','<=',end)])
             for p in sorted((root/'TRD_Dalyr').glob('*.parquet')) if p.name[:4] in ('2021','2022','2023')]
    cap = pd.concat(parts).pivot(index='Trddt',columns='Stkcd',values='Dsmvtll')
    cap.index = pd.to_datetime(cap.index)
    cap = cap.reindex_like(member)
    cap.to_parquet(folder/'cap.parquet')
    data['cap_coverage'] = float((cap.gt(0)&member.eq(True)).sum().sum()/member.eq(True).sum().sum())
    data['cache'] = {p.name:sha(p) for p in folder.iterdir()}
    v.study.write_once(folder/'data.json',data)
    print(data['industry'],data['cap_coverage'],data['panel_sha256'],flush=True)


def load(folder):
    data = json.loads((folder/'data.json').read_bytes())
    for name in ('attrs.json','events.json','panel.parquet','industry.parquet','cap.parquet'):
        if sha(folder/name)!=data['cache'][name]:
            raise ValueError('输入指纹变化')
    panel,industry,cap = [pd.read_parquet(folder/(name+'.parquet')) for name in ('panel','industry','cap')]
    return panel,industry,cap,data


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    prepare(parser.parse_args().folder)
