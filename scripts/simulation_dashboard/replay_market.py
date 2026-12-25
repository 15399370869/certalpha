"""Read-only, dated replay inputs. Keep the historical delivery separate from later annotations."""
import csv
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
import io
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from data import checked_json, read_json


SW = dict(zip("11 22 23 24 27 28 33 34 35 36 37 41 42 43 45 46 48 49 51 61 62 63 64 65 71 72 73 74 75 76 77".split(),
              "农林牧渔 基础化工 钢铁 有色金属 电子 汽车 家用电器 食品饮料 纺织服饰 轻工制造 医药生物 公用事业 交通运输 房地产 商贸零售 社会服务 银行 非银金融 综合 建筑材料 建筑装饰 电力设备 机械设备 国防军工 计算机 传媒 通信 煤炭 石油石化 环保 美容护理".split()))


@lru_cache(maxsize=2)
def _prices(manifest_path, expected, dates):
    refs = checked_json(dict(path=manifest_path,sha256=expected))
    selected = set(dates)
    rows = []
    for ref in refs:
        path = Path(ref['path'])
        if path.parent.name != 'bars' or path.suffix != '.csv':
            continue
        raw = path.read_bytes()
        if sha256(raw).hexdigest()!=ref['sha256']:
            raise ValueError('日线文件与归档指纹不一致')
        for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
            if r['date'] not in selected or r['tradestatus']!='1':
                continue
            if r['code'] != path.stem:
                raise ValueError('日线代码与文件名不一致')
            rows.append((r['date'], r['code'].split('.')[-1],r['open'],r['close'],r['preclose']))
    if not rows:
        raise ValueError('归档未包含交易日行情')
    panel = pd.DataFrame(rows,columns=['day','code','open','close','preclose'])
    if panel.duplicated(['day','code']).any():
        raise ValueError('归档含重复股票日')
    def matrix(key):
        frame = panel.pivot(index='day',columns='code',values=key).reindex(dates).apply(pd.to_numeric,errors='coerce')
        return frame.where(np.isfinite(frame) & (frame>0))
    return {k:matrix(k) for k in ('open','close','preclose')}


def _files(folder, years):
    return tuple((p,p.stat().st_size,p.stat().st_mtime_ns) for p in sorted(folder.glob('*.parquet'))
                 if p.name[:4] in years)


@lru_cache(maxsize=3)
def _style(files, days, role):
    if not files:
        raise ValueError('未找到历史截面')
    parts, bindings = [], {}
    for path,_,_ in files:
        raw = path.read_bytes()
        bindings[path.name] = sha256(raw).hexdigest()
        if role=='sector':
            df = pd.read_parquet(io.BytesIO(raw),columns=['Symbol','ImplementDate','IndustryCode','IndustryClassificationID'])
            df = df.loc[df.IndustryClassificationID=='P0218',['Symbol','ImplementDate','IndustryCode']]
        else:
            df = pd.read_parquet(io.BytesIO(raw),columns=['Stkcd','Trddt','Dsmvosd'])
            df = df[df.Trddt.astype(str).isin(days)]
        parts.append(df)
    df = pd.concat(parts,ignore_index=True).drop_duplicates()
    if role=='size':
        # Dsmvosd is in thousands of CNY. Never carry a prior value across dates.
        frame = df.pivot(index='Trddt',columns='Stkcd',values='Dsmvosd').reindex(days).astype(float)
        return frame.where(np.isfinite(frame) & (frame>0))*1000, bindings
    df['IndustryCode'] = df.IndustryCode.astype('string').str.extract(r'^(\d{2})\d{4}$')[0].map(SW)
    df = df.dropna().drop_duplicates()
    if df.duplicated(['ImplementDate','Symbol']).any():
        raise ValueError('同日行业归属冲突')
    # Same backward as-of rule as industry_pit_asof, vectorized over the full exchange roster.
    table = df.pivot(index='ImplementDate',columns='Symbol',values='IndustryCode').sort_index()
    panel = table.ffill().reindex(days,method='ffill')
    panel.loc[panel.index<'2021-07-31'] = None
    return panel,bindings


def _announcements(path, start, end):
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=3)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute('SELECT id,stock,title,published_day,first_seen,url FROM announcements '
                          'WHERE published_day BETWEEN ? AND ? ORDER BY published_day,stock,id',(start,end))
        return [dict(r) for r in rows]


def load_research(data, project):
    days = tuple(data['equity_history'])
    priors = (data['signal_day'], *days[:-1])
    sources, missing = {}, []
    result = dict(sources=sources,missing=missing,dates=days,prior=priors)
    try:
        root = Path(data['entry']['root'])
        ref = read_json(root/'delivery.json')['records']['source_manifest.json']
        result['prices'] = _prices(ref['path'],ref['sha256'],days)
        sources['bars'] = ref['sha256']
    except (OSError,ValueError,KeyError,UnicodeError,csv.Error):
        missing.append('日线缺失或归档校验失败，无法比较信号与同期股票。')
    for role, folder, years in [('sector','STK_INDUSTRYCLASS',{str(y) for y in range(2021,int(days[-1][:4])+1)}),
                                ('size','TRD_Dalyr',{d[:4] for d in priors})]:
        try:
            result[role],sources[role] = _style(_files(project/'data_csmar'/folder,years),priors,role)
        except (OSError,ValueError,KeyError,TypeError):
            missing.append(('申万行业' if role=='sector' else '流通市值')+'缺失或记录冲突，此项不估算。')
    try:
        events = _announcements(project/'certalpha_runs/decision_reports/disclosures.sqlite3',priors[0],days[-1])
    except (OSError,sqlite3.Error):
        events = []
    if not events:
        missing.append('该期间没有可读取的公告档案。')
    result['events'] = events
    return result
