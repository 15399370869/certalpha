"""Supplement the registered development panel without editing data or production field contracts."""
from hashlib import file_digest
import json
import re

import numpy as np
import pandas as pd

from .free_catalog import ROOT
from .industry_pit import DEFAULT_CLASSIFICATION, industry_pit_asof
from .search_evidence_journal import digest


def _read(table,fields,codes,manifest,hashes):
    frames=[]
    for rel,h in sorted(manifest.items()):
        m=re.fullmatch(table+r"/(\d{4})_p\d+\.parquet",rel)
        if not m or int(m[1])>2020 or (table=="TRD_Dalyr" and int(m[1])<2018):
            continue
        with (ROOT/"data_csmar"/rel).open("rb") as f:
            if file_digest(f,"sha256").hexdigest()!=h:
                raise ValueError("补充数据指纹不一致")
            hashes[rel]=h
            f.seek(0)
            df=pd.read_parquet(f,columns=fields)
        frames.append(df[df[fields[0]].isin(codes)])
    if not frames:
        raise ValueError("缺少历史分片")
    return pd.concat(frames,ignore_index=True)


def adjusted_vwap(amount,volume,close,raw_close,low,high):
    # Dnvaltrd is in yuan and Dnshrtrd in shares. Compare before rounding.
    result=amount.div(volume.where(volume>0))*close.div(raw_close.where(raw_close>0))
    return result.where(np.isfinite(result)&result.gt(0)&result.ge(low*.99999)&result.le(high*1.00001))


def supplement(panel,eligible,fingerprint):
    manifest={x["rel"]:x["sha256"] for x in json.loads(
        (ROOT/"data_csmar/file_manifest.json").read_bytes())["files"]}
    hashes={}
    dates,codes=eligible.axes
    raw=_read("TRD_Dalyr",["Stkcd","Trddt","Dnshrtrd","Dnvaltrd","Clsprc","Adjprcwd"],
              codes,manifest,hashes)
    raw["Trddt"]=pd.to_datetime(raw.Trddt)
    def wide(field):
        return raw.pivot(index="Trddt",columns="Stkcd",values=field).reindex_like(eligible).astype(float)
    volume,amount=wide("Dnshrtrd"),wide("Dnvaltrd")
    matches=pd.DataFrame(True,index=dates,columns=codes)
    for key,observed in (("close",wide("Adjprcwd")),("volume",volume),("amount",amount)):
        matches &= np.isclose(panel[key],observed,rtol=2e-6,atol=1e-8)
    if not matches[eligible].stack().all():
        raise ValueError("原始价格、成交量或成交额与开发面板不一致")
    vwap=adjusted_vwap(amount,volume,panel["close"],wide("Clsprc"),panel["low"],panel["high"]).where(matches)
    rec=_read("STK_INDUSTRYCLASS",["Symbol","IndustryClassificationID","ImplementDate","IndustryCode"],
              codes,manifest,hashes)
    rec=rec.loc[rec.IndustryClassificationID==DEFAULT_CLASSIFICATION].drop_duplicates()
    if rec.duplicated(["Symbol","ImplementDate"]).any():
        raise ValueError("同日行业分类有冲突")
    industry,_=industry_pit_asof(rec,dates,codes)
    additional=pd.concat({"vwap":vwap,"industry":industry},axis=1)
    return pd.concat([panel,additional],axis=1),eligible,digest([fingerprint,hashes,DEFAULT_CLASSIFICATION])
