"""CSMAR execution input versus isolated, source-bound RESSET raw daily bars."""
import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

import hashlib,html,json,re,zipfile,os
from pathlib import Path
import pandas as pd
import numpy as np
AUDIT=Path(_ca_path('CERTALPHA_USER_ROOT', r'\Documents\Codex\2026-10-15\http-127-0-0-1-8600-2\outputs\resset_missing_audit_20261026'))
FIELDS={'L':'open','M':'high','N':'low','O':'close','R':'volume','S':'amount'}
PAT={c:re.compile(rb'<c r="'+c.encode()+rb'\d+"[^>]*(?:/>|>(.*?)</c>)') for c in ['D','J',*FIELDS]}
VAL=re.compile(rb'<(?:v|t)>(.*?)</(?:v|t)>')
def cell(row,col):
 m=PAT[col].search(row)
 if not m:return ''
 v=VAL.search(m[1] or b'');return html.unescape(v[1].decode()) if v else ''
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def xmlrows(fp):
 tail=b''
 while True:
  x=fp.read(4*1024*1024)
  if not x:break
  parts=(tail+x).split(b'</row>');tail=parts.pop()
  for row in parts:yield row
def reconcile(panel,out,audit=None):
 audit=Path(audit or os.environ.get('CERTALPHA_RESSET_AUDIT_DIR',str(AUDIT)))
 out=Path(out);start=str(panel.index.min().date());end=str(panel.index.max().date());days={str(d.date()) for d in panel.index};codes=set(panel['close'].columns)
 profiles=json.loads((audit/'resset_profiles.json').read_text(encoding='utf8'))
 selected=[r for r in profiles if r['date_min']<=end and r['date_max']>=start]
 source=[];observed={};conflicts=[]
 for r in selected:
  path=audit/'xlsx_cache'/r['member']
  if not path.is_file() or sha(path)!=r['sha256']:raise ValueError('RESSET来源缺失或指纹变化: '+r['member'])
  if r['headers'][17]!='成交量(股)_Trdvol' or r['headers'][18]!='成交金额(元)_Trdsum':raise ValueError('RESSET单位未认证')
  source.append({'source':'RESSET','file':r['member'],'sha256':r['sha256']})
  with zipfile.ZipFile(path) as z,z.open('xl/worksheets/sheet1.xml') as fp:
   for row in xmlrows(fp):
    day=cell(row,'J')
    if day not in days:continue
    code=cell(row,'D')
    if code not in codes:continue
    values={}
    for col,name in FIELDS.items():
     try:values[name]=float(cell(row,col))
     except ValueError:values[name]=None
    key=(day,code)
    if key in observed and observed[key]!=values:conflicts.append({'date':day,'instrument':code})
    observed[key]=values
  if sha(path)!=r['sha256']:raise ValueError('RESSET读取期间变化')
 rows=[];raw=[];tol={'open':.005,'high':.005,'low':.005,'close':.005,'volume':.5,'amount':.01}
 for day in panel.index:
  for code in panel['close'].columns[panel['universe_member'].loc[day].eq(True)]:
   key=(str(day.date()),code);other=observed.get(key);factor=panel['adjustment_factor'].at[day,code]
   for name in FIELDS.values():
    a=panel[name].at[day,code]
    if name in ['open','high','low','close']:a=a/factor if np.isfinite(factor) and factor>0 else np.nan
    b=other.get(name) if other else None;valid=np.isfinite(a) and b is not None and np.isfinite(b)
    status='MISSING' if not valid else 'MATCH' if abs(a-b)<=tol[name]+1e-9 else 'MISMATCH'
    rows.append({'date':key[0],'instrument':code,'field':name,'csmar':float(a) if np.isfinite(a) else None,'resset':b,'absolute_tolerance':tol[name],'status':status})
   if other:raw.append({'date':key[0],'instrument':code,**other})
 pd.DataFrame(rows).to_csv(out/'cross_source_comparison.csv',index=False,encoding='utf-8-sig');pd.DataFrame(raw).to_csv(out/'resset_observations.csv',index=False,encoding='utf-8-sig')
 counts=pd.Series([r['status'] for r in rows]).value_counts().to_dict()
 result={'schema':'index-cross-source/v1','status':'PASS' if rows and not conflicts and counts.get('MATCH',0)==len(rows) else 'INSUFFICIENT_OR_CONFLICT','primary':'CSMAR','secondary':'RESSET','scope':'daily historical members, raw OHLC, volume in shares, amount in CNY; no forward or adjusted-series certification','sources':source,'profiles_sha256':sha(audit/'resset_profiles.json'),'counts':{k:int(v) for k,v in counts.items()},'conflicting_duplicate_keys':conflicts,'tolerances':tol,'data_spliced':False}
 (out/'cross_source.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');return result
