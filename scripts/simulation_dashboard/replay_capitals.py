"""Separate, retrospective CSMAR size supplement. No account or production writes."""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
from getpass import getpass
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from urllib.request import Request, build_opener, HTTPRedirectHandler

ROOT = Path(__file__).resolve().parents[2]
API = 'https://data.csmar.com/api/'
START, END = '2026-11-03', '2026-12-08'
FIELDS = ['Stkcd','Trddt','Dsmvosd','Clsprc','PreClosePrice']
LOCATION = Path('certalpha_runs/simulation_dashboard/retrospective_size')


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _request(path, data, headers):
    req = Request(API+path, data=json.dumps(data).encode('utf8'),
                  headers={**headers,'Content-Type':'application/json'})
    with build_opener(NoRedirect()).open(req,timeout=90) as response:
        result = json.load(response)
    if result.get('code')!=0:
        code = result.get('code')
        raise ValueError('CSMAR 接口未成功，返回码 '+(str(code) if type(code)==int else '未知'))
    return result['data']


def login():
    """CSMAR Python SDK 1.0.2 logon protocol. No credentials on argv, disk or logs."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise ValueError('请通过本机交互式终端登录')
    print('CertAlpha 本地复盘 · CSMAR Python API 登录')
    print('仅通过 HTTPS 提交给 data.csmar.com。账号、密码和本次会话令牌均不写入文件。')
    print('按官方 SDK 的登录规则，原有 Python 会话可能下线。按 Ctrl+C 取消。')
    print('登录后将读取 2026-11-03 至 2026-12-08 的日流通市值与价格字段，使用现有数据权限。')
    account = input('CSMAR 账号  ').strip()
    password = getpass('CSMAR 密码（输入时不回显）  ')
    if not account or not password:
        raise ValueError('登录已取消')
    result = _request('csmar-main/login',
                      {'account':account,'pwd':password,'force':'1','clientType':'5','version':'1.0.2'},
                      {'Lang':'0','belong':'0'})
    token = result.get('token')
    if not isinstance(token,str) or not token.strip():
        raise ValueError('未收到有效登录状态')
    print('已登录，正在核对行情权限和日期。')
    return {'Token':token,'Lang':'0','belong':'0'}


def load_sdk():
    for sub in ('alpha158',''):
        path = Path(os.environ['LOCALAPPDATA'])/'CSMAR'/'PythonAPI'/sub/'token.txt'
        if path.is_file():
            token,lang,belong = path.read_text('utf8').splitlines()
            if token:
                return {'Token':token,'Lang':lang,'belong':belong}
    raise ValueError('没有可用的本机 SDK 登录，请选择交互式登录')


def fetch(headers, start, end, fields=FIELDS):
    """Require identical counts across the split queries. Never publish a partial query."""
    import pandas as pd
    def query(op, left, right):
        payload = {'table':'TRD_Dalyr','columns':list(fields),'condition':'','startTime':left,'endTime':right}
        return _request('csmar-single/pythonQuery/'+op,payload,headers)
    size = query('getDataCount',start,end)
    if type(size)!=int or size<=0:
        raise ValueError('指定日期无数据')
    parts, counts = [], []
    def read(left,right,n):
        if n==0:
            return
        if type(n)!=int or n<0:
            raise ValueError('无效的行数')
        if n>25000 and left<right:
            a,b = [date.fromisoformat(x).toordinal() for x in (left,right)]
            center = (a+b)//2
            for first,last in ((a,center),(center+1,b)):
                lo,hi=[date.fromordinal(x).isoformat() for x in (first,last)]
                read(lo,hi,query('getDataCount',lo,hi))
            return
        rows = query('query',left,right)['previewDatas']
        if len(rows)!=n or any(not set(fields)<=row.keys() or not left<=row['Trddt']<=right for row in rows):
            raise ValueError('日期、字段或返回行数不一致，未登记')
        counts.append([left,right,n])
        parts.append(pd.DataFrame(rows,columns=fields))
        print(left,'至',right,'已核对',n,'行',flush=True)
    read(start,end,size)
    if sum(c[2] for c in counts)!=size:
        raise ValueError('分段结果与整段返回行数不一致')
    return pd.concat(parts,ignore_index=True),dict(source='CSMAR_PYTHON_API',table='TRD_Dalyr',
            period=[start,end],columns=list(fields),rows=size,queries=counts)


def normalize(df):
    import pandas as pd
    import numpy as np
    if df.empty or not set(FIELDS[:3])<=set(df.columns):
        raise ValueError('需要 Stkcd、Trddt 和 Dsmvosd（千元）')
    x = df[[c for c in FIELDS if c in df]].copy()
    x.Stkcd = x.Stkcd.astype(str).str.strip().str.zfill(6)
    x.Trddt = x.Trddt.astype(str).str.strip()
    if (not x.Stkcd.str.fullmatch('[0-9]{6}').all() or not x.Trddt.str.fullmatch(r'\d{4}-\d{2}-\d{2}').all()
            or x.duplicated(['Stkcd','Trddt']).any()):
        raise ValueError('市值文件日期、股票代码无效或存在重复股票日')
    for day in x.Trddt.unique():
        date.fromisoformat(day)
    for key in FIELDS[2:]:
        if key in x:
            values = pd.to_numeric(x[key],errors='raise').astype(float)
            x[key]=values.where(np.isfinite(values) & (values>0))
    if not x.Dsmvosd.notna().any():
        raise ValueError('没有正的流通市值')
    return x.sort_values(['Trddt','Stkcd']).reset_index(drop=True)


def compare_base(frame,project):
    import pandas as pd
    import numpy as np
    overlaps = []
    for path in (project/'data_csmar/TRD_Dalyr').glob('*.parquet'):
        if path.name[:4] not in set(frame.Trddt.str[:4]):
            continue
        origin = pd.read_parquet(path,columns=FIELDS[:3])
        origin.Trddt=origin.Trddt.astype(str)
        origin.Stkcd=origin.Stkcd.astype(str).str.zfill(6)
        joint = frame.merge(origin,on=['Stkcd','Trddt'],suffixes=('','_old'))
        match = joint[(joint.Dsmvosd>0) & (joint.Dsmvosd_old>0)]
        if not match.empty:
            if not np.isclose(match.Dsmvosd,match.Dsmvosd_old.astype(float),atol=.01,rtol=1e-7).all():
                raise ValueError('与原库重叠的流通市值不一致，未登记')
            overlaps.extend(zip(match.Stkcd,match.Trddt))
    return len(set(overlaps))


def publish(project, frame, receipt):
    x=normalize(frame)
    if len(x)!=receipt['rows']:
        raise ValueError('补录行数不匹配')
    overlap=compare_base(x,project)
    content=x.to_parquet(index=False)
    sig=sha256(content).hexdigest()
    root=project/LOCATION
    root.mkdir(parents=True,exist_ok=True)
    manifest=dict(version=1,input=receipt,sha256=sig,unit='thousand_yuan',overlap=overlap,
                  dates=int(x.Trddt.nunique()),known=int(x.Dsmvosd.notna().sum()),
                  observed_at=datetime.now(timezone.utc).isoformat())
    raw=json.dumps(manifest,sort_keys=True,ensure_ascii=False).encode('utf8')
    def write(name,content):
        with tempfile.NamedTemporaryFile(dir=root,delete=False) as f:
            f.write(content)
        os.replace(f.name,root/name)
    write(sig+'.parquet',content)
    ref=sha256(raw).hexdigest()
    write(ref+'.json',raw)
    write('active.txt',ref.encode('ascii'))
    return manifest


def load(project):
    import pandas as pd
    import re
    root=project/LOCATION
    if not (root/'active.txt').is_file():
        return None,None
    def checked(s,ext):
        if not re.fullmatch('[0-9a-f]{64}',s):
            raise ValueError('补录指纹格式不符')
        b=(root/(s+ext)).read_bytes()
        if sha256(b).hexdigest()!=s:
            raise ValueError('市值补录材料已变更')
        return b
    ident=(root/'active.txt').read_text('ascii').strip()
    doc=json.loads(checked(ident,'.json'))
    df=normalize(pd.read_parquet(io.BytesIO(checked(doc['sha256'],'.parquet'))))
    if (doc['unit']!='thousand_yuan' or doc['version']!=1 or len(df)!=doc['input']['rows']
            or doc['known']!=int(df.Dsmvosd.notna().sum())):
        raise ValueError('市值补录口径不一致')
    return df,dict(doc,manifest=ident)


def main():
    parser=argparse.ArgumentParser()
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--login',action='store_true')
    action.add_argument('--sdk',action='store_true')
    action.add_argument('--file',type=Path)
    args=parser.parse_args()
    try:
        if args.file:
            import pandas as pd
            raw=args.file.read_bytes()
            read={'.csv':pd.read_csv,'.parquet':pd.read_parquet}.get(args.file.suffix.lower())
            if not read:
                raise ValueError('只接受 CSMAR 导出的 CSV 或 Parquet')
            frame=read(io.BytesIO(raw))
            receipt=dict(source='CSMAR_LOCAL_IMPORT',rows=len(frame),input_sha256=sha256(raw).hexdigest())
        else:
            frame,receipt=fetch(login() if args.login else load_sdk(),START,END)
        result=publish(ROOT,frame,receipt)
        print('补录成功，覆盖',result['dates'],'个日期，与本地同日核对',result['overlap'],'行。请重新打开复盘。')
        return 0
    except KeyboardInterrupt:
        print('已取消。')
    except Exception as exc:
        # Suppress backend bodies, request secrets and paths.
        if type(exc)==ValueError and str(exc).startswith('CSMAR 接口未成功'):
            print(str(exc))
        else:
            print('未能完成补录，请核对登录、数据权限和文件。',type(exc).__name__,getattr(exc,'code',''))
    return 1


if __name__=='__main__':
    raise SystemExit(main())
