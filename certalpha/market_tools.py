"""Read-only market observations with archived sources and bounded daily updates."""
from __future__ import annotations
import argparse, hashlib, json, os, sqlite3, threading, uuid
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
TZ=ZoneInfo('Asia/Shanghai')
VERSION='market-tools/2.0.0'
from . import full_market
INDICES=['000300.SH','000905.SH','000852.SH','399006.SZ','000001.SH']

def now():return datetime.now(TZ)
def folder(root=ROOT):return Path(root)/'certalpha_runs/market_tools'
def read(p,default=None):return json.loads(p.read_text(encoding='utf8')) if p.exists() else default
def save(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,allow_nan=False)
def atomic(p,value):
    t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');save(t,value);os.replace(t,p)
def clean(v):return json.loads(pd.Series([v],dtype=object).to_json(orient='values'))[0] if isinstance(v,dict) else v

def calendar_days(body):
    days=sorted({pd.Timestamp(str(x['date'])).date().isoformat() for x in body['data']['item']})
    if not days:raise ValueError('交易日历为空')
    return days

def session_for(days,clock,scheduled=False):
    today=clock.date().isoformat()
    if max(days)<(clock.date()-timedelta(days=10)).isoformat():raise ValueError('交易日历过旧')
    if scheduled and today not in days:return None
    if scheduled and (clock.hour,clock.minute)<(18,30):raise ValueError('定时收盘任务尚未到执行时点')
    valid=[d for d in days if d<today or (d==today and (clock.hour,clock.minute)>=(18,30))]
    if not valid:raise ValueError('没有已完成的交易日')
    return valid[-1]

def normalize_prices(body,target):
    rows=body['data']['item'];df=pd.DataFrame(rows)
    required=['date_ms','open_price','high_price','low_price','close_price','volume','turnover']
    if not rows or any(k not in df for k in required):raise ValueError('日线字段缺失或为空')
    df['date']=pd.to_datetime(df.date_ms,unit='ms',utc=True).dt.tz_convert(TZ).dt.strftime('%Y-%m-%d')
    if df.date.duplicated().any() or df.date.max()>target:raise ValueError('日线日期重复或越界')
    for k in required[1:]:df[k]=pd.to_numeric(df[k],errors='raise')
    if not np.isfinite(df[required[1:]].to_numpy()).all():raise ValueError('日线含非有限数值')
    if (df[['open_price','high_price','low_price','close_price']]<=0).any().any():raise ValueError('日线价格非正')
    if (df[['volume','turnover']]<0).any().any():raise ValueError('成交量/额为负')
    if ((df.low_price>df[['open_price','close_price']].min(axis=1)) | (df.high_price<df[['open_price','close_price']].max(axis=1))).any():raise ValueError('OHLC关系异常')
    return df.sort_values('date')

def analyze(df,code,name,source, *, allow_warmup=False, signal_enabled=True):
    d=df.sort_values('date').copy();c=d.close_price
    if len(d)<28 and not allow_warmup:return None,[]
    average=sum(c.rolling(w,min_periods=w).mean() for w in (3,5,10,20,27))/5
    price=d[['open_price','high_price','low_price','close_price']].mean(axis=1)
    valid=average.notna() & signal_enabled;states=price>average
    last=len(d)-1
    if not valid.iloc[last] and not allow_warmup:return None,[]
    ready = bool(valid.iloc[last])
    unavailable = '预热不足' if signal_enabled else '复权待核对'
    turn=last
    while turn>0 and valid.iloc[turn-1] and states.iloc[turn-1]==states.iloc[last]:turn-=1
    confirmed_turn=bool(valid.iloc[last]) and turn>0 and valid.iloc[turn-1]
    r=dict(code=code,name=name,source=source,date=str(d.date.iloc[-1]),close=float(c.iloc[-1]),
           state=('偏强' if states.iloc[-1] else '偏弱') if ready else unavailable,
           signal=(('转强' if states.iloc[-1] else '转弱') if turn==last and confirmed_turn else '延续') if ready else '—',
           trend_days=last-turn+1 if ready else None,signal_date=str(d.date.iloc[turn]) if confirmed_turn else None,
           trend_return=float(c.iloc[-1]/c.iloc[turn]-1)*100 if confirmed_turn else None,
           return5=float(c.iloc[-1]/c.iloc[-6]-1)*100 if ready else None,
           return20=float(c.iloc[-1]/c.iloc[-21]-1)*100 if ready else None,
           volatility20=float(c.pct_change().tail(20).std()*np.sqrt(252)*100) if ready else None,
           volume_ratio=float(d.volume.iloc[-1]/d.volume.iloc[-21:-1].mean()) if d.volume.iloc[-21:-1].mean()>0 else None,
           rule_version=VERSION)
    dif=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    dea=dif.ewm(span=9,adjust=False).mean()
    transitions=valid & valid.shift(1,fill_value=False) & states.ne(states.shift(1))
    chart=pd.DataFrame({'date':d.date,'open':d.open_price,'high':d.high_price,'low':d.low_price,
        'close':c,'volume':d.volume,'amount':d.turnover,'reference':average.where(valid),
        'ma5':c.rolling(5).mean(),'ma10':c.rolling(10).mean(),'ma20':c.rolling(20).mean(),
        'dif':dif,'dea':dea,'macd':2*(dif-dea),
        'state':np.where(valid,np.where(states,'偏强','偏弱'),unavailable),
        'daily_signal':np.where(valid,np.where(transitions,np.where(states,'转强','转弱'),np.where(states,'偏强延续','偏弱延续')),unavailable),
        'signal':np.where(transitions,np.where(states,'转强','转弱'),None)}).tail(120)
    return r,json.loads(chart.to_json(orient='records'))

def local_scan(root,target):
    data=Path(root)/'data_csmar/TRD_Dalyr';start=(pd.Timestamp(target)-pd.Timedelta(days=365)).strftime('%Y-%m-%d')
    columns=['Stkcd','Trddt','Opnprc','Hiprc','Loprc','Clsprc','Dnshrtrd','Dnvaltrd','Adjprcwd']
    frames=[];sources=[]
    for p in sorted(data.glob('*.parquet')):
        if p.name[:4] not in {start[:4],target[:4]}:continue
        df=pd.read_parquet(p,columns=columns);df['date']=pd.to_datetime(df.Trddt).dt.strftime('%Y-%m-%d')
        frames.append(df[(df.date>=start)&(df.date<=target)]);sources.append({'file':p.name,'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns})
    if not frames:raise ValueError('没有可扫描的CSMAR行情')
    d=pd.concat(frames,ignore_index=True).drop_duplicates()
    d['Stkcd']=d.Stkcd.astype(str).str.zfill(6)
    if d.duplicated(['Stkcd','date']).any():raise ValueError('CSMAR同股同日存在冲突记录')
    rename=dict(Opnprc='open_price',Hiprc='high_price',Loprc='low_price',Clsprc='close_price',Dnshrtrd='volume',Dnvaltrd='turnover')
    names={}
    namefolder=Path(root)/'data_csmar/STK_MKT_DALYR'
    for p in sorted(namefolder.glob(target[:4]+'*.parquet')):
        n=pd.read_parquet(p,columns=['Symbol','ShortName']);names.update(dict(zip(n.Symbol.astype(str).str.zfill(6),n.ShortName)))
    rows=[];charts={};excluded=0
    for code,g in d.groupby('Stkcd',sort=False):
        g=g.rename(columns=rename).sort_values('date')
        for col in ['open_price','high_price','low_price','close_price','volume','turnover','Adjprcwd']:g[col]=pd.to_numeric(g[col],errors='coerce')
        ratio=g.Adjprcwd/g.close_price
        # Never invent an adjustment factor for a missing value.
        if not np.isfinite(ratio).all() or (ratio<=0).any():excluded+=1;continue
        for col in ['open_price','high_price','low_price','close_price']:g[col]=g[col]*ratio
        if not np.isfinite(g[['open_price','high_price','low_price','close_price','volume']].to_numpy()).all():excluded+=1;continue
        row,chart=analyze(g,code,str(names.get(code,code)),'CSMAR复权日线')
        if row:rows.append(row);charts[code]=chart
        else:excluded+=1
    return rows,charts,{'files':sources,'excluded':excluded,'source':'CSMAR','max_date':d.date.max()}

def local_input_fingerprint(root):
    files=sorted((Path(root)/'data_csmar/TRD_Dalyr').glob('*.parquet'))
    records=[(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in files]
    return hashlib.sha256(json.dumps(records).encode()).hexdigest()


def snapshot(root=ROOT):
    f=folder(root);pointer=read(f/'active.json',{})
    data=read(f/'runs'/pointer.get('run_id','none')/'dashboard.json',{})
    return {**data,'update':read(f/'status.json',{'state':'empty'}),'schedule':{'enabled':True,'description':'网站后台 · 工作日北京时间18:30自动更新'},
            'rule_version':VERSION,'note':'日线状态观察，不是确证因子或交易指令；历史信号不回填为当时前向预测。'}

def detail(code,root=ROOT):
    import re
    if not re.fullmatch(r'[0-9]{6}(?:\.(?:SH|SZ|BJ|TI))?',code):raise ValueError('代码格式不正确')
    f=folder(root);pointer=read(f/'active.json',{})
    run = f/'runs'/pointer.get('run_id','none')
    if (run/'charts.sqlite3').is_file():
        import zlib
        db = sqlite3.connect((run/'charts.sqlite3').as_uri() + '?mode=ro', uri=True)
        try:
            row = db.execute('SELECT payload FROM charts WHERE code=?', (code,)).fetchone()
            return {'code':code, 'rows':json.loads(zlib.decompress(row[0])) if row else []}
        finally:
            db.close()
    return {'code':code,'rows':read(run/'charts.json',{}).get(code,[])}

def update(root=ROOT,scheduled=False,seed=None):
    from scripts.collect_hithink_d2_increment import MCP
    from .hithink_increment import envelope
    f=folder(root);f.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(f/'lock.sqlite3',timeout=0)
    try:db.execute('BEGIN IMMEDIATE')
    except sqlite3.OperationalError:db.close();return {'state':'running','message':'已有更新在执行'}
    run_id=now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8];run=f/'runs'/run_id;run.mkdir(parents=True)
    status={'state':'running','run_id':run_id,'started_at':now().isoformat()};atomic(f/'status.json',status)
    clients={};number=0
    def call(domain,name,args):
        nonlocal number
        number+=1
        if domain not in clients:clients[domain]=MCP(domain)
        result=clients[domain].call(name,args)
        save(run/f'raw_{number:03d}.json',{'source':'HITHINK_MCP','request':{'tool':name,'arguments':args},'observed_at':now().isoformat(),'response':result})
        return envelope(result)
    errors=[]
    try:
        days=calendar_days(call('a-share','get_a_share_calendar_trading_days',{}));target=session_for(days,now(),scheduled)
        if target is None:
            status.update(state='skipped',message='交易日历确认休市',finished_at=now().isoformat());atomic(f/'status.json',status);save(run/'receipt.json',status);return status
        previous=snapshot(root)
        previous_run=f/'runs'/previous.get('run_id','none')
        if scheduled and previous.get('target_date')==target and previous.get('calculation_version')==VERSION and not previous.get('errors'):
            status.update(state='unchanged',message='当日数据已更新');atomic(f/'status.json',status);save(run/'receipt.json',status);return status
        start=(pd.Timestamp(target)-pd.Timedelta(days=365)).strftime('%Y-%m-%d')
        common={'interval':'1d','start':int(pd.Timestamp(start,tz=TZ).timestamp()*1000),'end':int((pd.Timestamp(target,tz=TZ)+pd.Timedelta(hours=23,minutes=59)).timestamp()*1000)}
        rows, charts, market = full_market.collect(run, previous_run, target, call, analyze, TZ, seed)
        indexrows = []
        for code in INDICES:
            try:
                found = call('meta', 'get_meta_tickers_search', {'q':code, 'asset_type':'a-share-index', 'limit':5})['data']['item']
                exact = [item for item in found if item['thscode'] == code]
                if len(exact) != 1:
                    raise ValueError('指数身份不唯一')
                body = call('a-share-index', 'get_a_share_index_prices_historical', {**common, 'thscode':code})
                if body['data'].get('thscode') != code or body['data'].get('interval') != '1d':
                    raise ValueError('指数响应口径不符')
                prices = normalize_prices(body, target)
                if prices.date.iloc[-1] != target:
                    raise ValueError('指数最新日线未到齐')
                row, chart = analyze(prices, code, exact[0]['name'], '同花顺指数')
                if row is None:
                    raise ValueError('指数预热不足')
                indexrows.append(row)
                charts[code] = chart
            except Exception as exc:
                errors.append(f'{code} 指数更新失败（{type(exc).__name__}）')

        pools={}
        for key,tool in [('limit_up','get_a_share_special_data_limit_up_pool'),('limit_break','get_a_share_special_data_limit_break_pool')]:
            try:
                items=[];page=1;total=None
                while True:
                    body=call('a-share',tool,{'date_ms':int(pd.Timestamp(target,tz=TZ).timestamp()*1000),'page':page,'size':200})
                    data=body['data'];pagination=data['pagination'];total=pagination['total'];items.extend(data['item'])
                    if page>=pagination['pages']:break
                    page+=1
                    if page>100:raise ValueError('分页超界')
                if len(items)!=total or len({x['thscode'] for x in items})!=len(items):raise ValueError('分页数量或唯一性不符')
                pools[key]={'date':target,'source':'同花顺','rows':items,'count':total}
            except Exception as exc:
                errors.append(key+'：'+type(exc).__name__);pools[key]=previous.get(key,{'date':None,'rows':[],'count':0});pools[key]={**pools[key],'update_failed':True}
        if not rows and not indexrows:raise ValueError('没有可发布的合格数据')
        rows.sort(key=lambda x:(x.get('date') or '', x['return20'] if x.get('return20') is not None else float('-inf')),reverse=True)
        indexrows.sort(key=lambda x:x['return20'],reverse=True)
        data={'run_id':run_id,'created_at':now().isoformat(),'target_date':target,'stocks':rows,'indices':indexrows,**pools,
              'calculation_version':VERSION,'errors':errors,'market':market,'index_roster':INDICES,
              'coverage':'沪深京A股日线由同花顺批量同步。股票以实际行情日期显示。',
              'rule':'OHLC等权均价，与3/5/10/20/27日收盘均线的等权均值比较；穿越转强/转弱。'}
        save(run/'dashboard.json',data)
        import zlib
        with sqlite3.connect(run/'charts.sqlite3') as chart_db:
            chart_db.execute('CREATE TABLE charts(code TEXT PRIMARY KEY, payload BLOB NOT NULL)')
            chart_db.executemany('INSERT INTO charts VALUES (?,?)', (
                (code,zlib.compress(json.dumps(bars,ensure_ascii=False,allow_nan=False).encode()))
                for code,bars in charts.items()
            ))
        chart_db.close()
        hashes = {}
        for artifact in sorted(run.iterdir()):
            if artifact.is_file():
                with artifact.open('rb') as handle:
                    hashes[artifact.name] = hashlib.file_digest(handle, 'sha256').hexdigest()
        save(run/'manifest.json', hashes)
        atomic(f/'active.json',{'run_id':run_id})
        status.update(state='partial' if errors else 'success',errors=errors,target_date=target,last_success_date=target if not errors else None,finished_at=now().isoformat())
        atomic(f/'status.json',status);save(run/'receipt.json',status);return status
    except Exception as exc:
        status.update(state='failed',error=type(exc).__name__,message=('更新失败，上一份已发布数据保留。'+str(exc) if type(exc) is ValueError and str(exc).startswith(('目标日全市场','批量文件','历史底库','日线','A股代码表')) else '更新失败，上一份已发布数据保留。'),finished_at=now().isoformat())
        atomic(f/'status.json',status);save(run/'receipt.json',status);return status
    finally:db.rollback();db.close()

def launch(root=ROOT):
    t=threading.Thread(target=update,args=(root,),daemon=True);t.start();return {'state':'queued'}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scheduled',action='store_true');parser.add_argument('--status',action='store_true');parser.add_argument('--seed',type=Path);args=parser.parse_args()
    result=snapshot() if args.status else update(scheduled=args.scheduled,seed=args.seed)
    print(json.dumps(result if not args.status else {k:v for k,v in result.items() if k not in ('stocks','indices','limit_up','limit_break')},ensure_ascii=False))
    if result.get('state') in ('failed','partial'):raise SystemExit(1)
