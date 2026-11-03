"""Versioned developmental index replay; no formal holdout or live orders."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import base64,io,json,hashlib,uuid,zipfile,re,threading
import numpy as np
import pandas as pd
from .paper_trading import signal, fingerprint
from .portfolio_execution import REQUIRED_FIELDS,run_portfolio_execution
from .evaluation_protocol import load_registry,content_hash
ROOT=Path(__file__).resolve().parents[1]/'certalpha_runs/index_backtests'
POOL=ThreadPoolExecutor(max_workers=1)
LOCK=threading.Lock()
def write(p,x):
 tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,default=str),encoding='utf8')
 tmp.replace(p)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def folder(ident):
 if not re.fullmatch(r'idx_[a-f0-9]{16}',str(ident)):raise ValueError('无效回测编号')
 p=ROOT/ident
 if not p.is_dir():raise ValueError('回测不存在')
 return p
def catalog():
 from . import csmar_loader as c
 return {'indices':[{'id':k,'name':c._UNIVERSE_LABEL[k],'code':v} for k,v in c._UNIVERSE_INDEX.items() if k!='all'], 'scope':'历史探索；仅支持已登记指数，完整性须逐区间预检'}
def config(body):
 ids={x['id'] for x in catalog()['indices']}
 if body.get('universe') not in ids:raise ValueError('指数尚未登记')
 a,b=pd.Timestamp(body['start']),pd.Timestamp(body['end'])
 if a.tzinfo or b.tzinfo or a!=a.normalize() or b!=b.normalize() or a>=b or (b-a).days>3660 or b>pd.Timestamp.today().normalize():raise ValueError('日期应为过去十年以内的有效区间')
 top=int(body.get('top_n',30));hold=int(body.get('rebalance_days',5));cap=float(body.get('capital_cny',1000000))
 if not 1<=top<=100 or not 1<=hold<=60 or not np.isfinite(cap) or not 10000<=cap<=1e9:raise ValueError('交易参数超出范围')
 expr=str(body.get('expression','')).strip()
 if not expr or len(expr)>2000:raise ValueError('请输入受限因子表达式')
 return {'universe':body['universe'],'start':str(a.date()),'end':str(b.date()),'expression':expr,'top_n':top,'rebalance_days':hold,'capital_cny':cap}
def package_fingerprint():
 return content_hash({str(p.relative_to(Path(__file__).parent)):sha(p) for p in sorted(Path(__file__).parent.rglob('*.py'))})
def submit(body):
 c=config(body);ROOT.mkdir(parents=True,exist_ok=True);ident='idx_'+uuid.uuid4().hex[:16];p=ROOT/ident;p.mkdir()
 write(p/'request.json',c);write(p/'status.json',{'status':'PREPARING','id':ident})
 POOL.submit(prepare,p,c);return {'id':ident,'status':'PREPARING'}
def prepare(p,c):
 try:
  from .pit_data import get_panel,get_corporate_actions
  start=pd.Timestamp(c['start']);end=pd.Timestamp(c['end'])
  data=get_panel(fields=sorted(REQUIRED_FIELDS|{'limit_status_known'}),universe=c['universe'],start=str((start-pd.Timedelta(days=550)).date()),end=c['end'],asof_rule='after_close',adjustment='csmar_total_return',availability_lag=0)
  panel=data.data; coverage=data.metadata['universe_coverage']; dates=panel.index[(panel.index>=start)&(panel.index<=end)]
  if len(dates)<2:raise ValueError('所选区间少于两个有行情的交易日')
  prev=panel.index[panel.index<dates[0]]
  if len(prev)<252:raise ValueError('起始日前不足252个预热交易日；请延后开始日期')
  member=panel['universe_member'].eq(True);rows=panel['has_market_row'].eq(True) if 'has_market_row' in panel.columns.get_level_values(0) else panel['close'].notna()
  detail=[];daily=[]; gaps=0; cov={r['date']:r for r in coverage.get('daily',[])}
  for day in dates:
   d=str(day.date());codes=member.columns[member.loc[day]];missing=[str(x) for x in codes if not rows.at[day,x]]
   gaps+=len(missing);r=cov.get(d,{})
   daily.append({'date':d,'members':len(codes),'expected':r.get('expected_members'),'missing_market_rows':len(missing),'missing_panel_codes':r.get('missing_panel_codes',[])})
   detail.extend({'date':d,'instrument':str(x),'has_market_row':bool(rows.at[day,x]),'gap_reason':'NONE' if rows.at[day,x] else 'MARKET_ROW_MISSING_UNRESOLVED'} for x in codes)
  reasons=[]
  if not coverage.get('membership_complete'):reasons.append('起始快照、逐日成员或事件完整性不足')
  if gaps:reasons.append(f'{gaps} 个成分日行情缺行尚未解释；不自动归因于停牌或退市')
  if coverage.get('market_columns_missing_for_entire_query'):reasons.append('存在整个查询区间均无行情的成分代码')
  scores=signal(panel,[{'expression':c['expression'],'weight':1.}])
  # The actual expression path is probed before execution; not a full-chain certificate.
  pd.testing.assert_frame_equal(scores.iloc[:-1],signal(panel.iloc[:-1],[{'expression':c['expression'],'weight':1.}]),check_exact=False,rtol=1e-10,atol=1e-12)
  run_dates=panel.index[(panel.index>=prev[-1])&(panel.index<=dates[-1])]
  if any(scores.loc[t].notna().sum()<c['top_n'] for t in run_dates[:-1:c['rebalance_days']]):reasons.append('一个或多个调仓信号日有效股票不足Top-K')
  from .index_backtest_package.cross_source import reconcile
  cross=reconcile(panel.loc[run_dates],p)
  if cross['status']!='PASS':reasons.append('CSMAR与RESSET交叉验证存在差异或缺失，请查看差异明细；未混合或替换行情')
  actions=get_corporate_actions(codes=panel['close'].columns,start=str(run_dates[0].date()),end=c['end'])['rows']
  panel.loc[run_dates].to_parquet(p/'panel.parquet');scores.loc[run_dates].to_parquet(p/'scores.parquet');write(p/'actions.json',actions);write(p/'registry.json',load_registry());write(p/'metadata.json',data.metadata)
  pd.DataFrame(detail).to_csv(p/'membership.csv',index=False,encoding='utf-8-sig')
  write(p/'daily.json',daily)
  files={n:sha(p/n) for n in ['panel.parquet','scores.parquet','actions.json','registry.json','metadata.json','membership.csv','daily.json','request.json','cross_source.json','cross_source_comparison.csv','resset_observations.csv']}
  contract={'schema':'index-exploration/v1','config':c,'files':files,'code_sha256':package_fingerprint(),'protocol':'portfolio_execution@6.0.0','independent_evaluation':False,'first_signal':str(run_dates[0].date()),'first_execution':str(dates[0].date()),'last_execution':str(dates[-1].date()),'cross_section':'formula runs on interval member-union; final ranks masked to daily members','calendar':'CSMAR observed dates; independent exchange-calendar completeness not certified'}
  write(p/'contract.json',contract)
  write(p/'status.json',{'id':p.name,'status':'BLOCKED' if reasons else 'READY','reasons':reasons,'daily':daily,'config':c,'cross_source':cross,'contract_sha256':sha(p/'contract.json'),'historical_publication_verified':coverage.get('historical_publication_verified',False),'first_execution':str(dates[0].date()),'last_execution':str(dates[-1].date())})
 except Exception as exc:write(p/'status.json',{'id':p.name,'status':'FAILED_PRECHECK','error':str(exc)})
def execute(ident,expected):
 p=folder(ident)
 with LOCK:
  status=read(p/'status.json')
  if status.get('cross_source',{}).get('status')!='PASS':raise ValueError('此运行尚未通过多源交叉验证，请重新预检')
  if status['status']!='READY' or expected!=sha(p/'contract.json'):raise ValueError('预检未通过、合同已变或已执行；请重新预检')
  status['status']='RUNNING';write(p/'status.json',status)
 POOL.submit(run,p,status);return status
def run(p,status):
 try:
  contract=read(p/'contract.json')
  def verify():
   if sha(p/'contract.json')!=status['contract_sha256'] or package_fingerprint()!=contract['code_sha256'] or any(sha(p/n)!=h for n,h in contract['files'].items()):raise ValueError('冻结代码或输入漂移')
  verify();panel=pd.read_parquet(p/'panel.parquet');panel.attrs['universe_coverage']=read(p/'metadata.json')['universe_coverage']
  c=contract['config'];result=run_portfolio_execution(pd.read_parquet(p/'scores.parquet'),panel,corporate_actions=read(p/'actions.json'),protocol_ref=contract['protocol'],protocol_registry_path=str(p/'registry.json'),top_n=c['top_n'],rebalance_days=c['rebalance_days'],capital_cny=c['capital_cny'],participation_rate=.01)
  verify();write(p/'result.json',result)
  for name in ['daily','orders','trades','positions','actions']:
   pd.DataFrame(result['trade_journal'].get(name,[])).to_csv(p/(name+'.csv'),index=False,encoding='utf-8-sig')
  status.update(status='COMPLETED',summary=result['summary']);write(p/'status.json',status)
 except Exception as exc:status.update(status='FAILED_EXECUTION',error=str(exc));write(p/'status.json',status)
def api(action,body):
 if action=='catalog':return catalog()
 if action=='history':
  return {'runs':[read(p) for p in sorted(ROOT.glob('idx_*/status.json'),key=lambda x:x.stat().st_mtime,reverse=True)[:30]]}
 if action=='prepare':return submit(body)
 p=folder(body['id'])
 if action=='status':return read(p/'status.json')
 if action=='execute':return execute(body['id'],body['contract_sha256'])
 if action=='differences':
  d=pd.read_csv(p/'cross_source_comparison.csv',dtype={'instrument':str});d=d[d.status.ne('MATCH')].head(100)
  return {'rows':json.loads(d.to_json(orient='records'))}
 if action=='members':
  d=pd.read_csv(p/'membership.csv',dtype={'instrument':str});return {'rows':d[d.date.eq(body['date'])].to_dict('records')}
 if action=='export':
  b=io.BytesIO()
  with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
   for name in ['request.json','contract.json','status.json','metadata.json','membership.csv','daily.json','result.json','daily.csv','orders.csv','trades.csv','positions.csv','actions.csv','cross_source.json','cross_source_comparison.csv','resset_observations.csv','supplement_comparison.csv','supplement_observations.csv','supplement_evidence.zip','fill_audit.json']:
    if (p/name).exists():z.write(p/name,name)
  return {'filename':p.name+'.zip','base64':base64.b64encode(b.getvalue()).decode()}
 raise ValueError('未知操作')
