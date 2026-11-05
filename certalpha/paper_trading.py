"""Append-only daily paper accounts. No broker, no formal holdout access."""
from __future__ import annotations
import io, json, hashlib, sqlite3, uuid, ast
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from .evaluation_protocol import content_hash, get_protocol, load_registry
from .portfolio_execution import REQUIRED_FIELDS, run_portfolio_execution
from .kelly import KellyConfig, allocate_timing, run_kelly_execution
from .kelly_hmm import filtered_trend_probability

ROOT=Path(__file__).resolve().parents[1]

def now(): return datetime.now(ZoneInfo('Asia/Shanghai'))
def pack(panel):
    b=io.BytesIO(); panel.to_parquet(b); return b.getvalue()
def unpack(raw): return pd.read_parquet(io.BytesIO(raw))
def fingerprint():
    return content_hash({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'certalpha').glob('*.py'))})

def signal(panel, factors):
    from .orchestrator import compile_expression
    from .spec import FactorSpec, LabelSpec, Source
    member=panel['universe_member'].eq(True)
    total=pd.DataFrame(0.,index=panel.index,columns=member.columns); valid=member.copy()
    for f in factors:
        tree=ast.parse(f['expression'],mode='eval')
        if sum(1 for _ in ast.walk(tree))>150: raise ValueError('公式过长')
        for n in ast.walk(tree):
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ('delay','ts_delta','ts_mean','ts_std','ts_sum','ts_min','ts_max','ts_rank'):
                if len(n.args)<2 or not isinstance(n.args[-1],ast.Constant) or type(n.args[-1].value)!=int or not 1<=n.args[-1].value<=252:
                    raise ValueError('时间窗口必须为1—252的常量，禁止未来位移')
        spec=FactorSpec(factor_id='paper',hypothesis='',economic_rationale='',expression=f['expression'],params={},label=LabelSpec(horizon=5),source=Source(kb_docs=['paper']))
        values=compile_expression(spec,panel)(panel)
        if not isinstance(values,pd.DataFrame) or not values.index.equals(panel.index) or not values.columns.equals(member.columns):
            raise ValueError('公式输出轴不匹配')
        values=values.where(member).replace([np.inf,-np.inf],np.nan)
        valid &= values.notna(); total += (values.rank(axis=1,pct=True)*2-1).fillna(0)*f['weight']
    return total.where(valid)

class PaperTrading:
    def __init__(self,path=None):
        self.path=Path(path or ROOT/'certalpha_runs/paper_trading/accounts.sqlite3')
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.db() as db:
            db.executescript('''CREATE TABLE IF NOT EXISTS accounts(id TEXT PRIMARY KEY, contract TEXT NOT NULL, status TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events(account TEXT, seq INTEGER, day TEXT, body TEXT, panel BLOB, scores BLOB, PRIMARY KEY(account,seq), UNIQUE(account,day));
            CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, account TEXT, at TEXT, action TEXT, detail TEXT);
            CREATE TRIGGER IF NOT EXISTS no_event_update BEFORE UPDATE ON events BEGIN SELECT RAISE(ABORT,'immutable event'); END;
            CREATE TRIGGER IF NOT EXISTS no_event_delete BEFORE DELETE ON events BEGIN SELECT RAISE(ABORT,'immutable event'); END;
            CREATE TRIGGER IF NOT EXISTS no_contract_update BEFORE UPDATE OF contract ON accounts BEGIN SELECT RAISE(ABORT,'immutable contract'); END;''')
    def db(self):
        db=sqlite3.connect(self.path,timeout=1); db.row_factory=sqlite3.Row; return db
    def audit(self,db,ident,action,detail):
        db.execute('INSERT INTO audit(account,at,action,detail) VALUES(?,?,?,?)',(ident,now().isoformat(),action,detail))
    def create(self,config,panel,actions):
        config=dict(config); factors=config.get('factors') or []
        sizing = config.get('sizing', 'equal')
        if sizing not in ('equal', 'kelly'):
            raise ValueError('未知仓位方式')
        kelly = None
        if sizing == 'kelly':
            supplied = config.get('kelly') or {}
            if not isinstance(supplied, dict) or set(supplied) - {'fraction', 'lookback', 'min_samples', 'max_exposure', 'max_weight', 'hmm_enabled', 'hmm_lookback', 'hmm_min_samples', 'hmm_method'}:
                raise ValueError('未知凯利参数')
            hmm_enabled = supplied.get('hmm_enabled', False)
            hmm_lookback = supplied.get('hmm_lookback', 60)
            hmm_min_samples = supplied.get('hmm_min_samples', 30)
            hmm_method = supplied.get('hmm_method', 'exact')
            if (type(hmm_enabled) is not bool or type(hmm_lookback) is not int
                    or type(hmm_min_samples) is not int
                    or not 20 <= hmm_min_samples <= hmm_lookback <= 252
                    or hmm_method not in ('exact', 'pf')
                    or (hmm_method == 'pf' and not hmm_enabled)):
                raise ValueError('HMM 参数非法')
            kelly_config = KellyConfig(fraction=supplied.get('fraction', .1),
                lookback=supplied.get('lookback', 10), min_samples=supplied.get('min_samples', 10),
                max_exposure=supplied.get('max_exposure', .25),
                max_weight=supplied.get('max_weight', .05))
            kelly_config.validate()
            kelly = {'fraction': kelly_config.fraction, 'lookback': kelly_config.lookback,
                     'min_samples': kelly_config.min_samples, 'max_exposure': kelly_config.max_exposure,
                     'max_weight': kelly_config.max_weight, 'hmm_enabled': hmm_enabled,
                     'hmm_lookback': hmm_lookback, 'hmm_min_samples': hmm_min_samples}
            if hmm_method == 'pf':
                from dataclasses import asdict
                from .regime_particle_filter import PFConfig
                kelly['hmm_method'] = 'pf'
                kelly['hmm_pf'] = asdict(PFConfig())
        if config.get('rights_events'):
            from .rights_settlement import RightsSettlement
            RightsSettlement(config['rights_events'], str(panel.index[0].date()))
            if any(r not in actions for r in config['rights_events']):
                raise ValueError('configured rights events missing from input')
        if not 1<=len(factors)<=10: raise ValueError('需要1—10个因子')
        factors=[{'expression':str(f['expression']).strip(),'weight':float(f.get('weight',1))} for f in factors]
        if not all(np.isfinite(f['weight']) for f in factors) or sum(abs(f['weight']) for f in factors)==0: raise ValueError('权重非法')
        denom=sum(abs(f['weight']) for f in factors)
        for f in factors: f['weight']/=denom
        hold=int(config.get('rebalance_days',5)); top=int(config.get('top_n',30)); capital=float(config.get('capital_cny',1000000)); participation=float(config.get('participation_rate',.01))
        if not 1<=hold<=60 or not 1<=top<=100 or not np.isfinite(capital) or capital<10000 or not 0<participation<=.1: raise ValueError('交易参数超出范围')
        if panel.empty or panel.index.has_duplicates or not panel.index.is_monotonic_increasing or panel.columns.has_duplicates: raise ValueError('日期或证券重复/乱序')
        warmup=((60+hold-1)//hold)*hold
        if len(panel)<warmup+2: raise ValueError('至少需要预热60会话及额外截断检查数据')
        if panel.index[-1].date()>now().date(): raise ValueError('不能导入未来日期')
        ref='portfolio_execution@6.0.0'; protocol=get_protocol(ref)
        # Detect full-sample transformations before publishing an account.
        scores=signal(panel,factors); truncated=signal(panel.iloc[:-1],factors)
        pd.testing.assert_frame_equal(scores.iloc[:-1],truncated,check_exact=False,rtol=1e-10,atol=1e-12)
        if scores.iloc[-1].notna().sum()<top: raise ValueError('有效信号少于Top-K，拒绝隐式集中持仓')
        ident='paper_'+uuid.uuid4().hex[:16]; created=now().isoformat()
        contract={'schema':'paper-trading/v1','id':ident,'name':str(config.get('name','模拟策略'))[:100], 'created_at':created,
            'anchor':str(panel.index[-1].date()),'history_start':str(panel.index[0].date()),'warmup_sessions':warmup,
            'rights_events':config.get('rights_events', []),
            'factors':factors,'universe':config.get('universe','hs300'),'data_source':'CSMAR','frozen_codes':list(panel['close'].columns),
            'protocol_ref':ref,'protocol':protocol,'registry':load_registry(),'code_sha256':fingerprint(),
            'execution':{'top_n':top,'rebalance_days':hold,'capital_cny':capital,'participation_rate':participation},
            'sizing': sizing, 'kelly': kelly,
            'independent_evaluation':False,'claim_boundary':'冻结后逐日观察；非确证合同、非全链无前视认证，日线模拟非实盘成交。',
            'known_limits':['固定证券列，新增证券需新建账户；指数成员仍按日掩码','依赖本地CSMAR更新，不自动购买或抓取行情','回补旧日期标记历史追赶，不计前向天数','采用既有日线成交模型，不代表真实开盘成交']}
        contract['sha256']=content_hash(contract)
        body={'day':contract['anchor'],'at':created,'mode':'INITIALIZED','net_return':0.,'equity_cny':capital,'journal':None,'actions':actions,'previous_hash':None}
        raw=pack(panel); saved=scores.copy()*np.nan; saved.iloc[-1]=scores.iloc[-1]
        body.update(panel_sha256=hashlib.sha256(raw).hexdigest(),scores_sha256=hashlib.sha256(pack(saved)).hexdigest())
        body['hash']=content_hash(body)
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('INSERT INTO accounts VALUES(?,?,?)',(ident,json.dumps(contract,ensure_ascii=False),'WAITING_DATA'))
            db.execute('INSERT INTO events VALUES(?,?,?,?,?,?)',(ident,0,body['day'],json.dumps(body),raw,pack(saved)))
            self.audit(db,ident,'CREATE',contract['sha256'])
        return self.detail(ident)
    def detail(self,ident):
        with self.db() as db:
            a=db.execute('SELECT * FROM accounts WHERE id=?',(ident,)).fetchone()
            if not a: raise ValueError('模拟账户不存在')
            events=[json.loads(r[0]) for r in db.execute('SELECT body FROM events WHERE account=? ORDER BY seq',(ident,))]
        c=json.loads(a['contract']); prev=None
        if c['sha256']!=content_hash({k:v for k,v in c.items() if k!='sha256'}): raise ValueError('合同摘要不符')
        for e in events:
            if e['previous_hash']!=prev or e['hash']!=content_hash({k:v for k,v in e.items() if k!='hash'}): raise ValueError('事件哈希链损坏')
            prev=e['hash']
        matches=fingerprint()==c['code_sha256']
        return {'contract':c,'status':a['status'] if matches else 'BLOCKED_CODE_DRIFT','code_binding_matches':matches,'events':events,'forward_days':sum(e['mode']=='FORWARD_OBSERVATION' for e in events),'last':events[-1]}
    def listing(self):
        with self.db() as db: ids=[r[0] for r in db.execute('SELECT id FROM accounts ORDER BY rowid DESC')]
        return [{'id':i,'name':(d:=self.detail(i))['contract']['name'],'status':d['status'],'last_day':d['last']['day'],'equity_cny':d['last']['equity_cny'],'forward_days':d['forward_days']} for i in ids]
    def advance(self,ident,panel,actions):
        try:
            return self._advance(ident,panel,actions)
        except Exception as e:
            with self.db() as db: self.audit(db,ident,'ADVANCE_REJECTED',str(e)[:500])
            raise
    def _advance(self,ident,panel,actions):
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE'); a=db.execute('SELECT * FROM accounts WHERE id=?',(ident,)).fetchone()
            if not a: raise ValueError('模拟账户不存在')
            if a['status']=='PAUSED': raise ValueError('账户已暂停')
            c=json.loads(a['contract'])
            self.detail(ident)
            if fingerprint()!=c['code_sha256']: raise ValueError('运行代码已变，需新建冻结策略，禁止原地改参数')
            last=db.execute('SELECT * FROM events WHERE account=? ORDER BY seq DESC LIMIT 1',(ident,)).fetchone()
            prev=json.loads(last['body']); old=unpack(last['panel']); saved=unpack(last['scores'])
            if hashlib.sha256(last['panel']).hexdigest()!=prev['panel_sha256'] or hashlib.sha256(last['scores']).hexdigest()!=prev['scores_sha256']: raise ValueError('输入快照损坏')
            if panel.index.has_duplicates or not panel.index.is_monotonic_increasing or panel.columns.has_duplicates: raise ValueError('输入日期或证券重复/乱序')
            if panel.index[-1].date()>now().date(): raise ValueError('不能处理未来日期')
            panel=panel.reindex(columns=old.columns)
            if not old.index.isin(panel.index).all(): raise ValueError('历史日期缺失')
            pd.testing.assert_frame_equal(old,panel.loc[old.index],check_dtype=False,check_exact=True)
            canonical=lambda rows:sorted(content_hash(x) for x in rows if (x.get('record_date','') if x.get('kind') == 'RIGHTS_ISSUE' else x.get('ex_date',''))<=prev['day'])
            if canonical(actions)!=canonical(prev['actions']): raise ValueError('历史公司行动发生修订')
            fresh=panel.index[panel.index>old.index[-1]][:5]
            if not len(fresh):
                self.audit(db,ident,'NO_NEW_DATA',prev['day']); return {'status':'WAITING_DATA','advanced':0}
            registry=self.path.parent/(ident+'_registry.json')
            if registry.exists():
                if json.loads(registry.read_text(encoding='utf-8'))!=c['registry']: raise ValueError('协议快照漂移')
            else:
                with registry.open('x',encoding='utf-8') as f: json.dump(c['registry'],f)
            seq=last['seq']; advanced=0
            for day in fresh:
                prefix=panel.loc[:day]; computed=signal(prefix,c['factors'])
                stored=saved.loc[pd.Timestamp(c['anchor']):]
                pd.testing.assert_frame_equal(computed.reindex_like(stored),stored,check_exact=False,rtol=1e-10,atol=1e-12)
                if computed.iloc[-1].notna().sum()<c['execution']['top_n']: raise ValueError('当日有效信号不足Top-K，暂停推进')
                # Today's score is generated after executing yesterday's orders.
                saved=saved.reindex(prefix.index); saved.loc[day]=computed.loc[day]
                start=prefix.index.get_loc(pd.Timestamp(c['anchor']))-c['warmup_sessions']
                run_panel=prefix.iloc[start:]; run_scores=saved.reindex(run_panel.index)
                relevant=[x for x in actions if (x.get('record_date','') if x.get('kind') == 'RIGHTS_ISSUE' else x.get('ex_date',''))<=str(day.date())]
                execution_args = dict(corporate_actions=relevant, protocol_ref=c['protocol_ref'],
                                      protocol_registry_path=str(registry), **c['execution'])
                if c.get('sizing') == 'kelly':
                    # A shadow equal-weight account supplies net returns even when the
                    # Kelly account is in cash. Its own signals use only each date's data.
                    reference_scores = signal(run_panel, c['factors'])
                    reference = run_portfolio_execution(reference_scores, run_panel, **execution_args)
                    rows = reference['trade_journal']['daily']
                    equities = pd.Series({pd.Timestamp(r['date']): r['equity_cents']
                                          for r in rows if r.get('phase') != 'initial'}, dtype=float)
                    reference_returns = equities.pct_change().dropna()
                    # Include the first execution day against initial capital.
                    first = equities.index[0]
                    reference_returns.loc[first] = equities.loc[first] / (c['execution']['capital_cny'] * 100) - 1
                    reference_returns = reference_returns.sort_index()
                    decisions = []
                    k = c['kelly']
                    cfg = KellyConfig(fraction=k['fraction'], lookback=k['lookback'],
                                      min_samples=k['min_samples'], max_exposure=k['max_exposure'],
                                      max_weight=1.)
                    for signal_day in run_panel.index[::c['execution']['rebalance_days']]:
                        prior_returns = reference_returns.loc[reference_returns.index <= signal_day]
                        trend = None
                        regime = None
                        active_signal = signal_day >= pd.Timestamp(c['anchor'])
                        if k['hmm_enabled'] and active_signal:
                            regime = filtered_trend_probability(prior_returns, asof=signal_day,
                                lookback=k['hmm_lookback'], min_samples=k['hmm_min_samples'],
                                method=k.get('hmm_method', 'exact'))
                            trend = regime['probability']
                        timing = allocate_timing(prior_returns.to_frame('strategy'), asof=signal_day,
                                                 config=cfg, trend_probability=trend,
                                                 regime_asof=signal_day if trend is not None else None)
                        ranked = reference_scores.loc[signal_day].dropna().sort_values(ascending=False, kind='stable').head(c['execution']['top_n']) if active_signal else pd.Series(dtype=float)
                        if active_signal and len(ranked) < c['execution']['top_n']:
                            raise ValueError('凯利参考账户有效信号不足Top-K')
                        exposure = timing['weights']['strategy']
                        timing['execution_weights'] = {str(code): min(exposure / len(ranked), k['max_weight']) for code in ranked.index}
                        timing['execution_cash_weight'] = 1 - sum(timing['execution_weights'].values())
                        timing['diagnostics']['hmm'] = regime
                        timing['sha256'] = content_hash({key: value for key, value in timing.items() if key != 'sha256'})
                        decisions.append(timing)
                    result = run_kelly_execution(run_scores, run_panel, decisions=decisions, **execution_args)
                else:
                    result=run_portfolio_execution(run_scores,run_panel,**execution_args)
                j=result['trade_journal']
                if prev['journal']:
                    for table in ['daily','positions','trades','orders','actions']:
                        if table in prev['journal']:
                            past=[r for r in j.get(table,[]) if r.get('date','')<=prev['day']]
                            prior=prev['journal'][table]
                            # Prediction identity is a prefix hash; compare actual financial decisions.
                            clean=lambda rows:[{k:v for k,v in r.items() if k not in ('prediction_hash',)} for r in rows]
                            if clean(past)!=clean(prior): raise ValueError('历史账本发生变化: '+table)
                at=now().isoformat(); previous_signal_at=pd.Timestamp(prev['at'])
                mode='FORWARD_OBSERVATION' if day.date()>previous_signal_at.date() and advanced==0 else 'HISTORICAL_CATCHUP'
                raw=pack(prefix); sr=pack(saved)
                body={'day':str(day.date()),'at':at,'mode':mode,'previous_hash':prev['hash'],'panel_sha256':hashlib.sha256(raw).hexdigest(),
                    'scores_sha256':hashlib.sha256(sr).hexdigest(),'journal':j,'actions':relevant,
                    'equity_cny':j['daily'][-1]['equity_cents']/100,'net_return':result['summary']['net_return'],
                    'summary':result['summary'],'analytics':result.get('analytics'),'signal':{str(k):float(v) for k,v in computed.iloc[-1].dropna().items()}}
                if c.get('sizing') == 'kelly':
                    body['kelly_decision'] = decisions[(len(run_panel)-2)//c['execution']['rebalance_days']]
                body['hash']=content_hash(body); seq+=1; advanced+=1
                db.execute('INSERT INTO events VALUES(?,?,?,?,?,?)',(ident,seq,body['day'],json.dumps(body,allow_nan=False),raw,sr)); prev=body
            db.execute('UPDATE accounts SET status=? WHERE id=?',('OBSERVING',ident)); self.audit(db,ident,'ADVANCE',str(advanced))
        return {'status':'OBSERVING','advanced':advanced}

def query(config,end):
    from .pit_data import get_panel, get_corporate_actions
    p=get_panel(fields=sorted(REQUIRED_FIELDS|{'limit_status_known'}),universe=config.get('universe','hs300'),start=config['history_start'],end=end,
        asof_rule='after_close',adjustment='csmar_total_return',availability_lag=0)
    actions=get_corporate_actions(codes=p.data['close'].columns,start=config['history_start'],end=end)
    rights = config.get('rights_events', [])
    from .rights_settlement import RightsSettlement
    RightsSettlement(rights, config['history_start'])
    if any(r['instrument'] not in p.data['close'].columns for r in rights):
        raise ValueError('rights instrument outside account panel')
    return p.data, actions['rows'] + rights

def api_request(method,ident,body=None):
    store=PaperTrading(); body=body or {}
    if method=='list': return {'accounts':store.listing()}
    if method=='detail':
        result=store.detail(ident)
        # API sends daily summaries, not all cumulative journals N times.
        last=result['last'].copy(); journal=last.get('journal')
        if journal:
            last['journal']={k:[r for r in journal.get(k,[]) if r.get('date')==last['day']] for k in ('positions','trades','orders','daily')}
        result['events']=[{k:e[k] for k in ('day','at','mode','equity_cny','net_return','hash')} for e in result['events']]
        result['last']=last
        return result
    if method=='create':
        end=(pd.Timestamp(now().date())-pd.Timedelta(days=1 if now().hour<18 else 0)).date().isoformat()
        start=str(body.get('history_start') or (pd.Timestamp(end)-pd.Timedelta(days=500)).date().isoformat())
        if pd.Timestamp(start)>=pd.Timestamp(end) or (pd.Timestamp(end)-pd.Timestamp(start)).days>3653: raise ValueError('预热起始日期应早于当前数据日且不超过10年')
        config={**body,'history_start':start}; panel,actions=query(config,end)
        return store.create(config,panel,actions)
    if method=='advance':
        config=store.detail(ident)['contract']
        end=(pd.Timestamp(now().date())-pd.Timedelta(days=1 if now().hour<18 else 0)).date().isoformat()
        panel,actions=query(config,end)
        return store.advance(ident,panel,actions)
    raise ValueError('未知模拟交易动作')
