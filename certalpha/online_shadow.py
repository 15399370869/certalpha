"""Prospective shadow research service. No broker or formal evidence admission."""
from __future__ import annotations
import ast
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression


def now():
    return datetime.now(timezone.utc).isoformat()


def stamp(value):
    t = pd.Timestamp(value)
    if t.tz is None or pd.isna(t):
        raise ValueError('aware timestamp required')
    return t


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def code_hash():
    root=Path(__file__).resolve().parent
    names=['online_shadow.py','factor_search/candidate.py','factor_search/canonicalize.py','factor_search/static_checks.py','factor_search/theory_policy.py']
    import sklearn,sys
    return digest({'files':{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names},
                   'runtime':[sys.version,np.__version__,pd.__version__,sklearn.__version__]})


def features(close):
    """Fixed causal price features; adjustment consistency is input contract's duty."""
    if close.empty or close.index.has_duplicates or close.columns.has_duplicates or not close.index.is_monotonic_increasing:
        raise ValueError('invalid market axes')
    if (close <= 0).any().any() or np.isinf(close.to_numpy()).any():
        raise ValueError('invalid prices')
    ret = close.pct_change(fill_method=None)
    return {'mom5': close / close.shift(5) - 1,
            'mom20': close / close.shift(20) - 1,
            'vol20': ret.rolling(20, min_periods=20).std()}


def matrix(close):
    parts = features(close)
    return pd.DataFrame({key: frame.stack() for key, frame in parts.items()}).dropna()


def frame_hash(frame):
    return hashlib.sha256(frame.to_json(orient='split', date_format='iso', double_precision=15).encode()).hexdigest()


def fit_stock(close, cutoff, *, horizon=5, alpha=1.0):
    """Everything, including label maturation, is clipped BEFORE fitting."""
    if horizon != 5 or alpha != 1.0:
        raise ValueError('v1 fixes horizon=5 and alpha=1; change protocol for tuning')
    panel = close.loc[:pd.Timestamp(cutoff)].copy()
    if len(panel) < 60:
        raise ValueError('need 60 observed sessions')
    x = matrix(panel)
    y = (panel.shift(-horizon) / panel - 1).stack().rename('y')
    data = x.join(y).dropna()
    if len(data) < 100:
        raise ValueError('insufficient matured stock observations')
    cols = list(x.columns)
    mu = data[cols].mean(); scale = data[cols].std(ddof=0).replace(0, 1)
    model = Ridge(alpha=alpha).fit((data[cols] - mu) / scale, data.y)
    result = {'kind':'STOCK_RIDGE_SHADOW', 'created_at':now(), 'training_cutoff':str(panel.index[-1].date()),
              'last_training_signal':str(data.index.get_level_values(0).max().date()),
              'label_horizon':horizon, 'alpha':alpha, 'features':cols, 'mean':mu.tolist(),
              'scale':scale.tolist(), 'coef':model.coef_.tolist(), 'intercept':float(model.intercept_),
              'training_rows':len(data), 'training_data_sha256':frame_hash(panel), 'code_sha256':code_hash(),
              'universe':list(panel.columns), 'feature_policy':'causal close mom5/mom20/vol20; drop incomplete rows',
              'effectiveness':'NOT_ESTABLISHED', 'production_use_allowed':False}
    return result


def stock_predict(model, close):
    if model['code_sha256'] != code_hash():
        raise ValueError('model execution code drift')
    if list(close.columns) != model['universe']:
        raise ValueError('universe drift')
    if close.index[-1] <= pd.Timestamp(model['training_cutoff']):
        raise ValueError('prediction must follow training cutoff')
    if frame_hash(close.loc[:model['training_cutoff']]) != model['training_data_sha256']:
        raise ValueError('training history revised or incomplete')
    x = matrix(close)
    day = close.index[-1]
    if day not in x.index.get_level_values(0):
        raise ValueError('no complete latest features')
    x = x.xs(day).reindex(columns=model['features'])
    score = ((x.to_numpy() - np.array(model['mean'])) / np.array(model['scale'])) @ np.array(model['coef']) + model['intercept']
    return {str(k):float(v) for k,v in zip(x.index, score)}


class ShadowService:
    """Single-machine transactional registry with append-only facts and hash chain."""
    def __init__(self, path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.db() as db:
            db.executescript('''PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS facts(kind TEXT, ident TEXT, body TEXT NOT NULL, PRIMARY KEY(kind,ident));
            CREATE TABLE IF NOT EXISTS audit(seq INTEGER PRIMARY KEY, body TEXT NOT NULL, hash TEXT NOT NULL);
            CREATE TRIGGER IF NOT EXISTS immutable_fact_update BEFORE UPDATE ON facts BEGIN SELECT RAISE(ABORT,'immutable fact'); END;
            CREATE TRIGGER IF NOT EXISTS immutable_fact_delete BEFORE DELETE ON facts BEGIN SELECT RAISE(ABORT,'immutable fact'); END;
            CREATE TRIGGER IF NOT EXISTS immutable_audit_update BEFORE UPDATE ON audit BEGIN SELECT RAISE(ABORT,'immutable audit'); END;
            CREATE TRIGGER IF NOT EXISTS immutable_audit_delete BEFORE DELETE ON audit BEGIN SELECT RAISE(ABORT,'immutable audit'); END;''')

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=30); db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def _put(self, db, kind, ident, body):
        raw = encode(body)
        old = db.execute('SELECT body FROM facts WHERE kind=? AND ident=?',(kind,ident)).fetchone()
        if old:
            if old['body'] != raw:
                raise ValueError('conflicting duplicate '+kind+'/'+ident)
            return
        previous = db.execute('SELECT hash FROM audit ORDER BY seq DESC LIMIT 1').fetchone()
        event = {'at':now(),'kind':kind,'ident':ident,'body_sha256':digest(body),'previous':previous['hash'] if previous else None}
        db.execute('INSERT INTO facts VALUES(?,?,?)',(kind,ident,raw))
        db.execute('INSERT INTO audit(body,hash) VALUES(?,?)',(encode(event),digest(event)))

    def get(self, kind, ident):
        with self.db() as db:
            row = db.execute('SELECT body FROM facts WHERE kind=? AND ident=?',(kind,ident)).fetchone()
        if not row: raise ValueError('missing '+kind+'/'+ident)
        return json.loads(row['body'])

    def all(self, kind):
        with self.db() as db:
            return [(r['ident'],json.loads(r['body'])) for r in db.execute('SELECT ident,body FROM facts WHERE kind=? ORDER BY ident',(kind,))]

    def freeze(self, ident, config):
        if config.get('scope') != 'SHADOW_ONLY' or config.get('daily_market_assumption') != 'AKSHARE_DAILY_AVAILABLE':
            raise ValueError('explicit shadow scope and data assumption required')
        if config.get('outcome_horizon_sessions') != 20 or config.get('minimum_training_candidates',0) < 100:
            raise ValueError('v1 requires 20-session outcomes and >=100 training candidates')
        required = {'rankic_min','worst_block_ic_min','turnover_max'}
        if set(config.get('outcome_thresholds',{})) != required:
            raise ValueError('freeze all outcome thresholds')
        encode(config)
        contract = {**config,'created_at':now(),'code_sha256':code_hash(),'production_use_allowed':False}
        if config.get('calendar_status')=='VERIFIED_INPUT':
            raw=Path(config['calendar_file']).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=config['calendar_sha256']:raise ValueError('calendar bytes mismatch')
            calendar=json.loads(raw)
            dates=calendar['dates']
            if not calendar.get('source') or not dates or dates!=sorted(set(dates)) or any(str(pd.Timestamp(d).date())!=d for d in dates):raise ValueError('invalid bound calendar')
            contract['calendar_dates']=dates
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE');self._put(db,'contract',ident,contract)
        return contract

    def contract(self, ident):
        c = self.get('contract',ident)
        if c['code_sha256'] != code_hash():raise ValueError('contract code drift; create new version')
        return c

    def register_model(self, ident, model):
        if model.get('production_use_allowed') is not False or model.get('code_sha256') != code_hash():
            raise ValueError('invalid shadow model binding')
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE');self._put(db,'model',ident,model)
        return digest(model)

    def daily(self, ident, model_id, close, *, available_at, source='AKSHARE_ASSUMED'):
        self.contract(ident); model = self.get('model',model_id)
        if stamp(available_at) > stamp(now()):raise ValueError('data not yet available')
        day = str(close.index[-1].date())
        if stamp(available_at) < stamp(day+'T15:00:00+08:00'):raise ValueError('EOD data not available before close')
        key = ident+'/'+model_id+'/'+day
        for _,old in self.all('prediction'):
            if old['contract_id']==ident and old['model_id']==model_id:
                if old['day']>day:raise ValueError('cannot insert earlier prediction after later day')
                if old['day']<day and frame_hash(close.loc[:old['day']])!=old['input_sha256']:
                    raise ValueError('previous daily input changed or missing')
        scores = stock_predict(model,close)
        # Recording an old day now is retrospective catch-up, never prospective.
        mode = 'FORWARD_SHADOW' if day == str(stamp(now()).tz_convert('Asia/Shanghai').date()) and stamp(model['created_at']) < stamp(day+'T00:00:00+08:00') else 'HISTORICAL_CATCHUP'
        body = {'contract_id':ident,'model_id':model_id,'model_sha256':digest(model),'day':day,
                'input_sha256':frame_hash(close),'available_at':available_at,'source':source,
                'scores':scores,'mode':mode,'production_use_allowed':False}
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE');self._put(db,'prediction',key,body)
        return body

    def propose(self, contract_id, candidate):
        contract=self.contract(contract_id)
        required = {'candidate_id','expression','similarity_cluster','parent_candidates','generation_method','economic_hypothesis_id','evaluation_sessions'}
        if set(candidate) != required:raise ValueError('candidate fields must match contract; no future metrics permitted')
        if len(candidate['expression'])>10000:raise ValueError('candidate expression too long')
        tree = ast.parse(candidate['expression'],mode='eval')
        nodes = list(ast.walk(tree))
        if len(nodes)>150:raise ValueError('candidate AST budget exceeded')
        sessions = candidate['evaluation_sessions']
        today = str(stamp(now()).tz_convert('Asia/Shanghai').date())
        if len(sessions)!=20 or sessions!=sorted(set(sessions)) or sessions[0]<=today:
            raise ValueError('register exactly 20 future sessions before evaluation')
        if any(str(pd.Timestamp(d).date())!=d for d in sessions):raise ValueError('invalid session date')
        if contract.get('calendar_status')=='VERIFIED_INPUT':
            expected=[d for d in contract['calendar_dates'] if d>=sessions[0]][:20]
            if sessions!=expected:raise ValueError('evaluation must use consecutive bound trading sessions')
        from .factor_search.candidate import similarity_cluster_for
        computed_cluster=similarity_cluster_for(candidate['expression'])
        if candidate['similarity_cluster']!=computed_cluster:raise ValueError('use canonical computed similarity cluster')
        for parent in candidate['parent_candidates']:
            self.get('proposal',contract_id+'/'+parent)
        x = [len(nodes),sum(isinstance(n,ast.Call) for n in nodes),sum(isinstance(n,ast.Constant) for n in nodes),len(candidate['parent_candidates'])]
        body = {**candidate,'contract_id':contract_id,'recorded_at':now(),'features':x,
                'feature_schema':['node_count','call_count','constant_count','parent_count'],
                'phase':'PROPOSED','note':'Syntax features do not certify DSL or economic validity'}
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE');self._put(db,'proposal',contract_id+'/'+candidate['candidate_id'],body)
        return body

    def outcome(self, contract_id, candidate_id, record):
        contract = self.contract(contract_id)
        proposal = self.get('proposal',contract_id+'/'+candidate_id)
        if set(record) != {'status','daily_rankic','turnover','evidence_file','evidence_sha256','label_available_at'}:
            raise ValueError('invalid outcome schema')
        raw = Path(record['evidence_file']).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=record['evidence_sha256']:raise ValueError('outcome evidence changed')
        if json.loads(raw) != {k:v for k,v in record.items() if k not in ('evidence_file','evidence_sha256')}:
            raise ValueError('outcome payload not bound to evidence')
        at = stamp(record['label_available_at'])
        if at>stamp(now()) or at<stamp(proposal['evaluation_sessions'][-1]+'T15:00:00+08:00'):
            raise ValueError('outcome immature or backdated')
        if record['status'] not in ('ECONOMIC_EVALUATED','ENGINEERING_REJECTED'):raise ValueError('unknown outcome')
        label = None
        if record['status']=='ECONOMIC_EVALUATED':
            if contract.get('calendar_status')!='VERIFIED_INPUT':raise ValueError('verified calendar required for economic label')
            if sorted(record['daily_rankic']) != proposal['evaluation_sessions']:raise ValueError('missing or extra evaluation sessions')
            vals=np.array([record['daily_rankic'][d] for d in proposal['evaluation_sessions']],dtype=float)
            turnover=float(record['turnover'])
            if not np.isfinite(vals).all() or not np.isfinite(turnover) or turnover<0:raise ValueError('invalid economic metrics')
            t=contract['outcome_thresholds']
            label=int(vals.mean()>=t['rankic_min'] and min(x.mean() for x in np.array_split(vals,4))>=t['worst_block_ic_min'] and turnover<=t['turnover_max'])
        elif record['daily_rankic'] or record['turnover'] is not None:
            raise ValueError('engineering failures have no fabricated economic series')
        body={**record,'label':label,'recorded_at':now(),'proposal_sha256':digest(proposal),'contract_id':contract_id}
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE');self._put(db,'outcome',contract_id+'/'+candidate_id,body)
        return body

    def train_candidate(self, contract_id, model_id):
        c=self.contract(contract_id); rows=[];seen=set()
        outcomes=dict(self.all('outcome'))
        for key,p in sorted(self.all('proposal'),key=lambda pair:pair[1]['recorded_at']):
            o=outcomes.get(key)
            if p['contract_id']!=contract_id or not o or o['label'] is None:continue
            if p['similarity_cluster'] in seen:continue
            seen.add(p['similarity_cluster']);rows.append((key,p,o))
        if len(rows)<c['minimum_training_candidates'] or len({o['label'] for _,_,o in rows})<2:
            return {'status':'WAITING_MATURE_LABELS','eligible_unique_clusters':len(rows),'minimum':c['minimum_training_candidates']}
        x=np.array([p['features'] for _,p,_ in rows],dtype=float);y=np.array([o['label'] for _,_,o in rows])
        mu=x.mean(axis=0);scale=x.std(axis=0);scale[scale==0]=1
        m=LogisticRegression(C=1.0,max_iter=1000,random_state=20261030).fit((x-mu)/scale,y)
        body={'kind':'CANDIDATE_LOGISTIC_SHADOW','created_at':now(),'contract_id':contract_id,'mean':mu.tolist(),'scale':scale.tolist(),
              'coef':m.coef_[0].tolist(),'intercept':float(m.intercept_[0]),'training_ids':[key for key,_,_ in rows],
              'training_clusters':sorted(seen),'training_sha256':digest(rows),'code_sha256':code_hash(),
              'effectiveness':'NOT_ESTABLISHED','production_use_allowed':False}
        self.register_model(model_id,body)
        return {'status':'CHALLENGER_CREATED','model_id':model_id,'training_candidates':len(rows),'production_use_allowed':False}

    def score(self, contract_id, candidate_id, model_id):
        self.contract(contract_id);key=contract_id+'/'+candidate_id
        p=self.get('proposal',key);m=self.get('model',model_id)
        if m['kind']!='CANDIDATE_LOGISTIC_SHADOW' or m['contract_id']!=contract_id:raise ValueError('wrong model purpose')
        if stamp(p['recorded_at'])<=stamp(m['created_at']) or p['similarity_cluster'] in m['training_clusters']:
            raise ValueError('not a new independent candidate cluster')
        stack=list(p['parent_candidates']);visited=set()
        while stack:
            parent=stack.pop()
            if parent in visited:continue
            visited.add(parent);parent_key=contract_id+'/'+parent
            if parent_key in m['training_ids']:raise ValueError('training ancestry overlaps proposed candidate')
            stack.extend(self.get('proposal',parent_key)['parent_candidates'])
        if stamp(now())>=stamp(p['evaluation_sessions'][0]+'T00:00:00+08:00'):raise ValueError('score must precede evaluation window')
        z=((np.array(p['features'])-m['mean'])/m['scale'])@m['coef']+m['intercept']
        probability=float(1/(1+np.exp(-np.clip(z,-40,40))))
        body={'candidate_key':key,'model_id':model_id,'model_sha256':digest(m),'probability':probability,'recorded_at':now(),'production_use_allowed':False}
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE');self._put(db,'score',key+'/'+model_id,body)
        return body

    def verify(self):
        previous=None;count=0
        with self.db() as db:
            db.execute('BEGIN')
            for row in db.execute('SELECT * FROM audit ORDER BY seq'):
                event=json.loads(row['body'])
                fact=db.execute('SELECT body FROM facts WHERE kind=? AND ident=?',(event['kind'],event['ident'])).fetchone()
                if event['previous']!=previous or digest(event)!=row['hash'] or not fact or digest(json.loads(fact['body']))!=event['body_sha256']:
                    raise ValueError('ledger integrity failed')
                previous=row['hash'];count+=1
            if count!=db.execute('SELECT count(*) FROM facts').fetchone()[0]:raise ValueError('unlogged facts')
        return {'status':'INTEGRITY_OK','events':count,'head':previous}

    def freeze_batch(self, contract_id, batch_id, model_id, candidate_ids, budget):
        self.contract(contract_id)
        if not 1<=budget<len(candidate_ids) or len(candidate_ids)!=len(set(candidate_ids)):raise ValueError('invalid paired budget')
        keys=[contract_id+'/'+x for x in candidate_ids]
        proposals=[self.get('proposal',k) for k in keys]
        if len({p['similarity_cluster'] for p in proposals})!=len(proposals):raise ValueError('duplicate candidate clusters in batch')
        if len({tuple(p['evaluation_sessions']) for p in proposals})!=1:raise ValueError('batch needs common evaluation dates')
        if stamp(now())>=stamp(proposals[0]['evaluation_sessions'][0]+'T00:00:00+08:00'):raise ValueError('batch must precede evaluation')
        scores=[self.get('score',k+'/'+model_id) for k in keys]
        same_model=[b for _,b in self.all('batch') if b['contract_id']==contract_id and b['model_id']==model_id]
        if len(same_model)>=20:raise ValueError('fixed comparison budget exhausted; no optional stopping retries')
        for old in same_model:
            if not (proposals[0]['evaluation_sessions'][0]>old['sessions'][-1] or proposals[0]['evaluation_sessions'][-1]<old['sessions'][0]):
                raise ValueError('comparison windows must not overlap')
        for _,old in self.all('batch'):
            if set(keys)&set(old['candidate_keys']):raise ValueError('candidate reused across comparison batches')
        order=sorted(range(len(keys)),key=lambda i:(-scores[i]['probability'],keys[i]))
        rng=np.random.default_rng(20261030)
        random_order=rng.permutation(len(keys))
        heuristic=sorted(range(len(keys)),key=lambda i:(proposals[i]['features'][0],keys[i]))
        body={'contract_id':contract_id,'model_id':model_id,'candidate_keys':keys,'budget':budget,
              'sessions':proposals[0]['evaluation_sessions'],'recorded_at':now(),
              'selection':{'model':[keys[i] for i in order[:budget]],'random':[keys[i] for i in random_order[:budget]],'complexity':[keys[i] for i in heuristic[:budget]]},
              'comparison_policy':'paired success counts per equal slot budget; engineering failures consume slots but have no financial return series',
              'seed':20261030}
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            locked=[json.loads(r['body']) for r in db.execute("SELECT body FROM facts WHERE kind='batch'")]
            if any(set(keys)&set(b['candidate_keys']) for b in locked):raise ValueError('candidate already committed to a batch')
            mine=[b for b in locked if b['contract_id']==contract_id and b['model_id']==model_id]
            if len(mine)>=20:raise ValueError('fixed comparison budget exhausted')
            if any(not(body['sessions'][0]>b['sessions'][-1] or body['sessions'][-1]<b['sessions'][0]) for b in mine):raise ValueError('comparison windows overlap')
            self._put(db,'batch',contract_id+'/'+batch_id,body)
        return body

    def evaluate_batches(self, contract_id, model_id):
        self.contract(contract_id);outcomes=dict(self.all('outcome'));reports=[]
        for key,b in self.all('batch'):
            if b['contract_id']!=contract_id or b['model_id']!=model_id:continue
            if any(k not in outcomes for k in b['candidate_keys']):continue
            rates={arm:sum(outcomes[k]['label']==1 for k in selected)/b['budget'] for arm,selected in b['selection'].items()}
            reports.append({'batch':key,'rates':rates,'sessions':b['sessions']})
        # Disjoint time windows are the unit for confidence intervals.
        independent=[];last=None
        for r in sorted(reports,key=lambda r:r['sessions'][0]):
            if last is None or r['sessions'][0]>last:independent.append(r);last=r['sessions'][-1]
        cis={}
        if len(independent)==20:
            rng=np.random.default_rng(20261030)
            for arm in ('random','complexity'):
                delta=np.array([r['rates']['model']-r['rates'][arm] for r in independent])
                means=delta[rng.integers(0,len(delta),size=(9999,len(delta)))].mean(axis=1)
                cis[arm]={'mean_delta':float(delta.mean()),'ci95':np.quantile(means,[.025,.975]).tolist()}
        passed=bool(cis) and all(v['ci95'][0]>0 for v in cis.values())
        return {'model_id':model_id,'completed_batches':len(reports),'disjoint_time_batches':len(independent),'required_batches':20,
                'status':'ELIGIBLE_SHADOW_REVIEW' if passed else 'INSUFFICIENT_OR_FAILED','comparisons':cis,
                'production_use_allowed':False,'scope':'candidate screening slot efficiency only; not portfolio profitability'}

    def release(self, contract_id, model_id, *, action, reviewer):
        self.contract(contract_id);model=self.get('model',model_id)
        if action not in ('SHADOW_START','PROMOTE','ROLLBACK') or not reviewer.strip():raise ValueError('explicit review identity required')
        if action=='PROMOTE' and self.evaluate_batches(contract_id,model_id)['status']!='ELIGIBLE_SHADOW_REVIEW':
            raise ValueError('prospective comparison not passed')
        releases=[b for _,b in self.all('release') if b['contract_id']==contract_id]
        if action=='ROLLBACK' and model_id not in {b['model_id'] for b in releases}:raise ValueError('rollback only to a released version')
        if action=='SHADOW_START' and releases:raise ValueError('initial shadow version already selected; use reviewed promotion or rollback')
        body={'contract_id':contract_id,'model_id':model_id,'model_sha256':digest(model),'action':action,'reviewer':reviewer,'at':now(),'production_use_allowed':False}
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            if action=='SHADOW_START' and any(json.loads(r['body'])['contract_id']==contract_id for r in db.execute("SELECT body FROM facts WHERE kind='release'")):
                raise ValueError('initial shadow version already selected')
            self._put(db,'release',contract_id+'/'+digest(body),body)
        return body

    def backup(self, destination):
        destination=Path(destination)
        if destination.exists():raise ValueError('backup must be new')
        with self.db() as source, sqlite3.connect(destination) as target:source.backup(target)
        return ShadowService(destination).verify()

    def status(self):
        integrity=self.verify()
        predictions=[b for _,b in self.all('prediction')]
        return {'integrity':integrity,'counts':{k:len(self.all(k)) for k in ('contract','model','proposal','outcome','prediction','score')},
                'latest_signal_day':max((p['day'] for p in predictions),default=None),
                'forward_predictions':sum(p['mode']=='FORWARD_SHADOW' for p in predictions),
                'historical_catchup_predictions':sum(p['mode']=='HISTORICAL_CATCHUP' for p in predictions),
                'production_use_allowed':False,'automatic_promotion':'DISABLED_PENDING_PROSPECTIVE_COMPARISON'}
