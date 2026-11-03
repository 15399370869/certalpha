"""Local, bounded search control. No LLM calls or claims of LLM fine tuning."""
from __future__ import annotations
import ast,copy,hashlib,json,math,random
from collections import Counter
import numpy as np
import pandas as pd
from .static_checks import static_check,WINDOW_FUNCS
from .canonicalize import semantic_identity
from .tpe import DiscreteTPE

def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def template_from_seed(seed):
    expr=seed['expression'];check=static_check(expr)
    if not check['ok']:raise ValueError(check['reason'])
    tree=ast.parse(expr,mode='eval');values=sorted({n.args[-1].value for n in ast.walk(tree)
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in WINDOW_FUNCS|{'delay'}
        and isinstance(n.args[-1],ast.Constant) and type(n.args[-1].value) is int and n.args[-1].value>=5})
    names={value:'window_'+str(i) for i,value in enumerate(values)}
    class Replace(ast.NodeTransformer):
        def visit_Call(self,node):
            node=self.generic_visit(node)
            if isinstance(node.func,ast.Name) and node.func.id in WINDOW_FUNCS|{'delay'} and isinstance(node.args[-1],ast.Constant) and node.args[-1].value in names:
                node.args[-1]=ast.Name(id=names[node.args[-1].value],ctx=ast.Load())
            return node
    generic=ast.fix_missing_locations(Replace().visit(tree));text=ast.unparse(generic)
    structure_id='structure_'+digest(ast.dump(generic,include_attributes=False))[:20]
    return {'structure_id':structure_id,'lineage_id':structure_id,'root_seed_ids':[seed['candidate_id']],
        'template':text,'space':{names[v]:sorted(set([5,10,20,40,60,v])) for v in values},
        'default_parameters':{names[v]:v for v in values},'ordered_windows':list(names.values()),
        'source_records':[seed],'economic_evidence':'source metadata retained; no automatic theory endorsement'}


def instantiate(template,params):
    if set(params)!=set(template['space']):raise ValueError('unexpected parameter slots')
    if any(type(v) is not int or v not in template['space'][k] for k,v in params.items()):raise ValueError('invalid parameter value')
    values=[params[k] for k in template['ordered_windows']]
    if any(a>=b for a,b in zip(values,values[1:])):raise ValueError('window ordering constraint')
    class Fill(ast.NodeTransformer):
        def visit_Name(self,node):return ast.copy_location(ast.Constant(params[node.id]),node) if node.id in params else node
    expr=ast.unparse(ast.fix_missing_locations(Fill().visit(ast.parse(template['template'],mode='eval'))))
    check=static_check(expr)
    if not check['ok']:raise ValueError(check['reason'])
    return expr


def make_catalog(seeds):
    templates={};rejected=[];genes={}
    for seed in seeds:
        try:t=template_from_seed(seed)
        except Exception as exc:rejected.append({'seed':seed,'reason':str(exc),'status':'STATIC_REJECTED'});continue
        if t['structure_id'] in templates:
            old=templates[t['structure_id']];old['root_seed_ids'].extend(t['root_seed_ids']);old['source_records'].extend(t['source_records'])
            for k,values in t['space'].items():old['space'][k]=sorted(set(old['space'][k]+values))
        else:templates[t['structure_id']]=t
        for node in ast.walk(ast.parse(seed['expression'],mode='eval')):
            if isinstance(node,ast.Call):
                expr=ast.unparse(node);key=digest(expr)
                if key not in genes:genes[key]={'expression':expr,'source_seed_ids':[],'use':'typed AST subtree only; revalidate after insertion'}
                genes[key]['source_seed_ids'].append(seed['candidate_id'])
    return {'templates':list(templates.values()),'genes':list(genes.values()),'rejected':rejected,'source_seed_count':len(seeds)}


def rank_scores(frame):return frame.rank(axis=1,pct=True)*2-1

def predictive_metrics(scores,label):
    valid=np.isfinite(scores)&np.isfinite(label)
    ic=scores.where(valid).rank(axis=1).corrwith(label.where(valid).rank(axis=1),axis=1).where(valid.sum(axis=1)>=20).dropna()
    coverage=float(np.isfinite(scores).to_numpy().mean())
    if len(ic)<40 or ic.std()<=1e-12:return {'status':'INSUFFICIENT','reward':None,'valid_days':len(ic),'coverage':coverage},ic
    blocks=[float(v.mean()) for v in np.array_split(ic,4)];mean=float(ic.mean());worst=min(blocks);std=float(np.std(blocks))
    quality=mean-.5*(mean-worst)-.25*std
    return {'status':'ECONOMIC_EVALUATED','rankic':mean,'icir':float(mean/ic.std()),'worst_block':worst,'block_std':std,
        'coverage':coverage,'valid_days':len(ic),'quality':quality,'reward':quality},ic


def behavior_similarity(a,b):
    """Common finite pairs only; missing evidence is not perfect novelty."""
    common=np.isfinite(a)&np.isfinite(b);days=common.sum(axis=1)>=20
    corr=a.where(common).rank(axis=1).corrwith(b.where(common).rank(axis=1),axis=1).loc[days].dropna()
    if len(corr)<20:return None
    return float(corr.abs().mean())


def reward_authority(metrics, *, novelty,delta_quality,complexity,portfolio=None,require_portfolio=False):
    if metrics.get('status')!='ECONOMIC_EVALUATED':return {'eligible_for_update':False,'reward':None,'reason':'not an observed economic evaluation'}
    if novelty is None or delta_quality is None or not all(np.isfinite(x) for x in (novelty,delta_quality,complexity)):
        return {'eligible_for_update':False,'reward':None,'reason':'missing novelty or incremental evaluation'}
    # No zero substitution or diagnostic Sharpe allowed in the trading objective.
    if require_portfolio:
        return {'eligible_for_update':False,'reward':None,'reason':'trading objective is not registered for this predictive search; portfolio strings cannot grant eligibility'}
    value=metrics['quality']+.5*delta_quality+.01*novelty-.0005*complexity
    return {'eligible_for_update':True,'reward':float(value),'objective':'PREDICTIVE_POOL_INCREMENT_V1',
        'components':{'quality':metrics['quality'],'increment':.5*delta_quality,'novelty':.01*novelty,'complexity_penalty':.0005*complexity},
        'net_sharpe_in_reward':False,'financial_return_claim_allowed':False}


class Controller:
    """A random; B parameter TPE; C lineage balance; D learned quality + balance."""
    def __init__(self,templates,seed,arm,budget,batch_size=12,cap_fraction=.25):
        self.templates=templates;self.rng=random.Random(seed);self.tpe=DiscreteTPE(seed);self.arm=arm
        self.budget=budget;self.batch_size=batch_size;self.cap=max(1,math.ceil(budget*cap_fraction))
        self.counts=Counter();self.values={t['lineage_id']:[] for t in templates};self.history={};self.pending=[];self.updates=[]
    def propose(self,step):
        if self.arm in ('C','D'):
            options=[t for t in self.templates if self.counts[t['lineage_id']]<self.cap]
            if not options:raise ValueError('all lineage budgets exhausted')
            if self.arm=='C':t=min(options,key=lambda t:(self.counts[t['lineage_id']],self.rng.random()))
            else:
                def score(t):
                    k=t['lineage_id'];v=self.values[k]
                    if not v:return 1e3-self.counts[k]+self.rng.random()
                    return np.mean(v)+.08*math.sqrt(math.log(step+2)/(len(v)+1))-.15*self.counts[k]/self.budget+self.rng.random()*1e-6
                t=max(options,key=score)
        else:t=self.rng.choice(self.templates)
        key=t['lineage_id'];self.counts[key]+=1
        params=(self.tpe.suggest(key,t['space']) if self.arm!='A' else {k:self.rng.choice(v) for k,v in t['space'].items()})
        # Ordering enforced locally, never silently reinterpreted by the evaluator.
        for _ in range(32):
            try:expr=instantiate(t,params);break
            except ValueError:params={k:self.rng.choice(v) for k,v in t['space'].items()}
        else:params=t['default_parameters'];expr=instantiate(t,params)
        parents=[self.history[key]] if key in self.history else []
        cid=f'{self.arm}:{step:05d}';self.history[key]=cid
        return {'candidate_id':cid,'structure_id':t['structure_id'],'lineage_id':key,'root_seed_ids':t['root_seed_ids'],
            'parent_candidates':parents,'generation_depth':self.counts[key]-1,'generation_method':'local_parameter_search',
            'parameters':params,'expression':expr,'semantic_identity':semantic_identity(expr),'template':t['template']}
    def observe(self,row):
        if row.get('eligible_for_update') and row.get('reward') is not None:
            self.pending.append((row['lineage_id'],row['parameters'],float(row['reward']),row['candidate_id']))
    def end_batch(self,batch):
        for key,params,r,cid in self.pending:
            self.tpe.observe(key,params,r);self.values[key].append(r)
            self.updates.append({'batch':batch,'lineage_id':key,'candidate_id':cid,'observed_reward':r,'n':len(self.values[key]),'mean_reward':float(np.mean(self.values[key]))})
        self.pending=[]
    def snapshot(self):
        return {'schema':'local-search-policy/v1','arm':self.arm,'proposal_counts':dict(self.counts),'economic_rewards':self.values,
                'parameter_observations':dict(self.tpe.obs),'updates':self.updates,'llm_weights_updated':False}
