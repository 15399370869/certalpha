"""Development-only multi-factor learners. No automatic promotion or trading admission.

Outer labels never enter fit_fold. Policy gradient is a one-step contextual
bandit over frozen expert mixtures, not a live trading RL environment.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import Ridge

METHODS = ('public_ridge', 'all_ridge', 'all_mlp', 'failure_memory', 'static_blend', 'policy_blend')
RECIPES = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[0,.5,.5,0],[0,.4,.4,.2]],dtype=np.float32)


def rank_panel(a):
    return (pd.DataFrame(a).rank(axis=1,pct=True)*2-1).to_numpy(dtype=np.float32)


def daily_ic(scores, labels, minimum=20):
    a=pd.DataFrame(scores);b=pd.DataFrame(labels)
    valid=np.isfinite(a)&np.isfinite(b)
    return a.where(valid).rank(axis=1).corrwith(b.where(valid).rank(axis=1),axis=1).where(valid.sum(axis=1)>=minimum).to_numpy()


def research_returns(scores, forward_open_returns, *, top_k=20, cost_bps=20.):
    """Idealized daily target basket; missing future prices NEVER alter selection.

    No capacity, blocked fills or company-action ledger: diagnostic only.
    Rebalance turnover includes entry from cash and drift of prior weights.
    """
    if scores.shape!=forward_open_returns.shape:raise ValueError('return axes mismatch')
    weights=np.zeros_like(scores,dtype=float)
    for i,row in enumerate(scores):
        available=np.flatnonzero(np.isfinite(row))
        chosen=available[np.argsort(-row[available],kind='stable')[:top_k]]
        if len(chosen):weights[i,chosen]=1/max(top_k,len(chosen))
    net=[];gross=[];turn=[];prev=np.zeros(scores.shape[1]);missing=0
    for w,r in zip(weights,forward_open_returns):
        turnover=float(np.abs(w-prev).sum());turn.append(turnover)
        if np.any((w>0)&~np.isfinite(r)):
            gross.append(np.nan);net.append(np.nan);missing+=1;prev=w.copy();continue
        ret=float(np.sum(w*np.nan_to_num(r)))
        gross.append(ret);net.append(ret-turnover*cost_bps/10000)
        prev=w*(1+np.nan_to_num(r))/(1+ret) if ret>-1 else w.copy()
    return dict(weights=weights,gross=np.array(gross),net=np.array(net),turnover=np.array(turn),missing_return_days=missing)


def metrics(scores, labels, returns, *, top_k=20,cost_bps=20.):
    ic=daily_ic(scores,labels);finite=ic[np.isfinite(ic)]
    p=research_returns(scores,returns,top_k=top_k,cost_bps=cost_bps)
    def ratio(a,annual=1.):
        a=np.asarray(a);a=a[np.isfinite(a)]
        return float(a.mean()/a.std(ddof=1)*annual) if len(a)>1 and a.std(ddof=1)>1e-10 else None
    return {'rankic':float(finite.mean()) if len(finite) else None,'icir':ratio(ic),
        'diagnostic_net_sharpe':ratio(p['net'],np.sqrt(252)) if not p['missing_return_days'] else None,
        'valid_ic_days':len(finite),'total_days':len(ic),'missing_return_days':p['missing_return_days'],
        'mean_two_way_turnover':float(p['turnover'].mean()),
        'diagnostic_net_return':float(np.prod(1+p['net'])-1) if np.isfinite(p['net']).all() else None,
        'tradable_sharpe':None,'portfolio_status':'IDEALIZED_RESEARCH_ONLY'},ic,p


def reward(m):
    if any(m[k] is None for k in ('rankic','icir','diagnostic_net_sharpe')) or m['valid_ic_days']<20:
        return None  # engineering/insufficient outcomes do not become negative finance labels
    return float(m['rankic']+.10*np.tanh(m['icir'])+.03*np.tanh(m['diagnostic_net_sharpe']/2)-.02*m['mean_two_way_turnover'])


def model_state(model):return {k:v.detach().cpu().tolist() for k,v in model.state_dict().items()}
def restore(model,state):model.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in state.items()});model.eval();return model
def mlp(n):return nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Linear(64,16),nn.ReLU(),nn.Linear(16,1))
def policy():return nn.Sequential(nn.Linear(4,16),nn.Tanh(),nn.Linear(16,len(RECIPES)))


def fit_experts(x,y,eligible,public_count,seed,epochs=10):
    torch.manual_seed(seed);torch.set_num_threads(2)
    valid=eligible&np.isfinite(y)
    if valid.sum()<500:raise ValueError('insufficient training pairs')
    a=np.nan_to_num(x,nan=0.,posinf=0.,neginf=0.).astype(np.float32)
    missing=1-np.isfinite(x[valid]).mean(axis=0)
    mean=a[valid].mean(axis=0);scale=np.maximum(a[valid].std(axis=0),.05)
    z=np.clip((a-mean)/scale,-10,10)
    # Each decision date contributes equal total training weight.
    weight=np.broadcast_to((1/np.maximum(valid.sum(axis=1),1))[:,None],valid.shape)[valid]
    weight=weight/weight.mean()
    ridges=[]
    for n in (public_count,x.shape[-1]):
        fit=Ridge(alpha=100.).fit(z[valid,:n],y[valid],sample_weight=weight)
        ridges.append({'n':n,'coef':fit.coef_.tolist(),'intercept':float(fit.intercept_)})
    net=mlp(x.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    tx=torch.from_numpy(z[valid]);ty=torch.tensor(y[valid],dtype=torch.float32);tw=torch.tensor(weight,dtype=torch.float32)
    gen=torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for ix in torch.randperm(len(tx),generator=gen).split(2048):
            pred=net(tx[ix]).squeeze(-1)
            loss=((pred-ty[ix]).square()*tw[ix]).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
    # Every computable factor contributes its failures as well as successes.
    memory=[];reliability=[]
    for j in range(x.shape[-1]):
        ics=daily_ic(np.where(eligible,x[:,:,j],np.nan),y)
        blocks=[v[np.isfinite(v)] for v in np.array_split(ics,3)]
        if any(len(v)<10 for v in blocks):
            memory.append({'feature_index':j,'status':'INSUFFICIENT','reward_update':False});reliability.append(0.);continue
        means=np.array([v.mean() for v in blocks]);mu=float(means.mean());worst=float(means.min());std=float(means.std())
        score=mu-.5*(mu-worst)-.25*std-.10*missing[j]
        # A failed positive-direction feature is downweighted, not silently sign flipped.
        reliability.append(max(0.,score))
        memory.append({'feature_index':j,'status':'ECONOMIC_PASS' if score>0 else 'ECONOMIC_FAIL',
                       'reward_update':True,'mean_rankic':mu,'worst_block_rankic':worst,'block_std':std,'missing':float(missing[j]),'reward':float(score)})
    reliability=np.asarray(reliability);reliability/=max(reliability.sum(),1e-12)
    return dict(mean=mean.tolist(),scale=scale.tolist(),ridges=ridges,mlp=model_state(net),reliability=reliability.tolist(),failure_memory=memory)


def expert_predict(fit,x,eligible):
    a=np.nan_to_num(x,nan=0.,posinf=0.,neginf=0.).astype(np.float32)
    z=np.clip((a-np.array(fit['mean']))/np.array(fit['scale']),-10,10).astype(np.float32)
    outputs=[]
    for r in fit['ridges']:outputs.append(z[:,:,:r['n']]@np.array(r['coef'])+r['intercept'])
    model=restore(mlp(x.shape[-1]),fit['mlp'])
    with torch.no_grad():outputs.append(model(torch.from_numpy(z)).squeeze(-1).numpy())
    outputs.append(a@np.array(fit['reliability']))
    return np.stack([rank_panel(np.where(eligible,v,np.nan)) for v in outputs],axis=-1)


def fit_policy(states, action_rewards, seed, steps=200):
    valid=np.isfinite(action_rewards).all(axis=1)&np.isfinite(states).all(axis=1)
    if valid.sum()<3:raise ValueError('too few complete inner episodes; no policy training')
    torch.manual_seed(seed);model=policy();opt=torch.optim.Adam(model.parameters(),lr=.01)
    st=torch.tensor(states[valid],dtype=torch.float32);rt=torch.tensor(action_rewards[valid],dtype=torch.float32)
    # REINFORCE: sampled actions, reward-minus-state-mean baseline, entropy exploration.
    for _ in range(steps):
        dist=torch.distributions.Categorical(logits=model(st));actions=dist.sample()
        advantage=rt[torch.arange(len(rt)),actions]-rt.mean(dim=1)
        loss=-(dist.log_prob(actions)*advantage).mean()-.001*dist.entropy().mean()
        opt.zero_grad();loss.backward();opt.step()
    return {'state_dict':model_state(model),'training_episodes':int(valid.sum()),'algorithm':'REINFORCE_CONTEXTUAL_BANDIT','seed':seed}


def fit_fold(x,y,returns,eligible,states,train_end,public_count,seed,config):
    """Only prefixes are passed to inner learner; end is exclusive, labels mature +5."""
    if train_end<180:raise ValueError('too few sessions')
    x=x[:train_end];y=y[:train_end];returns=returns[:train_end];eligible=eligible[:train_end];states=states[:train_end]
    gap=config['horizon']+config['embargo'];initial=100
    validation=np.arange(initial+gap,train_end)
    episodes=[];state_rows=[];reward_rows=[]
    # Two expanding inner folds; all expert fitting ends before validation-label events.
    for inner in np.array_split(validation,2):
        stop=int(inner[0])-gap
        experts=fit_experts(x[:stop],y[:stop],eligible[:stop],public_count,seed,config['epochs'])
        pred=expert_predict(experts,x[inner],eligible[inner])
        for offset in range(0,len(inner)-config['episode_sessions']+1,config['episode_sessions']):
            loc=np.arange(offset,offset+config['episode_sessions']);days=inner[loc];rews=[]
            for action,recipe in enumerate(RECIPES):
                m,_,_=metrics(pred[loc]@recipe,y[days],returns[days],top_k=config['top_k'],cost_bps=config['cost_bps'])
                r=reward(m);rews.append(np.nan if r is None else r)
                episodes.append({'inner_start':int(inner[0]),'fit_end_exclusive':stop,'start':int(days[0]),'end':int(days[-1]),
                                 'action':action,'reward':r,'status':'ECONOMIC_EVALUATED' if r is not None else 'INSUFFICIENT','metrics':m})
            state_rows.append(states[days[0]]);reward_rows.append(rews)
    pol=fit_policy(np.array(state_rows),np.array(reward_rows),seed)
    final=fit_experts(x,y,eligible,public_count,seed,config['epochs'])
    return {'experts':final,'policy':pol,'episodes':episodes,'training_end_exclusive':train_end,'config':config,'public_count':public_count}


def predict_fold(bundle,x,eligible,states):
    pred=expert_predict(bundle['experts'],x,eligible);model=restore(policy(),bundle['policy']['state_dict'])
    out={name:pred[:,:,i] for i,name in enumerate(METHODS[:4])}
    out['static_blend']=pred@RECIPES[-1]
    policy_out=np.full(pred.shape[:2],np.nan);decisions=[]
    period=bundle['config']['episode_sessions']
    for start in range(0,len(x),period):
        with torch.no_grad():probs=model(torch.tensor(states[start],dtype=torch.float32)).softmax(-1).numpy()
        action=int(probs.argmax());end=min(start+period,len(x))
        policy_out[start:end]=pred[start:end]@RECIPES[action]
        decisions.append({'start':start,'end_exclusive':end,'action':action,'probabilities':probs.tolist(),'recipe':RECIPES[action].tolist()})
    out['policy_blend']=policy_out
    return out,decisions


def model_digest():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
