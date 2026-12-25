"""Fixed two-factor development pilot; nested temporal selection, no OOS claim."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .prescreen import daily_rank_ic

METHODS=('A_repair','A_divergence','B_equal','C_dedup','D_ridge')


def factor_features(panel):
    close,volume=panel['close'].astype(float),panel['volume'].astype(float)
    member=panel['universe_member'].eq(True)
    repair=(-close.diff(5)*volume.diff(5)).where(member)
    divergence=(volume.diff(10).where(member).rank(axis=1,pct=True)
                -close.diff(10).where(member).rank(axis=1,pct=True))
    joint=member & np.isfinite(repair) & np.isfinite(divergence)
    # All methods share the same decision-time eligible candidates. No labels.
    features={name:(frame.where(joint).rank(axis=1,pct=True)*2-1)
              for name,frame in [('repair',repair),('divergence',divergence)]}
    return features,joint


def _mature_training(positions, test, horizon, gap, size):
    """Expanding folds use only observations whose labels mature before the gap."""
    if horizon <= 0 or gap < 0 or not len(test):
        raise ValueError('invalid label horizon, gap or validation block')
    positions=np.unique(np.asarray(positions,dtype=int))
    if min(test)<0 or max(test)>=size or (len(positions) and positions[0]<0):
        raise ValueError('split position is outside the trading calendar')
    return positions[positions+horizon+gap < min(test)]


def chronological_splits(dates,*,initial=200,folds=3,horizon=5,gap=5):
    n=len(dates)
    if n<initial+folds*20: raise ValueError('开发区不足以支持固定折数和初始训练长度')
    result=[]
    for number,test in enumerate(np.array_split(np.arange(initial,n),folds)):
        previous=np.arange(int(test[0]))
        train=_mature_training(previous,test,horizon,gap,n)
        if len(train)<60: raise ValueError('清除重叠后训练样本不足')
        result.append({'fold':number,'train':train,'test':test,
            'purged':np.setdiff1d(previous,train).tolist(),'gap':gap})
    return result


def ridge_fit(features,target,positions,alpha):
    positions=np.asarray(positions,dtype=int)
    x=np.stack([f.iloc[positions].to_numpy() for f in features.values()],axis=-1)
    y=target.iloc[positions].to_numpy()
    mask=np.isfinite(x).all(axis=-1)&np.isfinite(y)
    counts=mask.sum(axis=1)
    weights=np.broadcast_to(1/np.maximum(counts,1)[:,None],mask.shape)[mask]
    a=x[mask]; b=y[mask]
    if len(b)<100: raise ValueError('Ridge 有效配对样本不足')
    coef=np.linalg.solve(a.T@(a*weights[:,None])+float(alpha)*np.eye(a.shape[1]),
                         a.T@(b*weights))
    if not np.isfinite(coef).all(): raise ValueError('Ridge 非有限状态')
    return coef


def prediction(features,positions,coef):
    stack=np.stack([f.iloc[positions].to_numpy() for f in features.values()],axis=-1)
    first=next(iter(features.values())).iloc[positions]
    return pd.DataFrame(stack@coef,index=first.index,columns=first.columns)


def inner_alpha(features,target,outer_train,*,alphas=(.1,1.,10.),horizon=5,gap=5):
    dates=target.index; train=np.asarray(outer_train)
    # Three expanding validation blocks after a fixed first half.
    blocks=np.array_split(train[len(train)//2:],3); records=[]
    for alpha in alphas:
        scores=[]; fits=[]
        for test in blocks:
            kept=_mature_training(train,test,horizon,gap,len(dates))
            coef=ridge_fit(features,target,kept,alpha)
            pred=prediction(features,test,coef)
            ic=daily_rank_ic(pred,target.iloc[test],min_stocks=20)
            score=float(ic.mean()) if len(ic) else None
            if score is None or not np.isfinite(score): raise ValueError('内层 RankIC 无法定义')
            scores.append(score)
            fits.append({'train_end':str(dates[max(kept)].date()),
                'max_label_date':str(dates[max(kept)+horizon].date()),
                'validation_start':str(dates[min(test)].date()),'coef':coef.tolist(),
                'validation_rankic':score})
        mean=float(np.mean(scores)); worst=float(min(scores)); std=float(np.std(scores,ddof=1))
        reward=mean-.5*(mean-worst)-.25*std
        records.append({'alpha':alpha,'reward':reward,'mean':mean,'worst':worst,'std':std,'fits':fits})
    chosen=max(records,key=lambda row:(row['reward'],-row['alpha']))
    return chosen['alpha'],records


def train_similarity(features,positions,top_k=30):
    a,b=[f.iloc[positions] for f in features.values()]
    corr=a.corrwith(b,axis=1).dropna()
    overlaps=[]
    for day in a.index:
        aa=set(a.loc[day].dropna().nlargest(top_k).index)
        bb=set(b.loc[day].dropna().nlargest(top_k).index)
        if aa and bb: overlaps.append(len(aa&bb)/min(len(aa),len(bb)))
    return {'mean_daily_rank_correlation':float(corr.mean()) if len(corr) else None,
        'mean_abs_daily_rank_correlation':float(corr.abs().mean()) if len(corr) else None,
        'top_k_overlap':float(np.mean(overlaps)) if overlaps else None}


def build_signals(features,label,*,initial=200,folds=3,alphas=(.1,1.,10.),corr_cut=.7,block_sessions=None):
    dates=label.index; output={m:pd.DataFrame(np.nan,index=dates,columns=label.columns) for m in METHODS}
    target=(label.rank(axis=1,pct=True)*2-1)
    if block_sessions is None:
        splits=chronological_splits(dates,initial=initial,folds=folds)
    else:
        if type(block_sessions) is not int or block_sessions<=0:raise ValueError('invalid fixed retraining step')
        splits=[]
        for start in range(initial,len(dates),block_sessions):
            train=np.arange(max(0,start-10))
            if len(train)<60:raise ValueError('insufficient causal training history')
            splits.append({'fold':len(splits),'train':train,
                'test':np.arange(start,min(start+block_sessions,len(dates))),'gap':5})
    records=[]
    for split in splits:
        train,test=split['train'],split['test']
        similarity=train_similarity(features,train)
        corr=similarity['mean_abs_daily_rank_correlation']
        if corr is None: raise ValueError('训练段因子相关性不可定义')
        # Deterministic roster order, never choose the survivor by outer returns.
        kept=['repair'] if corr>=corr_cut else ['repair','divergence']
        alpha,trials=inner_alpha(features,target,train,alphas=alphas)
        coef=ridge_fit(features,target,train,alpha)
        values={'A_repair':features['repair'].iloc[test],
            'A_divergence':features['divergence'].iloc[test],
            'B_equal':sum(f.iloc[test] for f in features.values())/len(features),
            'C_dedup':sum(features[k].iloc[test] for k in kept)/len(kept),
            'D_ridge':prediction(features,test,coef)}
        for method,value in values.items(): output[method].loc[value.index]=value
        records.append({'fold':split['fold'],'train_start':str(dates[train[0]].date()),
            'train_end':str(dates[train[-1]].date()),'max_training_label_date':str(dates[train[-1]+5].date()),
            'test_start':str(dates[test[0]].date()),'test_end':str(dates[test[-1]].date()),
            'train_count':len(train),'test_count':len(test),'gap_sessions':5,
            'similarity':similarity,'dedup_kept':kept,'ridge_alpha':alpha,'ridge_coefficients':coef.tolist(),
            'inner_trials':trials,'independent_evaluation':False})
    return output,records
