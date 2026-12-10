"""Four-state market observation; forward-only, never a trading decision."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from hmmlearn.hmm import GaussianHMM

LABELS = ('趋势上涨', '震荡上涨', '震荡下跌', '趋势下跌')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def observations(market, calendar, start, end, window=20):
    m = pd.read_csv(market, dtype={'date':str})
    c = pd.read_csv(calendar, dtype={'date':str})
    if not {'date','close'} <= set(m) or 'date' not in c:
        raise ValueError('市场文件需要 date,close；日历需要 date')
    for frame in (m,c):
        dates=pd.to_datetime(frame.date,format='%Y-%m-%d',errors='raise')
        if dates.duplicated().any() or not dates.is_monotonic_increasing:
            raise ValueError('日期重复或未排序')
        if not (dates.dt.strftime('%Y-%m-%d') == frame.date).all():
            raise ValueError('日期格式必须为 YYYY-MM-DD')
    if start>end or start not in set(c.date) or end not in set(c.date):
        raise ValueError('区间端点必须在交易日历中')
    days=c.loc[c.date.between(start,end),'date']
    aligned=m.set_index('date').reindex(days)
    close=pd.to_numeric(aligned.close,errors='coerce')
    bad=close.isna() | ~np.isfinite(close) | (close<=0)
    if bad.any():
        raise ValueError('市场数据缺口或无效收盘价：'+', '.join(close.index[bad][:12]))
    r=np.log(close).diff()
    trend=r.rolling(window,min_periods=window).sum()/r.abs().rolling(window,min_periods=window).sum().replace(0,np.nan)
    values=pd.DataFrame({'return':r,'volatility':r.rolling(window,min_periods=window).std()*np.sqrt(252),'trend':trend})
    if not np.isfinite(values.iloc[window:].to_numpy()).all():
        raise ValueError('指标无法计算，可能存在零波动或数据缺口')
    return days.to_numpy(), values.to_numpy()

def _mapping_result(means):
    # Strong trend requires directional efficiency, not low volatility alone.
    up=np.flatnonzero(means[:,2]>0); down=np.flatnonzero(means[:,2]<0)
    if len(up)!=2 or len(down)!=2: return None, "方向效率未形成两正两负"
    if np.any(means[up,0]<=0) or np.any(means[down,0]>=0): return None, "收益均值与方向效率符号不一致"
    up=up[np.argsort(means[up,2])]; down=down[np.argsort(means[down,2])]
    if min(abs(means[up[1],2]-means[up[0],2]),abs(means[down[1],2]-means[down[0],2]))<0.05: return None, "同方向状态效率差低于 0.05"
    return {int(up[1]):LABELS[0],int(up[0]):LABELS[1],int(down[1]):LABELS[2],int(down[0]):LABELS[3]}, "通过"

def _mapping(means):
    return _mapping_result(means)[0]


def observe(dates, features, *, window_diagnostics=None, train_window=252, refit_every=20, seed=17, min_confidence=0.55):
    dates=np.asarray(dates); x=np.asarray(features,float)
    if x.shape!=(len(dates),3) or train_window<100 or refit_every<1 or not 0.25<=min_confidence<=1:
        raise ValueError('模型参数或输入维度无效')
    valid=np.flatnonzero(np.isfinite(x).all(axis=1))
    if not len(valid): raise ValueError('没有可用观测')
    first=int(valid[0])
    if not np.isfinite(x[first:]).all(): raise ValueError('观测序列存在缺口')
    if len(x)-first<=train_window: raise ValueError('训练数据不足')
    rows=[]; model=None; mapping=None; alpha=None
    for day in range(first+train_window,len(x)):
        if (day-first-train_window)%refit_every==0:
            train=x[day-train_window:day]
            mean=train.mean(axis=0); scale=train.std(axis=0)
            if (scale<1e-10).any(): raise ValueError('训练窗口特征退化')
            model=GaussianHMM(n_components=4,covariance_type='diag',n_iter=200,tol=1e-3,random_state=seed,min_covar=1e-4)
            model.fit((train-mean)/scale)
            if not model.monitor_.converged or model.monitor_.iter>=model.n_iter or not np.isfinite(model.means_).all():
                raise ValueError('HMM 未收敛或参数无效')
            means=model.means_*scale+mean
            mapping, reason=_mapping_result(means)
            if window_diagnostics is not None:
                occupancy=model.predict_proba((train-mean)/scale).sum(axis=0)
                deviations=np.sqrt(np.diagonal(model.covars_,axis1=1,axis2=2))*scale
                window_diagnostics.append(dict(
                    training_start=str(dates[day-train_window]),training_end=str(dates[day-1]),
                    train_sessions=train_window, v1_reason=reason,
                    means=means.tolist(),deviations=deviations.tolist(),
                    occupancy=occupancy.tolist(),self_transition=np.diag(model.transmat_).tolist()))
            # Recompute filtered posterior through the training prefix. No smoothing.
            emissions=model._compute_log_likelihood((train-mean)/scale)
            alpha=np.log(np.maximum(model.startprob_,1e-300))+emissions[0]; alpha-=logsumexp(alpha)
            trans=np.log(np.maximum(model.transmat_,1e-300))
            for emission in emissions[1:]:
                alpha=logsumexp(alpha[:,None]+trans,axis=0)+emission; alpha-=logsumexp(alpha)
            fit_end=str(dates[day-1]); matrix=model.transmat_.tolist()
        emission=model._compute_log_likelihood(((x[day]-mean)/scale)[None,:])[0]
        alpha=logsumexp(alpha[:,None]+trans,axis=0)+emission; alpha-=logsumexp(alpha)
        probs=np.exp(alpha); best=int(probs.argmax())
        usable=bool(mapping and probs[best]>=min_confidence)
        rows.append({'date':str(dates[day]),'training_end':fit_end,'state':mapping[best] if usable else '未确定',
                     'probabilities':{mapping[i]:float(probs[i]) for i in range(4)} if mapping else None,
                     'raw_probabilities':probs.tolist(),'mapping_status':'MAPPED' if mapping else 'AMBIGUOUS',
                     'confidence':float(probs[best]),'transition_matrix_raw':matrix})
    return rows

def report(market, calendar, start, end, *, market_id, window_diagnostics=None, **kwargs):
    if not market_id.strip(): raise ValueError('必须明确市场序列标识')
    market_hash, calendar_hash=digest(market),digest(calendar)
    dates, features=observations(market,calendar,start,end)
    rows=observe(dates,features,window_diagnostics=window_diagnostics,**kwargs)
    if digest(market)!=market_hash or digest(calendar)!=calendar_hash:
        raise ValueError('输入文件在计算期间变化')
    return {'schema':'hmm-market-observation/v1','scope':{'start':start,'end':end,
        'market_sha256':market_hash,'calendar_sha256':calendar_hash,'market_id':market_id,
        'availability':'当日收盘后；用于交易时必须按执行时点延迟', 'parameters':kwargs},
        'rows':rows,'production_use_allowed':False,'interpretation':'研究分层观察；非择时信号或证书'}
