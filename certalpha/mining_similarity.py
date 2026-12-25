"""Local similarity of development scores. No labels, portfolios or model feedback."""
from threading import Lock

import numpy as np
import pandas as pd

from .mining_proposals import FAMILIES, menu
from .mining_signals import Signals
from .next_hypotheses import digest

# Same descriptive cutoffs as signal_neighbors. None of them are admission rules.
MIN_DAYS=20
MIN_STOCKS=30
THRESHOLD=.95
VERSION='mining-similarity/v1'
KNOWN={expr for name in FAMILIES for expr in menu(name)}
LOCK=Lock()
_cache=None


class Ranked:
    """Cache average ranks, preserving ties and the exact day-by-stock missing mask."""
    def __init__(self,frame):
        if not frame.index.is_unique or not frame.columns.is_unique or not frame.index.is_monotonic_increasing:
            raise ValueError('查重需要唯一证券和有序交易日')
        self.index,self.columns=frame.index,frame.columns
        self.valid=np.isfinite(frame.to_numpy(dtype=float))
        self.ranks=frame.where(self.valid).rank(axis=1,method='average').fillna(0.).to_numpy(dtype=float)

    def restrict(self,common):
        # Removing names preserves order, but changes ranks. Recompute *only*
        # rows with extra exclusions; re-ranking the old ranks preserves ties.
        changed=np.any(self.valid!=common,axis=1)
        if not changed.any():
            return self.ranks
        ranks=self.ranks.copy()
        part=np.where(common[changed],ranks[changed],np.nan)
        ranks[changed]=pd.DataFrame(part).rank(axis=1,method='average').fillna(0.).to_numpy()
        return ranks


def measure(left,right,k,step):
    """The same Spearman estimator as daily_cross_section_similarity on pairwise common stocks."""
    if not isinstance(left,Ranked):
        left=Ranked(left)
    if not isinstance(right,Ranked):
        if not right.index.is_monotonic_increasing:
            raise ValueError('查重日期未排序')
        right=Ranked(right.reindex(index=left.index,columns=left.columns))
    if k<1 or step<1 or not left.index.equals(right.index) or not left.columns.equals(right.columns):
        raise ValueError('信号未对齐或调仓参数错误')
    common=left.valid & right.valid
    n=common.sum(axis=1)
    a,b=left.restrict(common),right.restrict(common)
    # With mean ranks, the sum of each common row is n(n+1)/2, even for ties.
    offset=n*((n+1)/2.)**2
    vx=np.einsum('ij,ij->i',a,a)-offset
    vy=np.einsum('ij,ij->i',b,b)-offset
    valid=(n>=MIN_STOCKS)&(vx>0)&(vy>0)
    count=int(valid.sum())
    out=dict(flag='insufficient',rank_days=count,mean=None,absolute=None,overlap=None,
             rebalance_days=0,tied_days=0,thin_days=0,calendar_days=len(n[::step]),
             min_common=int(n[valid].min()) if count else 0)
    if count<MIN_DAYS:
        return out
    cov=np.einsum('ij,ij->i',a,b)-offset
    rho=np.clip(cov[valid]/np.sqrt(vx[valid]*vy[valid]),-1.,1.)
    avg=float(np.mean(rho))
    absolute=float(np.mean(np.abs(rho)))
    flag=('same' if avg>=THRESHOLD else 'inverse' if avg<=-THRESHOLD else
          'mixed' if absolute>=THRESHOLD else 'ordinary')
    out.update(mean=round(avg,8),absolute=round(absolute,8),flag=flag)
    # Keep the fixed rebalance calendar, including gaps. A tie across the
    # boundary gives either more or fewer than k names above the cutoff.
    days=np.flatnonzero(valid[::step])*step
    thin=n[days]<2*k
    out['thin_days']=int(thin.sum())
    days=days[~thin]
    cutoff=n[days,None]-k
    x,y=a[days]>cutoff,b[days]>cutoff
    clean=(x.sum(axis=1)==k)&(y.sum(axis=1)==k)
    out['tied_days']=int((~clean).sum())
    out['rebalance_days']=int(clean.sum())
    if out['rebalance_days']>=max(1,(MIN_DAYS+step-1)//step):
        out['overlap']=round(float((x&y).sum(axis=1)[clean].mean()/k),8)
    return out


def simple_name(expr):
    op,n=expr[:-1].split('(')
    if op=='specific':
        return f'market_resid({n})'
    if 'reversal' in op:
        return f'反转({n}) + 相对成交量(20) · 无交互'
    if 'liquid_lowvol' in op:
        return f'低波动({n}) + 成交额({n}) · 无交互'
    return f'普通低波动({n})'


class Screen:
    """One process-local cache of immutable scores and scalar comparisons, never trial outcomes."""
    def __init__(self,key,plan,panel,industry):
        from scripts.validation_study import signal
        self.key=key
        self.top=plan['top_n']
        self.step=plan['horizon']
        train=panel.loc[:plan['screen_end']]
        self.dates=train.loc[plan['screen_start']:].index[:-self.step]
        self.model=Signals(train,industry.loc[train.index])
        self.members=self.model.members.loc[self.dates]
        self.base=plan['pool'][0]['expression']
        self.values={self.base:Ranked(signal(self.base,train).loc[self.dates].where(self.members))}
        self.pairs={}
        self.loaded=set()

    def load(self,expr):
        if expr in self.loaded:
            return
        if expr not in KNOWN:
            raise ValueError('查重公式未在开发菜单登记')
        x,alt,_=self.model.build(expr)
        self.values[expr]=Ranked(x.loc[self.dates].where(self.members))
        if simple_name(expr) not in self.values:
            self.values[simple_name(expr)]=Ranked(alt.loc[self.dates].where(self.members))
        self.loaded.add(expr)

    def compare(self,a,b):
        key=tuple(sorted((a,b)))
        if key not in self.pairs:
            self.pairs[key]=measure(self.values[a],self.values[b],self.top,self.step)
        return dict(self.pairs[key],expression=b)


def nearest(rows):
    return sorted((r for r in rows if r['absolute'] is not None),
                  key=lambda r:(-r['absolute'],-abs(r['mean']),r['expression']))


def report(plan,review,records,panel,industry):
    """Rebuild comparable scores from the verified snapshot, not from old return reports."""
    global _cache
    if review['budget']['mode']=='blind':
        return dict(version=VERSION,status='blind',rows={})
    tasks=[group['task'] for group in review['families'].values()]
    targets=sorted({e for t in tasks for e in t['allowed']+t['focus'] if e in KNOWN})
    if not targets:
        return dict(version=VERSION,status='empty',rows={})
    history={expr:[dict(study=r['study'],ref=a['ref'],sha=r['sha'],role=a['role'])
                   for r in entries for a in r.get('attempts',[]) if a.get('scored')]
             for expr,entries in records.items() if expr in KNOWN}
    history={k:v for k,v in history.items() if v}
    key=digest([VERSION,plan['data_sha256'],plan['code'],plan['pool'],plan['screen_start'],
                plan['screen_end'],plan['top_n'],plan['horizon'],plan['protocols']])
    with LOCK:
        if _cache is None or _cache.key!=key:
            _cache=Screen(key,plan,panel,industry)
        data=_cache
        for expr in sorted(set(targets)|history.keys()):
            data.load(expr)
        rows={}
        for expr in targets:
            historical=[data.compare(expr,e) for e in history if e!=expr]
            ranked=nearest(historical)
            peers=nearest(data.compare(expr,e) for e in targets if e!=expr)
            overlaps=[r for r in historical if r['overlap'] is not None]
            most=min(overlaps,key=lambda r:(-r['overlap'],r['expression']),default=None)
            shown=ranked[:3]
            if most and most not in shown:
                shown.append(most)
            rows[expr]=dict(history=[dict(r,evidence=history[r['expression']]) for r in shown],
                tested=len(historical),comparable=len(ranked),highest_overlap=most and most['expression'],
                peer=peers[0] if peers else None,pool=data.compare(expr,data.base),
                simple=data.compare(expr,simple_name(expr)))
        dates=data.dates
    any_valid=any(row['history'] or row['peer'] or row['pool']['absolute'] is not None
                  or row['simple']['absolute'] is not None for row in rows.values())
    info=dict(version=VERSION,status='computed' if any_valid else 'insufficient',
              rows=rows,start=str(dates[0])[:10] if len(dates) else None,
              end=str(dates[-1])[:10] if len(dates) else None,days=len(dates),source=key,
              universe=plan['universe'],membership='point_in_time',screen=plan['screen'],
              data_sha256=plan['data_sha256'],code_digest=digest(plan['code']),protocols=plan['protocols'],
              comparison='pairwise_common_rank_and_target_overlap',uses_returns_labels=False,
              threshold=THRESHOLD,step=plan['horizon'],top=plan['top_n'],min_days=MIN_DAYS,
              min_stocks=MIN_STOCKS,min_overlap_days=max(1,(MIN_DAYS+plan['horizon']-1)//plan['horizon']))
    return dict(info,fingerprint=digest(info))
