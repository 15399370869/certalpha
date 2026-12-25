"""Bounded incumbent/challenger loop for development research. No account authority."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Policy:
    windows: tuple = (3,5,8,12,16,20,30,40)
    baseline: int = 5
    budget: int = 5
    min_pairs: int = 40
    min_coverage: float = .80
    min_net_gain: float = .0005
    max_ic_loss: float = .0025

    def __post_init__(self):
        if (not self.windows or any(type(w)!=int or w<1 for w in self.windows)
            or tuple(sorted(set(self.windows)))!=self.windows or self.baseline not in self.windows
            or type(self.budget)!=int or not 1<=self.budget<len(self.windows)
            or self.min_pairs<1 or not 0<self.min_coverage<=1 or not self.min_net_gain>0
            or not self.max_ic_loss>=0):
            raise ValueError('invalid research policy')

def next_window(policy, incumbent, seen):
    """Choose the nearest untested horizon in log time, starting from last keep."""
    menu=set(policy.windows)-set(seen)
    if not menu:return None
    return min(menu,key=lambda w:(abs(math.log(w/incumbent)),w))

def compare(policy, root, parent, child):
    """Use identical date intersections for all three legs, retaining coverage denominators."""
    import pandas as pd
    if not root['schedule'].equals(parent['schedule']) or not root['schedule'].equals(child['schedule']):
        raise ValueError('execution calendars differ')
    def aligned(field):
        legs=[x[field] for x in (root,parent,child)]
        if any(not a.index.is_unique or not a.index.is_monotonic_increasing for a in legs):
            raise ValueError('ambiguous dates')
        if field=='net' and any(not a.index.isin(root['schedule']).all() for a in legs):
            raise ValueError('unexpected execution dates')
        df=pd.concat(legs,axis=1,keys=['root','parent','child']).dropna()
        if not all(math.isfinite(float(x)) for x in df.to_numpy().flat):raise ValueError('nonfinite evidence')
        return df
    net,ic=aligned('net'),aligned('ic')
    n=len(net); total=len(root['schedule'])
    stats=dict(n_pairs=n,n_scheduled=total,n_ic=len(ic))
    if total==0 or n<max(policy.min_pairs,math.ceil(total*policy.min_coverage)) or len(ic)<policy.min_pairs:
        return 'insufficient','too_few_common_observations',stats
    if not all(x['ic'].index.equals(root['ic'].index) for x in (parent,child)) or len(ic)!=len(root['ic']):
        return 'insufficient','different_ic_dates',stats
    dr=float((net.child-net.root).mean());dp=float((net.child-net.parent).mean())
    ci=float(ic.child.mean());ip=float((ic.child-ic.parent).mean());ir=float((ic.child-ic.root).mean())
    stats.update(parent_net_delta=dp,root_net_delta=dr,child_ic=ci,parent_ic_delta=ip,root_ic_delta=ir)
    if min(dr,dp)<policy.min_net_gain:return 'discard','net_gain_below_minimum',stats
    if ci<=0 or min(ip,ir)<-policy.max_ic_loss:return 'discard','ic_guard_failed',stats
    return 'keep','development_thresholds_met',stats

def run(policy, evaluate, emit, describe, *, proposer=next_window):
    """Proposal emitted before evaluation. A failed baseline aborts the campaign."""
    root=policy.baseline
    emit('proposal',dict(trial=0,parent=None,window=root,description='frozen baseline'))
    try: baseline=evaluate(root)
    except Exception as e:
        emit('decision',dict(trial=0,window=root,status='crash',reason=type(e).__name__));raise
    emit('decision',dict(trial=0,window=root,status='baseline',ic_days=len(baseline['ic']),net_cycles=len(baseline['net'])))
    incumbent=root;parent=baseline;seen={root}
    for trial in range(1,policy.budget+1):
        w=proposer(policy,incumbent,frozenset(seen))
        if w not in policy.windows or w in seen:raise ValueError('invalid or repeated proposal')
        detail=describe(incumbent,w);prev=incumbent;seen.add(w)
        emit('proposal',dict(trial=trial,parent=prev,window=w,description=detail))
        try:
            child=evaluate(w);status,reason,stats=compare(policy,baseline,parent,child)
        except Exception as e:
            status,reason,stats='crash',type(e).__name__+': '+str(e)[:300],{}
        if status=='keep':incumbent,parent=w,child
        emit('decision',dict(trial=trial,parent=prev,window=w,status=status,reason=reason,incumbent=incumbent,**stats))
    return incumbent
