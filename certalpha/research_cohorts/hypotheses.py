"""V2.20 and V2.23. Typed economic interventions with predeclared falsifiers."""
from dataclasses import asdict,dataclass
import ast
import hashlib

import numpy as np
import pandas as pd

from ..economic_hypotheses import HYPOTHESES
from ..factor_diagnostics import H
from ..factor_repair import MechanismFormula,residual
from ..research_v215 import _score
from ..search_evidence_journal import digest
from . import POLICY

WINDOWS=(3,5,8,12,20,30,40)
EVENT_WINDOWS=(20,40,60)
EVENTS=("guidance","filing","revision")
CHANNELS={
    "plain":("直接检验","原有预测在不同股票样本中应保持方向。"),
    "peer":("行业内资金再配置","若资金在同行之间重新配置，行业内的相对强弱应比跨行业绝对强弱更有预测力。"),
    "independent":("趋势交易之外的需求","若趋势资金掩盖了独立需求，剔除与六十日趋势同步的部分后应更有效。"),
    "depth":("流动性承接","若持续成交能承接卖盘，活跃资金支持下的信号应更容易兑现。"),
    "steady":("稳定资金参与","若短期交易冲击扭曲价格，成交资金更稳定时原有预测应更可靠。"),
    "guidance":("预告信号确认","若公司的业绩预告改变现金流预期，正向预告支持的信号应更持久，负向预告应削弱信号。"),
    "filing":("财报披露后延续","若市场逐步消化财报，披露后首个交易日的价格反应应加强同向信号。"),
    "revision":("盈利预期修正扩散","若预测调整扩散缓慢，同一机构上调同一年度每股收益预期应支持同向信号。"),
}
REPAIR={
    "structure":("peer","independent"),
    "style":("independent","peer"),
    "blend":("independent","peer"),
    "fees":("depth","steady"),
    "delay":("steady","depth"),
    "unstable":("steady","peer"),
    "direction":("peer","independent"),
    "unexplained":("depth","peer"),
    "component":("independent","steady"),
}
REASONS={"structure":"股票池结构差异","style":"共同风格解释","fees":"费用侵蚀",
         "delay":"入场延迟敏感","unstable":"统计不稳定","blend":"合成 IC 失效",
         "coverage":"证据覆盖不足","direction":"单式 IC 失效","unexplained":"增量不足，归因未明",
         "component":"简化对照未被超过","duplicate":"持仓高度相似"}
PRIORITY=("fees","delay","structure","style","blend","direction","component","unstable","unexplained")


def drivers(family):
    return [k for k,h in HYPOTHESES.items() if h.family==family]


@dataclass(frozen=True)
class Idea:
    driver: str
    window: int
    channel: str="plain"

    def __post_init__(self):
        if (self.driver not in HYPOTHESES or self.channel not in CHANNELS or
            type(self.window) is not int or self.window not in (EVENT_WINDOWS if self.channel in EVENTS else WINDOWS)):
            raise ValueError("unregistered cohort hypothesis")

    @property
    def family(self):
        return HYPOTHESES[self.driver].family

    @property
    def mechanism(self):
        return self.driver+"/"+self.channel

    @property
    def formula(self):
        # Keep the legacy time-series language unchanged. Event horizon is separate.
        w=min(self.window,40)
        return MechanismFormula(self.family,window=w,mechanism=self.driver)

    def code(self):
        return dict(expression=self.formula.code()["expression"],channel=self.channel,
                    event_days=self.window if self.channel in EVENTS else None)

    def describe(self):
        h=HYPOTHESES[self.driver]
        title,prediction=CHANNELS[self.channel]
        return dict(spec=asdict(self),family=h.family,mechanism=self.mechanism,code=self.code(),
                    name=h.name if self.channel=="plain" else title+" · "+h.name,
                    prediction=h.prediction+prediction,identity=canonical(self.code()))


def canonical(code):
    """Normalize commutative operations and safe positive outer rank-preserving rescalings."""
    tree=ast.parse(code["expression"],mode="eval").body
    def number(x):
        return isinstance(x,ast.Constant) and type(x.value) in (float,int) and np.isfinite(x.value)
    while True:
        if isinstance(tree,ast.UnaryOp) and isinstance(tree.op,ast.UAdd):
            tree=tree.operand
        elif isinstance(tree,ast.BinOp) and isinstance(tree.op,(ast.Mult,ast.Div)) and number(tree.right) and tree.right.value>0:
            tree=tree.left
        elif isinstance(tree,ast.BinOp) and isinstance(tree.op,ast.Mult) and number(tree.left) and tree.left.value>0:
            tree=tree.right
        elif isinstance(tree,ast.BinOp) and isinstance(tree.op,(ast.Add,ast.Sub)) and number(tree.right):
            tree=tree.left
        elif (isinstance(tree,ast.Call) and isinstance(tree.func,ast.Name)
              and tree.func.id=="rank" and len(tree.args)==1 and not tree.keywords):
            tree=tree.args[0]
        else:
            break
    def norm(x):
        if isinstance(x,ast.BinOp):
            args=[norm(x.left),norm(x.right)]
            if isinstance(x.op,(ast.Add,ast.Mult)):
                args.sort(key=repr)
            return [type(x.op).__name__,*args]
        if isinstance(x,ast.Call):
            return ["call",norm(x.func),[norm(a) for a in x.args]]
        return ast.dump(x)
    return digest(dict(code,expression=norm(tree)))


def rank_fingerprint(scores):
    """All development dates, identities and ties. Label-free and sign sensitive."""
    h=hashlib.sha256()
    for group,x in sorted(scores.items()):
        h.update(digest([group,[str(d) for d in x.index],list(x.columns)]).encode())
        twice=(2*x.rank(axis=1,method="average")).fillna(0).to_numpy(dtype="<i4")
        h.update(twice.tobytes())
    return h.hexdigest()


def _demean(x,sector):
    rows=np.arange(len(x))[:,None]
    g=sector.to_numpy(dtype=float)
    a=x.to_numpy(dtype=float)
    ok=np.isfinite(g)&np.isfinite(a)&(g>=0)&(g<100)
    indices=(100*rows+np.where(ok,g,0).astype(int))[ok]
    count=np.bincount(indices)
    means=np.bincount(indices,weights=a[ok])/count.clip(min=1)
    out=np.full_like(a,np.nan)
    out[ok]=np.where(count[indices]>=3,a[ok]-means[indices],np.nan)
    return pd.DataFrame(out,index=x.index,columns=x.columns)


def event_leg(sample,channel,window):
    """Most recent observable impulse; no exposure outside the lifespan of that impulse."""
    z=sample.period
    x=sample.news[channel]
    if channel=="filing":
        # A suspended stock cannot supply a release reaction.
        price=z.data["close"]
        x=(price/price.shift(1)-1).where(x.notna() & z.eligible)
    # Carry is bounded by trading sessions. A missing record is never a zero EPS forecast.
    if channel=="revision":
        x=x.groupby(x.index.year).ffill(limit=window-1)
    else:
        x=x.ffill(limit=window-1)
    return np.sign(x.loc[z.ix])


def signal(sample,idea):
    z=sample.period
    driver=_score(z,idea.formula)
    channel=idea.channel
    if channel=="plain":
        return driver,{},None
    control={}
    count=None
    if channel=="peer":
        joint=_demean(driver,sample.sector.loc[z.ix])
    elif channel=="independent":
        joint=residual(driver,z.base)
    else:
        if channel in EVENTS:
            leg=event_leg(sample,channel,idea.window).where(driver.notna())
            live=leg.fillna(0).ne(0).iloc[:-H:H]
            count=dict(dates=int(live.any(axis=1).sum()),names=int(live.any(axis=0).sum()),
                       exposures=int(live.to_numpy().sum()))
            # Inactive or unobserved events leave the base driver unchanged. The neutral
            # weight is explicit; event support is tested separately before retention.
            modifier=1+.5*leg.fillna(0)
        elif channel=="depth":
            amount=z.data["amount"]
            modifier=amount.rolling(20).mean().loc[z.ix].where(driver.notna()).rank(axis=1,pct=True)+.5
        else:
            amount=z.data["amount"]
            variation=amount.rolling(20).std()/(amount.rolling(20).mean()+1)
            modifier=(-variation.loc[z.ix]).where(driver.notna()).rank(axis=1,pct=True)+.5
        joint=driver*modifier
        control["channel"]=modifier
        control["additive"]=driver+modifier
    control["driver"]=driver
    mask=joint.notna() & driver.notna()
    # Compare the intervention and its rivals on identical eligible stocks.
    rivals={k:v.where(mask).rank(axis=1,pct=True) for k,v in control.items()}
    return joint.where(mask).rank(axis=1,pct=True),rivals,count


def supported(count):
    return count is None or (count["dates"]>=POLICY["min_event_dates"] and
        count["names"]>=POLICY["min_event_names"] and count["exposures"]>=POLICY["min_event_exposures"])
