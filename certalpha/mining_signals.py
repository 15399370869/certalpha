"""Fixed transformations for a point-in-time A-share development study."""
import numpy as np
import pandas as pd
from functools import cached_property, lru_cache


def peers(returns, groups):
    """Equally weighted leave-one-out contemporaneous return, no fallback."""
    data = returns.to_numpy(dtype=float)
    result = np.full_like(data, np.nan)
    for i, (r, g) in enumerate(zip(data, groups.to_numpy())):
        codes,_ = pd.factorize(g)
        valid = (codes>=0)&np.isfinite(r)
        k = codes[valid]
        count = np.bincount(k)[k]-1
        total = np.bincount(k, weights=r[valid])[k]-r[valid]
        result[i,valid] = np.divide(total,count,out=np.full_like(total,np.nan),where=count>0)
    return pd.DataFrame(result,index=returns.index,columns=returns.columns)


def z(x):
    return x.sub(x.mean(axis=1),axis=0).div(x.std(axis=1).replace(0,np.nan),axis=0)


class Signals:
    def __init__(self,panel,industry):
        self.members = panel['universe_member'].eq(True)
        self.industry = industry.where(self.members)
        self.close = panel['close']
        self.r = self.close.pct_change(fill_method=None).where(self.members)
        self.volume = panel['volume'].where(self.members)
        self.amount = panel['amount'].where(self.members)

    @cached_property
    def market(self):
        r = self.r
        return r.rsub(r.sum(axis=1),axis=0).div((r.count(axis=1)-1).clip(lower=1),axis=0)

    @cached_property
    def sector(self):
        return peers(self.r,self.industry)

    @lru_cache(maxsize=12)
    def exposures(self,n,sector):
        # Rolling OLS with intercept via centred second moments, common rows only.
        r,m = self.r,self.market
        valid = m.notna() & r.notna()
        if sector:
            valid &= self.sector.notna()
        def mean(x):
            return x.where(valid).rolling(n,min_periods=max(3,int(np.ceil(n*.8)))).mean()
        def cov(x,y):
            return mean(x*y)-mean(x)*mean(y)
        mm,rm,rr = cov(m,m), cov(r,m), cov(r,r)
        explained = rm**2/mm.where(mm>1e-14)
        if sector:
            g = self.sector
            gm = cov(g,m)
            gg = cov(g,g)-gm**2/mm
            explained += (cov(r,g)-rm*gm/mm)**2/gg.where(gg>1e-14)
        var = rr-explained
        return (rm/mm.where(mm>1e-14)).where(valid), -np.sqrt(var.where(var>=0)).where(valid)

    def build(self,expr):
        name,num = expr[:-1].split('(')
        n = int(num)
        r = self.r
        roll = dict(window=n,min_periods=int(np.ceil(n*.8)))
        low = -r.rolling(**roll).std(ddof=0)
        controls = [low]
        alt = low
        if name in ('specific','market_resid'):
            x = self.exposures(n,name=='specific')[1]
            if name=='specific':
                alt = self.exposures(n,False)[1]
                controls.append(alt)
        elif name in ('downside','asymmetry'):
            down = (r.clip(upper=0)**2).rolling(**roll).mean().pow(.5)
            up = (r.clip(lower=0)**2).rolling(**roll).mean().pow(.5)
            freq = r.lt(0).astype(float).where(r.notna()).rolling(**roll).mean()
            controls.append(freq)
            x = -down if name=='downside' else up-down
        elif name in ('liquid_lowvol','illiquid_lowvol'):
            amt = self.amount.rolling(**roll).mean()
            liq = np.log(amt.where(amt>0)).where(self.members)
            controls.append(liq)
            u,l = z(low.where(self.members)), z(liq)
            alt = u+l
            x = alt + (1 if name=='liquid_lowvol' else -1)*u*l
        elif name in ('highvol_reversal','lowvol_reversal'):
            rev = (1-self.close/self.close.shift(n)).where(self.members)
            ratio = self.volume/self.volume.shift(1).rolling(20,min_periods=16).mean()
            ratio = np.log(ratio.where((ratio>0)&np.isfinite(ratio)))
            controls = [rev,ratio]
            u,l = z(rev), z(ratio)
            alt = u+l
            x = alt + (1 if name=='highvol_reversal' else -1)*u*l
        else:
            raise ValueError('未知研究公式')
        return x.where(self.members&r.notna()).replace([np.inf,-np.inf],np.nan),alt,controls
