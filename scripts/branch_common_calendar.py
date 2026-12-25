"""Post-hoc common-calendar and multiple-comparison sensitivity for frozen proposals."""
from run_branch_ablation import *
def sensitivity(out):
    import math
    results=json.loads((out/'validation.json').read_text('utf8'))
    d=load('2021-08','2023-08-07');ix=d['close'].loc['2022':].index
    test={k:v.loc[ix] for k,v in d.items()};y=build_fwd_returns(d['close'],H,d['open']).loc[ix];base=score(d,'trend',60).loc[ix]
    br,_,_=simulation(base,test,y);cand={}
    for g in results.values():
        for r in g['rows']:
            k=r['expression']
            if k not in cand:cand[k]=simulation((base+score(d,r['family'],r['window']).loc[ix])/2,test,y)[0]-br
    panel=pd.DataFrame(cand).dropna();n=len(panel);x=panel.to_numpy();rng=np.random.default_rng(123)
    idx=(rng.integers(n,size=(10000,math.ceil(n/4),1))+np.arange(4))%n
    draws=x[idx.reshape(10000,-1)[:,:n]].mean(axis=1)
    lower=np.quantile(draws,.025/len(cand),axis=0)
    write(out/'common_calendar.json',dict(status='post_hoc_sensitivity',n_dates=n,dates=list(panel.index),n_unique=len(cand),
        interval='circular 4-cycle block bootstrap, 10000 draws, Bonferroni lower endpoint across all formulas',
        rows={k:dict(mean=float(x[:,i].mean()),adjusted_lower=float(lower[i])) for i,k in enumerate(panel.columns)}))
if __name__=='__main__':sensitivity(Path(sys.argv[1]))
