"""Budget-matched development comparison of feature sets, models and joint changes."""
from itertools import product
from pathlib import Path
import numpy as np

from .research_comparison_v1 import OUT, Market, PROTOCOL, digest, read, write

SETS = [
    (("reversal",5),("low_vol",20)), (("momentum",20),("volume_contraction",10)),
    (("reversal",10),("range_contraction",20)), (("low_vol",40),("volume_contraction",20))]
MODELS = ["equal","ridge1","ridge100","ridge10000"]
GRIDS = {"factor_only":[(i,"equal") for i in range(4)],"model_only":[(0,k) for k in MODELS],
         "joint":[(i,k) for i,k in product((0,1),("equal","ridge100"))]}


def train_labels(close,member,year=2021):
    # A signal at t enters at close t+1 and exits at t+6. Slice BEFORE shifting:
    # labels near year end cannot use prices from the next window.
    c=close.loc[str(year)]
    return (c.shift(-6)/c.shift(-1)-1).where(member.loc[c.index])


def fit_score(m,fs,model):
    xs=[m.feature(*f) for f in SETS[fs]]
    if model=="equal":return sum(xs)/len(xs),dict(model=model,weights=[.5,.5])
    label=train_labels(m.close,m.member)
    X=np.stack([x.loc[label.index].to_numpy().ravel() for x in xs],axis=1)
    y=label.to_numpy().ravel()
    ok=np.isfinite(X).all(axis=1)&np.isfinite(y)
    X,y=X[ok],y[ok]
    if len(y)<100:raise ValueError("训练标签不足")
    mu=X.mean(axis=0);yc=y-y.mean();xc=X-mu
    alpha=float(model.removeprefix("ridge"))
    w=np.linalg.solve(xc.T @ xc+alpha*np.eye(len(xs)),xc.T @ yc)
    return sum((x-u)*v for x,u,v in zip(xs,mu,w))+y.mean(),dict(model=model,weights=w.tolist(),n=len(y),label_year=2021)


def run(out=OUT):
    m=Market(out); root=out/"joint";root.mkdir()
    plan=dict(protocol=PROTOCOL,feature_sets=SETS,models=MODELS,grid=GRIDS,
              selection="max 2022 net_return, tie by registered order",data_sha256=read(out/"panel_meta.json")["sha256"],
              code_sha256=digest(Path(__file__)),market_code_sha256=digest(Path(__file__).with_name("research_comparison.py")))
    write(root/"protocol.json",plan)
    selected={};all_runs={};scores={}
    common=m.member.copy()
    for feature_set in SETS:
        for a,w in feature_set:common &= m.feature(a,w).notna()
    for arm,grid in GRIDS.items():
        trials=[]
        for fs,model in grid:
            score,fit=fit_score(m,fs,model)
            score=score.where(common)
            scores[fs,model]=score
            trials.append(dict(feature_set=fs,model=model,fit=fit,development=m.run(score,2022)))
        all_runs[arm]=trials
        selected[arm]=max(range(len(trials)),key=lambda i:trials[i]["development"]["net_return"])
    write(root/"selection.json",dict(trials=all_runs,selected=selected))
    result={}
    for arm,i in selected.items():
        fs,model=GRIDS[arm][i]
        result[arm]=dict(feature_set=fs,model=model,comparison=m.run(scores[fs,model],2023))
    write(root/"results.json",dict(protocol_sha256=digest(root/"protocol.json"),selection_sha256=digest(root/"selection.json"),
        results=result,final_holdout_used=False,scope="development; overlapping configs across arms are intentional"))


if __name__=="__main__":run()
