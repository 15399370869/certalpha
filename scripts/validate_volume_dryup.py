"""Offline study of the four previously frozen volume-dryup windows."""
import argparse
import json
from pathlib import Path
import sys
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_autoresearch_v2 import inputs,period,sha
from certalpha.factor_repair import Formula,MechanismFormula,execute
from certalpha.autoresearch_layers import returns
from certalpha.mechanism_stress import Tape,baskets,portfolio,interval

WINDOWS=(5,8,12,13)
VARIANTS={"standard":(1,0),"stress":(1,10),"delay":(2,10)}


def study(out):
    config=json.loads((out/"plan.json").read_bytes())["dryup"]
    if list(WINDOWS)!=config["windows"] or config["long"]!=40:
        raise ValueError("frozen windows changed")
    dest=out/"dryup"
    paths=[Path(__file__),ROOT/"scripts/run_branch_ablation.py",ROOT/"scripts/run_autoresearch_v2.py",
           ROOT/"scripts/run_bounded_factor_research.py"]
    paths.extend(ROOT/"certalpha"/(f+".py") for f in ("factor_repair","economic_hypotheses",
        "factor_diagnostics","mechanism_stress","orchestrator","autoresearch_layers","panel_loader"))
    binding=dict(config=config,code={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                 inputs=inputs(),variants=VARIANTS,block=4,draws=5000,seed=214)
    dest.mkdir(exist_ok=False)
    with (dest/"binding.json").open("x",encoding="utf8") as f:
        json.dump(binding,f,indent=2)
    for path in paths:
        target=dest/"snapshot"/(path.relative_to(ROOT).as_posix()+".txt")
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(path.read_bytes())
    paths_out=[]
    deltas=[]
    legacy=[]
    for era,dates in config["periods"].items():
        for bucket in config["buckets"]:
            z=period(dates,bucket)
            tape=Tape.from_panel(z.test)
            def signal(f):
                return execute(f,z.panel,z.eligible,z.data).loc[z.ix]
            root=signal(Formula("volume"))
            # Same signal-day universe for each tradability comparison.
            equal=z.test["close"].where(z.eligible.loc[z.ix])
            signals={"root":root,"root_blend":(root+z.base)/2,"trend":z.base}
            for window in WINDOWS:
                x=signal(MechanismFormula("volume",window=window,mechanism="volume_dryup"))
                signals[f"single_{window}"]=x
                signals[f"blend_{window}"]=(x+z.base)/2
            original={name:returns(x,z,20) for name,x in signals.items()}
            for w in WINDOWS:
                pair=pd.concat([original["blend_"+str(w)],original["root_blend"]],axis=1).dropna()
                legacy.append(dict(era=era,bucket=bucket,window=w,n=len(pair),scheduled=len(z.schedule),
                    enough=len(pair)>=max(40,.8*len(z.schedule)),
                    bp=(pair.iloc[:,0]-pair.iloc[:,1]).mean()*1e4))
            for width in config["widths"]:
                picks={k:baskets(x,width) for k,x in signals.items()}
                picks["equal"]=baskets(equal,None)
                for variant,(entry,cost) in VARIANTS.items():
                    meta=dict(era=era,bucket=bucket,width=width,variant=variant)
                    paths={k:portfolio(tape,p,entry=entry,extra_bp=cost) for k,p in picks.items()}
                    for name,path in paths.items():
                        paths_out.append(path.reset_index().assign(**meta,leg=name))
                    for layer in ("single","blend"):
                        group=[layer+"_"+str(w) for w in WINDOWS]
                        benchmarks=["trend","equal","root" if layer=="single" else "root_blend"]
                        for ref in benchmarks:
                            diff=pd.concat([paths[name].net-paths[ref].net for name in group],axis=1)
                            for j,w in enumerate((*WINDOWS,"all")):
                                calc=interval(diff.mean(axis=1) if w=="all" else diff.iloc[:,j])
                                legs=group if w=="all" else [group[j]]
                                outstanding=sum(int(paths[name].locked.iloc[-1]) for name in [ref,*legs])
                                primary=(era=="review" and bucket in (4,5) and width==20 and
                                         variant!="standard" and w=="all" and ref in ("trend","equal"))
                                passed=(calc["mean_bp"]>=5 and calc["low_bp"]>0 and outstanding==0)
                                deltas.append(dict(**meta,layer=layer,ref=ref,window=w,**calc,
                                    unresolved=outstanding,primary=primary,passed=passed))
            print(era,bucket,len(z.schedule),flush=True)
    pd.concat(paths_out,ignore_index=True).to_csv(dest/"cycles.csv.gz",index=False,compression="gzip")
    pd.DataFrame(legacy).to_csv(dest/"legacy.csv",index=False)
    frame=pd.DataFrame(deltas)
    frame.to_csv(dest/"contrasts.csv",index=False)
    primary=frame[frame.primary]
    if len(primary)!=16:
        raise ValueError("missing stress scenarios")
    primary.to_csv(dest/"primary.csv",index=False)
    print("passed",int(primary.passed.sum()),"/",len(primary))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--study",type=Path,required=True)
    study(parser.parse_args().study.resolve())
