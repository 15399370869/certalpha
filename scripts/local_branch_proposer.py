"""Deterministic local proposer for the restricted A/B/C study. No provider calls."""
import argparse,json,math,random
from pathlib import Path
from run_branch_ablation import FAMILIES,WINDOWS,HISTORY,SEEDS,select_cases,bind_branch,write
def run(out):
    rows=json.loads((out/'parents.json').read_text('utf8')); key=rows[0]['comparison']
    for seed in SEEDS:
        target={17:'reversal',29:'trend'}[seed]
        for arm in 'ABC':
            rng=random.Random(seed)
            hist=rows[::-1][:3] if arm=='A' else select_cases({'experiment_observations':rows},key,'2021-12-31',target,3)
            menu=[]
            for f in FAMILIES:
                for w in WINDOWS:
                    if (f,w) in HISTORY:continue
                    noise=rng.uniform(-.018,.018)
                    family=[r for r in hist if r['family']==f]
                    scores=[(abs(math.log(w/int(r['expression'].split(',')[1].split(')')[0]))),r) for r in family]
                    parent=min(scores,key=lambda t:t[0])[1] if scores else None
                    if arm=='C' and not parent:continue
                    weighted=[(math.exp(-dist),p['metrics']['rankic']) for dist,p in scores]
                    val=sum(k*v for k,v in weighted)/(1+sum(k for k,v in weighted)) + noise + .008*(f==target)
                    row=dict(family=f,window=w,expression=FAMILIES[f].format(w))
                    if arm=='C':
                        # For weak previous IC, move at least 50% in lookback to test a different horizon.
                        old=int(parent['expression'].split(',')[1].split(')')[0])
                        if parent['status']=='rejected' and abs(math.log(w/old))<math.log(1.5): continue
                        row['branch']=bind_branch(hist,row['expression'],dict(direction=1,branch=dict(parent_run_id=parent['run_id'],
                           expected_metric='positive signed IC and paired after-cost increment',falsifier='either lower 95% bound <= 0')))
                    menu.append((val,row))
            menu.sort(key=lambda t:-t[0])
            write(out/f'{arm}_{seed}.json',dict(arm=arm,seed=seed,mode='local_deterministic',
                  evidence=[r['run_id'] for r in hist],proposals=[r for _,r in menu[:3]]))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);run(ap.parse_args().out)
