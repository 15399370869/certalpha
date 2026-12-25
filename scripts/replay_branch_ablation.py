"""Re-parse the six frozen model responses, never call a model or select using validation."""
from pathlib import Path
import sys,json,shutil
from run_branch_ablation import bind_branch,write,evaluate,FAMILIES,WINDOWS,HISTORY,SEEDS
from certalpha.llm_adapter import _extract_json
def replay(src,dst):
    dst.mkdir(exist_ok=False)
    rows=json.loads((src/'parents.json').read_text('utf8'))
    for name in ('protocol.json','parents.json'):shutil.copyfile(src/name,dst/name)
    for seed in SEEDS:
        for arm in 'ABC':
            name=f'{arm}_{seed}.json'
            g=json.loads((src/name).read_text('utf8'));props=[]
            selected=[r for r in rows if r['run_id'] in g['evidence']]
            for q in _extract_json(g['response'])['candidates'][:3]:
                try:
                    f,w=q['family'],q['window']
                    if type(w)!=int or f not in FAMILIES or w not in WINDOWS or (f,w) in HISTORY:raise ValueError('outside menu')
                    rec=dict(family=f,window=w,expression=FAMILIES[f].format(w))
                    if arm=='C':rec['branch']=bind_branch(selected,rec['expression'],dict(direction=1,branch=q))
                    props.append(rec)
                except (KeyError,TypeError,ValueError) as e:props.append(dict(invalid=str(e)))
            write(dst/name,dict(g,proposals=props))
    evaluate(dst)
if __name__=='__main__':replay(*map(Path,sys.argv[1:]))
