"""Read-only acceptance of the local experiment and exported training rows."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from certalpha.public_factor_catalog import file_sha
from certalpha.factor_search.search_control import digest, instantiate
from certalpha.factor_search.search_policy_checkpoint import load_policy


def require(ok,message):
    if not ok:raise ValueError(message)


def verify(root):
    root=Path(root).resolve()
    read=lambda name:json.loads((root/name).read_text(encoding='utf-8'))
    lines=lambda name:[json.loads(x) for x in (root/name).read_text(encoding='utf-8').splitlines() if x.strip()]
    report=read('report.json');contract=read('00_registered_run.json')
    require(report['status']=='COMPLETED','campaign incomplete')
    for name,sha in report['artifacts'].items():
        path=(root/name).resolve()
        require(path.is_relative_to(root) and file_sha(path)==sha,'artifact mismatch: '+name)
    for name,sha in contract['code'].items():require(file_sha(ROOT/name)==sha,'code changed: '+name)
    trajectories=lines('training_export/trajectories.jsonl')
    by_id={r['candidate_id']:r for r in trajectories}
    require(len(by_id)==len(trajectories),'duplicate candidate ID')
    structure_splits={};root_splits={};status=Counter()
    for r in trajectories:
        structure_splits.setdefault(r['task']['structure_id'],set()).add(r['split'])
        for seed in r['root_seed_ids']:root_splits.setdefault(seed,set()).add(r['split'])
        require(r['task']['protocol_sha256']==digest(contract),'protocol mismatch')
        require(r['llm_reflection'] is None,'fabricated reasoning')
        require(r['generation_method']=='local_parameter_search_not_LLM','wrong generator claim')
        for parent in r['parent_candidates']:
            require(parent in by_id,'missing parent')
            require(by_id[parent]['task']['structure_id']==r['task']['structure_id'],'lineage mismatch')
        status[r['status']]+=1
    require(all(len(v)==1 for v in structure_splits.values()),'structure split leakage')
    require(all(len(v)==1 for v in root_splits.values()),'root seed split leakage')
    require({r['split'] for r in trajectories}=={'train','validation'},'empty split')
    sft=lines('training_export/sft.jsonl');pairs=lines('training_export/preferences.jsonl')
    for s in sft:
        r=by_id[s['candidate_id']];f=r['full']
        require(s['split']==r['split'] and s['messages'][1]['content']==r['response'],'SFT binding mismatch')
        require(json.loads(s['messages'][0]['content'])==r['task'],'SFT task mismatch')
        require(f['eligible_for_update'] and f['delta_quality']>0 and f['metrics']['rankic']>.01,'unqualified SFT')
    for pair in pairs:
        hi=by_id[pair['chosen_id']];lo=by_id[pair['rejected_id']]
        require(hi['task']==lo['task']==pair['prompt'],'preference context mismatch')
        require(hi['split']==lo['split']==pair['split'],'preference split mismatch')
        require(hi['full']['eligible_for_update'] and lo['full']['eligible_for_update'],'engineering failure used as financial negative')
        require(pair['chosen']==hi['response'] and pair['rejected']==lo['response'],'preference output mismatch')
        require(abs(hi['full']['reward']-lo['full']['reward']-pair['reward_margin'])<1e-12,'preference reward mismatch')
        require(pair['reward_margin']>.005,'preference margin insufficient')
    # Prove saved policy observations come only from full development evaluations.
    receipts=[]
    scope={k:contract[k] for k in ('windows','stocks','data_manifest_sha256')}
    for directory in sorted(root.glob('*_seed*')):
        if not directory.is_dir():continue
        ledger=lines(str(directory.relative_to(root)/'candidate_ledger.jsonl'))
        saved=read(str(directory.relative_to(root)/'policy.json'))
        observed={r['candidate_id']:r for r in ledger if r.get('full',{}).get('eligible_for_update')}
        require(len(saved['updates'])==len(observed),'policy update count mismatch')
        require({u['candidate_id'] for u in saved['updates']}==set(observed),'policy candidate mismatch')
        for update in saved['updates']:
            r=observed[update['candidate_id']]
            require(update['observed_reward']==r['full']['reward'],'policy used different feedback')
            require(r['full']['evaluation_stage']=='full','policy used audit feedback')
        ctl,receipt=load_policy(root,report_sha256=file_sha(root/'report.json'),
            policy_rel=str(directory.relative_to(root)/'policy.json'),seed=101,arm=saved['arm'],budget=96,expected_scope=scope)
        require(sum(ctl.counts.values())==0,'restored budget not fresh')
        proposal=ctl.propose(0)
        t=next(t for t in ctl.templates if t['structure_id']==proposal['structure_id'])
        require(instantiate(t,proposal['parameters'])==proposal['expression'],'restored proposal invalid')
        receipts.append(receipt)
    manifest=read('training_export/manifest.json')
    require(manifest['trajectories']==len(trajectories) and manifest['sft_rows']==len(sft) and manifest['preference_pairs']==len(pairs),'export count mismatch')
    return {'status':'PASS','campaign_report_sha256':file_sha(root/'report.json'),
        'verified_artifacts':len(report['artifacts']),'verified_code_files':len(contract['code']),
        'status_counts':dict(status),'structure_split_counts':dict(Counter(next(iter(v)) for v in structure_splits.values())),
        'export_counts':{key:dict(Counter(r['split'] for r in rows)) for key,rows in [('trajectories',trajectories),('sft',sft),('preferences',pairs)]},
        'checkpoint_receipts':receipts,'independent_evaluation':False,'miner_llm_trained':False,
        'boundary':'Structural export partition only: shared market dates and adaptive reference pools; not independent financial validation. Checkpoint transfers observed weights into a fresh run, not exact interrupted-run resume.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    require(not a.out.exists(),'acceptance output already exists')
    result=verify(a.campaign)
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='checkpoint_receipts'},ensure_ascii=False))
if __name__=='__main__':main()
