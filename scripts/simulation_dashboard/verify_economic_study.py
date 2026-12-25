"""Audit original local HTTP receipts and redacted exchange without making any API calls."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import argparse
import json
import re
import sys

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

import economic_store as archive
from economic_inputs import digest
import economic_audit as audit
import economic_controls as controls
import economic_study as study
import economic_iteration as trial
import economic_report
import economic_views

STAGES=('economic_research','economic_research','economic_research','economic_opposition','economic_research')


def require(test,message):
    if not test:
        raise ValueError(message)


def transport(project,bundle):
    """Check the local task manifests. HTTP success does not certify reasoning quality."""
    calls=bundle['calls']
    if not calls:
        return dict(attempts=0,mode='local')
    require(len(calls)==5,'请求次数有误')
    records=[]
    for task in sorted({c['task'] for c in calls}):
        require(re.fullmatch('[0-9a-f]{32}',task),'模型任务指纹非法')
        folder=Path(project)/'certalpha_runs/workspace/llm_audit'/task
        manifest=json.loads((folder/'task.json').read_bytes())
        require(manifest['task_id']==task,'任务记录不一致')
        starts={p.name.split('.')[0] for p in folder.glob('*.started.json')}
        finished={p.stem for p in folder.glob('*.json') if re.fullmatch('[0-9a-f]{32}',p.stem)}
        require(starts==finished and len(starts)==sum(r['task']==task for r in calls),'请求次数、发起与完成记录不一致')
        for ident in starts:
            row=json.loads((folder/(ident+'.json')).read_bytes())
            before=json.loads((folder/(ident+'.started.json')).read_bytes())
            for k in ('task_id','stage','attempt_id','started_at_utc','requested_model'):
                require(row[k]==before[k],'模型请求状态回执不一致')
            require(row['attempt_id']==ident and row['task_id']==task,'任务与请求绑定失败')
            records.append(row)
    records.sort(key=lambda r:r['started_at_utc'])
    for expected,entry,log in zip(STAGES,calls,records,strict=True):
        require(expected==log['stage'] and log['http_status']==200 and entry['task']==log['task_id']
                and entry['requested']==log['requested_model'] and entry['returned']==log['returned_model'],
                '模型身份、顺序或传输状态不一致')
    return dict(attempts=len(records),http_ok=sum(x['http_status']==200 for x in records),
                requested=sorted({r['requested_model'] for r in records}),
                returned=sorted({r['returned_model'] for r in records}),isolated_tasks=len({r['task_id'] for r in records}),
                total_tokens=sum((r.get('provider_usage') or {}).get('total_tokens',0) for r in records))


def audit_replay(project,key,*,receipts=False):
    b=archive.read(project,key)
    report=b['report']
    sc=archive.scope(b)
    data=b['inputs']
    output=dict(study=key,version=study.VERSION,engine=b['engine'],scope=sc,
               model_requests=len(b['calls']),input_sha=digest(data),evidence_sha=digest(b['packet']),
               evaluation=b['study']['evaluation'],decision=b['study']['review'],
               coverage={k:v for k,v in data['size_coverage'].items() if k!='dates'},
               critique=audit.audit(b)['flags'],checks=archive.memory(b)['links'],
               matched_buy_lots=sum(o['execution']['matched_lots'] for o in data['batches']),
               buy_lots=sum(o['execution']['lots'] for o in data['batches']),
               finding=b['study']['verified_finding'],signals=len(data['batches']),
               eligible=data['baseline']['groups'],eligible_slots=data['baseline']['count'])
    if receipts:
        output['transport']=transport(project,b)
    supplement=controls.read(project,b)
    output['retrieval']=dict(b['study']['retrieval'],by_cohort=controls.availability(b))
    if supplement:
        output['controls']=dict(version=supplement['version'],supplement_sha=digest(supplement),
            groups=len(supplement['groups']),unique_filings=len({e['id'] for g in supplement['groups'] for e in g['issuers']}),
            regimes=controls.regimes(b,supplement),additional_market=supplement['market'])
    outcome=None
    if output['finding']:
        try:
            proposal=trial.propose(b)
        except ValueError:
            output['iteration']={'state':'INELIGIBLE'}
        else:
            outcome=trial.result(project,b)
            if outcome:
                output['iteration']={k:v for k,v in outcome.items() if k!='targets'}
                if 'targets' in outcome:
                    output['iteration']['targets']={k:v for k,v in outcome['targets'].items() if k!='by_date'}
                output['iteration']['config']=trial.CONFIG
                output['iteration']['snapshot_sha']=trial.SNAPSHOT_SHA
    rendered=dict(html=economic_report.html(b,outcome,supplement),md=economic_views.markdown(b,outcome,supplement))
    for text in rendered.values():
        require(not any(x.get('excerpt') and x['excerpt'] in text for x in b['packet']['records']),'报告包含检索片段')
    output['exports']={kind:sha256(t.encode('utf8')).hexdigest() for kind,t in rendered.items()}
    output['source_at_verification']=study.implementation()
    return output


def main():
    parser=argparse.ArgumentParser(description='离线复核已存研究与开发实验收据')
    parser.add_argument('--study',required=True,help='完整的研究指纹')
    parser.add_argument('--receipts',action='store_true',help='同时核验本地模型请求审计记录')
    args=parser.parse_args()
    print(json.dumps(audit_replay(ROOT,args.study,receipts=args.receipts),ensure_ascii=False,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
