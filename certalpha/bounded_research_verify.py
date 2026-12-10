"""Read-only verification of proposal order, ancestry, contract and derived results."""
from pathlib import Path
import json
from .search_evidence_journal import digest
from .bounded_factor_research import Policy,next_window

def verify(directory):
    root=Path(directory)
    def read(name):return json.loads((root/name).read_text('utf8'))
    contract=read('protocol.json'); frozen=dict(contract['policy']);frozen['windows']=tuple(frozen['windows'])
    policy=Policy(**frozen);tail=digest(contract); pending=None; incumbent=policy.baseline;seen=set();phase='search'
    for line in (root/'events.jsonl').read_text('utf8').splitlines():
        row=json.loads(line);checksum=row.pop('sha256')
        if row['previous']!=tail or digest(row)!=checksum:raise ValueError('evidence chain mismatch')
        tail=checksum;kind=row['kind']
        if kind=='proposal' and phase=='search' and pending is None:
            step=len(seen);w=row['window']
            if (step>policy.budget or row['trial']!=step or row['parent']!=(incumbent if step else None)
                or w not in policy.windows or w in seen or (step==0 and w!=policy.baseline)
                or (step and contract.get('proposer','nearest')=='nearest' and w!=next_window(policy,incumbent,seen))):
                raise ValueError('proposal lineage or budget mismatch')
            pending=(step,w);seen.add(w)
        elif kind=='decision' and phase=='search' and pending==(row['trial'],row['window']):
            step,w=pending;status=row['status'];pending=None
            if step==0 and status!='baseline':raise ValueError('baseline missing')
            if step:
                if row['parent']!=incumbent or status not in ('keep','discard','insufficient','crash'):raise ValueError('decision ancestry')
                if status in ('keep','discard'):
                    qualifies=(min(row['root_net_delta'],row['parent_net_delta'])>=policy.min_net_gain
                        and row['child_ic']>0 and min(row['root_ic_delta'],row['parent_ic_delta'])>=-policy.max_ic_loss)
                    if qualifies!=(status=='keep'):raise ValueError('decision contradicts frozen rule')
                if status=='keep':incumbent=w
                if row['incumbent']!=incumbent:raise ValueError('incumbent mismatch')
        elif kind=='freeze' and phase=='search' and pending is None and len(seen)==policy.budget+1 and row['incumbent']==incumbent:
            phase='frozen'
        elif kind=='audit' and phase=='frozen':
            phase='complete';audit={k:v for k,v in row.items() if k not in ('utc','previous','kind')}
        else:raise ValueError('unexpected research event')
    if phase!='complete':raise ValueError('incomplete research campaign')
    summary=read('summary.json')
    if (summary['tail_sha256']!=tail or summary['incumbent']!=incumbent or summary['spent']!=len(seen)-1
        or summary['audit']!=audit or summary['pool_admitted'] is not False):raise ValueError('summary mismatch')
    return dict(verified=True,incumbent=incumbent,budget_spent=len(seen)-1,tail_sha256=tail)
