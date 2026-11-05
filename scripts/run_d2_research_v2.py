"""Run the approved three-layer numerical research protocol on frozen inputs."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np
from certalpha import d2_research_v2 as d2
from certalpha import d2_factor_roster
from scripts.run_d2_factor_learning import load_pack
from certalpha.public_factor_catalog import file_sha,json_sha


def write(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f: json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def cache_key(pack,ids,p,day,previous,code):
    stop=day-p['horizon']-p['embargo']; h=hashlib.sha256()
    h.update(json_sha(dict(protocol=p,ids=ids,code=code,previous=previous,stocks=pack['stocks'].tolist())).encode())
    for key,end in [('x',day+1),('eligible',day+1),('states',day+1),('dates',day+1),('y',stop),('returns',stop)]:
        h.update(key.encode()); h.update(np.ascontiguousarray(pack[key][:end]).tobytes())
    return h.hexdigest()


def run(inputs,out,protocol,cache=None,roster_path=None,data_gate_path=None):
    inputs=Path(inputs); out=Path(out); p=read(protocol); d2.validate_protocol(p)
    manifest,npz=load_pack(inputs)
    plan=read(inputs/'00_input_plan.json')
    if 'DEVELOPMENT' not in manifest.get('scope','') or plan.get('independent_evaluation') is True:
        raise ValueError('input package is not authorized development evidence')
    pack={k:npz[k].copy() for k in npz.files}; npz.close()
    ids=manifest['feature_contract']['feature_ids']; d2.validate_pack(pack,ids,p)
    roster_binding=None
    if roster_path is not None:
        if data_gate_path is None: raise ValueError('factor roster requires stock data validation gate')
        gate=read(data_gate_path)
        d2_factor_roster.require_data_gate(gate,file_sha(inputs/'manifest.json'),manifest['panel_sha256'])
        roster=read(roster_path)
        selected=d2_factor_roster.validate(roster,ids,file_sha(inputs/'manifest.json'))
        columns=[ids.index(name) for name in selected]
        pack['x']=pack['x'][:,:,columns]
        ids=selected
        roster_binding=dict(sha256=file_sha(roster_path),version=roster['version'],
                            data_gate_sha256=file_sha(data_gate_path))
        d2.validate_pack(pack,ids,p)
    # Same per-universe rank target as the existing learner; no future statistics.
    pack['y']=d2.base.rank_panel(np.where(pack['eligible'],pack['y'],np.nan))
    for j in range(len(ids)):
        pack['x'][:,:,j]=d2.base.rank_panel(np.where(pack['eligible'],pack['x'][:,:,j],np.nan))
    code=d2.code_binding(); decisions=list(range(p['initial_train_sessions'],len(pack['dates']),p['rebalance_sessions']))
    if not decisions: raise ValueError('no authorized decisions')
    out.mkdir(parents=True,exist_ok=False)
    scope=dict(interval=[str(pack['dates'][0]),str(pack['dates'][-1])],stocks=pack['stocks'].tolist(),
        initial_missing_state_cells=int((~np.isfinite(pack['states'][:20])).sum()),
        data_version=manifest['raw_data_manifest_sha256'],input_manifest_sha256=file_sha(inputs/'manifest.json'),
        input_panel_sha256=manifest['panel_sha256'],code_version=code,protocol_hash=json_sha(p),
        label='per-universe rank of 5-session adjusted close return',cost_bps=p['cost_bps'],
        transform='eligible per-day per-factor rank*2-1; train-only scaling for predictive models',
        return_definition='t+1 open to t+2 open; idealized TopK; cash reserve follows factor budget',
        source_feature_contract_sha256=manifest['feature_contract_sha256'])
    if roster_binding is not None: scope['factor_roster']=roster_binding
    registered=dict(schema=d2.SCHEMA,created_at=datetime.now(timezone.utc).isoformat(),scope=scope,
        protocol=p,decision_days=[str(pack['dates'][k]) for k in decisions],
        maximum_fits=len(decisions)*p['max_fits_per_decision'],independent_evaluation=False,
        approval='User approved D2 三层数值学习 v2 in this chat; no semantic hypothesis input')
    write(out/'00_registered_run.json',registered)
    if cache is not None: cache=Path(cache); cache.mkdir(parents=True,exist_ok=True)
    snapshots=[]; previous={}; cache_hits=0; scores=np.full(pack['y'].shape,np.nan); exposure=np.zeros(len(scores))
    fit_count=0; last=None
    def reserve_fit(day,event):
        nonlocal fit_count
        with (out/'fit_attempts.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(dict(day=str(pack['dates'][day]),**event),ensure_ascii=False)+'\n')
            stream.flush(); os.fsync(stream.fileno())
        fit_count+=event['fits']
    try:
        for seq,day in enumerate(decisions):
            key=cache_key(pack,ids,p,day,previous,code); cp=cache/(key+'.json') if cache else None
            if cp is not None and cp.exists():
                envelope=read(cp); record=envelope['payload']
                if envelope.get('key')!=key or envelope.get('sha256')!=json_sha(record): raise ValueError('D2 cache hash mismatch')
                cache_hits+=1; source='CACHE_VERIFIED'
            else:
                record=d2.snapshot(pack,ids,p,day,previous,event_sink=lambda event:reserve_fit(day,event)); source='COMPUTED'
                if cp is not None: write(cp,dict(key=key,sha256=json_sha(record),payload=record))
            previous=dict(factor_states=record['factor_states'],weights=record['weights'])
            last=record
            evidence=dict(record,scope=scope,cache_key=key,computation=source)
            name=str(pack['dates'][day]); write(out/'decisions'/(name+'.json'),evidence)
            end=decisions[seq+1] if seq+1<len(decisions) else len(scores)
            scores[day:end],gross=d2.compose_factor_scores(pack['x'][day:end],ids,pack['eligible'][day:end],record['weights'])
            exposure[day:end]=gross
            snapshots.append(dict(day=name,state=record['current_state'],weights=record['weights'],cash_weight=record['cash_weight'],
                changes=record['changes'],label_cutoff=record['label_cutoff'],max_label_event=record['max_label_event'],
                budget=record['budget'],computation=source,artifact='decisions/'+name+'.json'))
            print(json.dumps(dict(decision=name,computed=source,used_fits=record['budget']['used'],active=len(record['weights']),cash=record['cash_weight'])),flush=True)
        # Report future outcomes only when their labels are mature at the final observed date.
        stop=len(scores)-p['horizon']-p['embargo']; start=decisions[0]; sl=slice(start,stop)
        metric,_=d2.diagnostic(scores[sl],pack['y'][sl],pack['returns'][sl],pack['eligible'][sl],p,exposure[sl])
        first=read(out/'decisions'/(str(pack['dates'][decisions[0]])+'.json'))
        fixed=np.array([first['weights'].get(f,0.) for f in ids]); static=np.full(scores[sl].shape,np.nan)
        if fixed.sum()>0: static=np.where(pack['eligible'][sl],np.nan_to_num(pack['x'][sl])@fixed,np.nan)
        sm,_=d2.diagnostic(static,pack['y'][sl],pack['returns'][sl],pack['eligible'][sl],p,np.full(len(static),fixed.sum()))
        np.savez_compressed(out/'research_scores.npz',scores=scores,exposure=exposure,dates=pack['dates'],stocks=pack['stocks'])
        proposal=dict(schema='d2-combination-proposal/v2',decision_day=last['day'],scope=scope,
            factors=[dict(factor_id=k,direction=1,weight=v) for k,v in last['weights'].items()],
            cash_weight=last['cash_weight'],requires_portfolio_admission=True,production_use_allowed=False,
            interpretation='factor budget with explicit research cash reserve; not stock orders or a certificate')
        write(out/'combination_proposal.json',proposal)
        report=dict(schema=d2.SCHEMA,status='COMPLETED_DEVELOPMENT',scope=scope,protocol=p,
            factor_count=len(ids),decision_count=len(snapshots),snapshots=snapshots,
            latest={k:last[k] for k in ('day','current_state','factors','relationships','incremental','ablation','nonlinear_comparison','weights','cash_weight','changes')},
            diagnostic=dict(evaluation_interval=[str(pack['dates'][start]),str(pack['dates'][stop-1])],dynamic=metric,frozen_first_allocation=sm),
            budget=dict(maximum_fits=registered['maximum_fits'],executed_fits=fit_count,cache_hits=cache_hits),
            artifacts={str(f.relative_to(out)):file_sha(f) for f in out.rglob('*') if f.is_file()},
            independent_evaluation=False,production_use_allowed=False,tradable_sharpe_proven=False,
            boundaries=['Development windows participate in learning; no independent certification',
                'Return data gaps block return metrics; never filled or treated as negative rewards',
                'Nonlinear and ablation comparisons are descriptive, non-additive and budget bounded',
                'Candidate inclusion uses training screen then paired inner validation, never future outcomes',
                'Cash and fees use idealized baskets, not execution ledger or risk optimizer'])
        write(out/'report.json',report)
        return report
    except Exception as exc:
        write(out/'failure.json',dict(status='ENGINEERING_REJECTED',error=type(exc).__name__,reason=str(exc),
            completed_decisions=len(snapshots),executed_fits=fit_count,production_use_allowed=False,economic_reward_update=False))
        raise


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--protocol',type=Path,default=ROOT/'profiles/pku_certalpha/d2_research_v2.json')
    ap.add_argument('--cache',type=Path); ap.add_argument('--publish-overview',action='store_true')
    ap.add_argument('--factor-roster',type=Path); ap.add_argument('--data-gate',type=Path)
    a=ap.parse_args()
    try:
        report=run(a.inputs,a.out,a.protocol,a.cache,a.factor_roster,a.data_gate)
    except Exception as exc:
        import uuid
        log=a.out.parent/(a.out.name+'_errors')/(uuid.uuid4().hex+'.json')
        write(log,dict(status='ENGINEERING_REJECTED',exception=type(exc).__name__,reason=str(exc),
            economic_reward_update=False,production_use_allowed=False))
        print(json.dumps(dict(status='BLOCKED',error_log=str(log),reason=str(exc)),ensure_ascii=False),file=sys.stderr)
        raise SystemExit(2)
    if a.publish_overview:
        path=a.out.resolve()/'report.json'
        if not path.is_relative_to((ROOT/'certalpha_runs').resolve()): raise ValueError('overview must bind a project evidence report')
        pointer=ROOT/'certalpha_runs/d2_research_v2/latest.json'; pointer.parent.mkdir(parents=True,exist_ok=True)
        tmp=pointer.with_suffix('.tmp')
        with tmp.open('w',encoding='utf-8') as f: json.dump(dict(report=str(path.relative_to(ROOT)),sha256=file_sha(path)),f)
        os.replace(tmp,pointer)
    print(json.dumps(dict(status=report['status'],decisions=report['decision_count'],budget=report['budget'])),flush=True)


if __name__=='__main__': main()
