"""Three actual execution reruns from explicit hash-bound research inputs.

No main registry mutation, no existing snapshot replacement, no sealed worker.
Input manifest must identify scores/panel/actions and their actual SHA256s.
"""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pandas as pd
from certalpha.evaluation_protocol import load_registry,get_protocol,content_hash
from certalpha.portfolio_execution import safe_portfolio_execution
from certalpha.portfolio_evaluation import evaluate_snapshot


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    inputs=json.loads(args.inputs.read_text(encoding='utf-8'))
    if inputs.get('scope')!='exploratory':
        raise ValueError('此工具只做探索性压力分析，封存区间须由独立合同 worker 执行')
    if set(inputs['execution'])-{'top_n','rebalance_days','capital_cny','participation_rate'}:
        raise ValueError('execution 含未允许的执行覆盖参数')
    base_ref=inputs['base_protocol_ref']; base=get_protocol(base_ref)
    registry=load_registry(); refs={}; scaled_fields=('commission_bps','minimum_commission_cny',
        'half_spread_bps_per_edge','residual_slippage_bps_per_edge','impact_k','impact_cap_bps')
    for name,multiplier in [('base',1.),('high',1.5),('stress',2.)]:
        if name=='base': refs[name]=base_ref; continue
        protocol=deepcopy(base)
        protocol.update(protocol_id=f"portfolio_cost_{name}_20261027",protocol_version='1.0.0')
        protocol['cost_model']={**protocol['cost_model'],**{k:float(base['cost_model'][k])*multiplier for k in scaled_fields}}
        protocol['cost_model']['scenario_note']='印花税、交易时点、参与率、股票池和订单期限不变；佣金/最低费/价差/滑点/冲击系数与上限同时上调'
        refs[name]=f"{protocol['protocol_id']}@1.0.0"
        if any(p['protocol_id']==protocol['protocol_id'] for p in registry['protocols']):
            raise ValueError('场景协议 ID 冲突')
        registry['protocols'].append(protocol)
    paths={}
    for role in ('scores','panel','corporate_actions'):
        item=inputs[role]; p=(args.inputs.resolve().parent/item['path']).resolve()
        if sha(p)!=item['sha256']: raise ValueError('输入指纹不符: '+role)
        paths[role]=p
    args.out.mkdir(parents=True,exist_ok=False)
    registry_path=args.out/'campaign_registry.json'
    registry_path.write_text(json.dumps(registry,ensure_ascii=False,indent=2),encoding='utf-8')
    plan={'schema':'certalpha.portfolio-cost-stress-plan/v1','registered_at_utc':datetime.now(timezone.utc).isoformat(),
        'inputs':inputs,'input_manifest_sha256':sha(args.inputs),'registry_sha256':sha(registry_path),
        'code_sha256':{str(p):sha(p) for p in [Path(__file__),ROOT/'certalpha/portfolio_execution.py',
            ROOT/'certalpha/portfolio_evaluation.py',ROOT/'certalpha/execution_core.py']},
        'scenarios':refs,'all_scenarios_required':True,'independent_evaluation':False}
    (args.out/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    scores=pd.read_parquet(paths['scores']); panel=pd.read_parquet(paths['panel'])
    actions=json.loads(paths['corporate_actions'].read_text(encoding='utf-8'))
    runs={}
    for name,ref in refs.items():
        port=safe_portfolio_execution(scores,panel,corporate_actions=actions,protocol_ref=ref,
            protocol_registry_path=str(registry_path),**inputs['execution'])
        runs[name]=port
        (args.out/f'{name}.json').write_text(json.dumps(port,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    snapshot={'portfolio_execution':runs['base'],'evaluation_inputs':{'cost_stress':runs}}
    report=evaluate_snapshot(snapshot)
    report['input_bindings_unchanged']=all(sha(paths[role])==inputs[role]['sha256'] for role in paths)
    report['code_bindings_unchanged']=all(sha(Path(p))==digest for p,digest in plan['code_sha256'].items())
    report['registry_binding_unchanged']=sha(registry_path)==plan['registry_sha256']
    if not all(report[k] for k in ('input_bindings_unchanged','code_bindings_unchanged','registry_binding_unchanged')):
        raise ValueError('运行中输入、代码或场景协议变动')
    report['sha256']=content_hash({k:v for k,v in report.items() if k!='sha256'})
    (args.out/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    # A separate snapshot can be imported as evidence; original reports stay byte-identical.
    (args.out/'report_snapshot.json').write_text(json.dumps(snapshot,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps({'status':report['status'],'output':str(args.out),'independent_evaluation':False}))
    return 0 if (report['status']=='computed' and
        report['groups']['trading']['cost_sensitivity']['status']=='computed') else 2


if __name__=='__main__': raise SystemExit(main())
