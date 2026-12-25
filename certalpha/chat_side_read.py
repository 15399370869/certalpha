"""Read-only answers bound to the last committed conversation and replay artifacts."""
import hashlib
import json
import re
from pathlib import Path
from .chat_market_evidence import instant


def freeze_boundary(project, messages, cutoff):
    last = next((m for m in reversed(messages) if m.get('role')=='assistant'), {})
    boundary = {'as_of':cutoff, 'message_id':last.get('id')}
    try:
        catalog = project/'certalpha_runs/simulation_dashboard/catalog.json'
        entry = next(e for e in json.loads(catalog.read_bytes())['datasets'] if e.get('continuous_journals'))
        root = Path(entry['root'])
        delivery = json.loads((root/'delivery.json').read_bytes())
        raw = (root/'replay_summary.json').read_bytes()
        fingerprint = hashlib.sha256(raw).hexdigest()
        summary = json.loads(raw)
        if (delivery['records']['replay_summary.json']['sha256'] != fingerprint
                or delivery['status'] != 'REPLAY_COMPLETED' or summary['status'] != 'REPLAY_COMPLETED'
                or summary['formal_forward_evidence'] is not False or instant(summary['recalculated_at']) > instant(cutoff)):
            return boundary
        boundary['replay'] = {k:summary[k] for k in ('stocks','factor_count','settled_accounts','net_return_median',
                                'valuation_day','signal_day','frozen_contract_sha256','recalculated_at')}
        boundary['replay'].update(dataset=entry['id'],sha256=fingerprint)
    except (OSError, ValueError, StopIteration, KeyError, TypeError):
        pass
    return boundary


def side_answer(boundary, question, status):
    result = {'as_of':boundary.get('as_of'), 'parent_message_id':boundary.get('message_id'), 'status':status}
    replay = boundary.get('replay')
    if re.search('进度|状态|进行|完成了吗',question):
        msg = '主对话当前状态为'+{'running':'运行中','done':'已完成','stopped':'已停止','error':'失败'}.get(status,status)+'。'
    elif not re.search('收益|回报|结算|账户|股票池|范围|合同',question):
        msg = '可以查询主对话进度，或查询登记历史回放的收益、已结算账户数、股票池和合同。'
    elif not replay:
        msg = '该对话在查询截止时点没有可核验的已结算回放摘要。'
    else:
        msg = f"登记历史回放 {replay['dataset']} 截至 {replay['valuation_day']}。"
        if re.search('收益|回报',question):
            msg += f"已结算账户的累计净收益中位数为 {replay['net_return_median']:+.4%}。"
        elif re.search('股票池|范围',question):
            msg += f"首次信号日 {replay['signal_day']}，回放覆盖 {replay['stocks']} 只股票。"
        elif '合同' in question:
            msg += '冻结合同指纹为 '+replay['frozen_contract_sha256']+'。'
        else:
            msg += f"共 {replay['factor_count']} 个账户，已结算 {replay['settled_accounts']} 个。"
        if status=='running':msg += '主对话仍在运行，此数值来自轮次开始时已发布的历史回放。'
        result.update(evidence_sha256=replay['sha256'],contract_sha256=replay['frozen_contract_sha256'])
    return dict(**result,answer=msg)


def attempts(workdir, task_id):
    if not re.fullmatch('[0-9a-f]{32}',task_id or ''):return []
    directory = workdir/'llm_audit'/task_id
    rows = []
    for p in directory.glob('*.started.json'):
        try:
            final = directory/(p.name.split('.')[0]+'.json')
            rec=json.loads((final if final.exists() else p).read_bytes())
        except (ValueError,OSError):
            continue
        rows.append({k:rec.get(k) for k in ('request_id','call_id','attempt_id','attempt_number','stage','provider',
            'requested_model','returned_model','started_at_utc','finished_at_utc','status','http_status',
            'error_type','wait_before_s','retry_after_s','partial_response','provider_usage','outcome')})
    return sorted(rows,key=lambda r:r['started_at_utc'] or '')
