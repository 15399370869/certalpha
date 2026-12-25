"""Selected/all confirmation dispatch through the same frozen-contract gate."""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
from . import dual_track
from .unified_precheck import _canonical_ast_hash, precheck
from .confirmation_runtime import strict_contract_issues
from .execution_authorization import authorize_scope
from .task_control import atomic_write_text, file_lock


class SubmissionBlocked(ValueError):
    def __init__(self, status, reason):
        self.status, self.reason = status, reason
        super().__init__(reason)


def _inside(root, relative):
    p = Path(str(relative).replace('\\', '/'))
    target = (root / p).resolve()
    if p.is_absolute() or '..' in p.parts or not target.is_relative_to(root.resolve()):
        raise SubmissionBlocked('invalid_contract', '确认审计路径必须位于项目内')
    return target


def _gate():
    from .evidence_ttl import gate, confirm_gate
    try:
        raw = gate()
        checked = confirm_gate(raw if raw.get('n_expired', 0) >= 0 else {'n_expired': 1})
    except Exception:
        raise SubmissionBlocked('gate_error', '证据状态暂时无法核验，请刷新后重试') from None
    return raw, checked


def submit_confirmation(runner, identity, token, *, repo_root, history_rows, via='confirm_ui'):
    """Both individual and bulk requests use this function. Tokens stay in memory."""
    missing = [k for k in ('hyp_id', 'contract_sha256', 'run_id') if not str(identity.get(k) or '').strip()]
    if missing:
        raise SubmissionBlocked('preregistration_required', '缺少已冻结确认合同身份：' + '、'.join(missing))
    if identity.get('prescreen_options') is not None:
        raise SubmissionBlocked('invalid_params', '严格确认不接受探索初筛参数覆盖')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',str(identity['run_id'])):
        raise SubmissionBlocked('invalid_run_id', '确认任务编号格式无效')
    if not isinstance(token, str) or not token:
        raise SubmissionBlocked('authorization_required', '请填写本因子的一次性独立评价授权码')
    registry = repo_root / 'certalpha_runs/hyp_registry.jsonl'
    try:
        contract = dual_track.frozen_contract(str(identity['hyp_id']), str(identity['contract_sha256']),
            registry_path=str(registry), strict_run_id=True)
        if contract.get('run_id') != identity['run_id']:
            raise SubmissionBlocked('run_id_mismatch', '确认任务编号与冻结合同不一致')
        if 'prescreen_source' in contract:
            from .validation_center import verify_source
            try:
                verify_source(contract, repo_root / 'certalpha_runs/workspace')
            except (OSError, ValueError, TypeError, KeyError, AttributeError, SyntaxError):
                raise SubmissionBlocked('candidate_mismatch', '原预筛报告缺失或与冻结合同不一致') from None
        issues = strict_contract_issues(contract)
        if issues:
            raise SubmissionBlocked('contract_incomplete', '冻结确认合同缺少材料：' + '、'.join(issues[:8]))
        if identity.get('ast_hash') and _canonical_ast_hash(contract['expression']) != identity['ast_hash']:
            raise SubmissionBlocked('candidate_mismatch', '冻结合同的表达式与所选预筛因子不一致')
        if identity.get('source_factor_id') and contract.get('factor_id') and contract['factor_id'] != identity['source_factor_id']:
            raise SubmissionBlocked('candidate_mismatch', '冻结合同未绑定当前候选')
        execution = contract['execution']
        factor = {k: contract.get(k, '') for k in ('expression', 'family', 'hypothesis', 'mechanism', 'expected_sign')}
        factor.update(id=contract.get('factor_id') or identity['hyp_id'],
            name=contract.get('title') or identity['hyp_id'], hyp_id=identity['hyp_id'],
            contract_sha256=identity['contract_sha256'], run_id=identity['run_id'],
            **{k:execution[k] for k in ('data_source','universe','start_date','end_date')})
        raw_gate, checked_gate = _gate()
        pc = precheck(factor, 'confirm', history_rows=history_rows,
                      evidence_gate=checked_gate, authorization={'via':via})
        if not pc['allowed']:
            raise SubmissionBlocked(pc['status'], pc['reason'])
        # Read-only check before reserving run_id; the independent worker remains
        # responsible for atomically consuming the one-shot capability.
        auth = contract['holdout_authorization']
        authorize_scope('holdout', token, auth['protocol'], ledger_path=_inside(repo_root, auth['ledger_path']))
        if token in getattr(runner,'run_secrets',{}).values():
            raise SubmissionBlocked('authorization_in_use','该一次性授权已有确认任务在使用，请使用本因子的独立授权')
        rec = runner.start('confirm', factor, secret=token)
        rec['evidenceGate'], rec['precheck'] = raw_gate, pc['checks']
        return rec
    except SubmissionBlocked:
        raise
    except Exception as exc:
        # Never echo authorization material even if an underlying exception does.
        reason = str(exc).replace(token, '[已隐藏]') if token else str(exc)
        status = getattr(exc, 'code', '') or ('already_submitted' if isinstance(exc, FileExistsError) else 'confirmation_blocked')
        raise SubmissionBlocked(status, f'未启动确认：{reason[:500]}') from None


def pending_catalog(pending, *, repo_root, workdir):
    """Read-only metadata; real file fingerprints are rechecked on submission."""
    registry = repo_root / 'certalpha_runs/hyp_registry.jsonl'
    latest, error = {}, ''
    if registry.exists():
        checked = dual_track.validate_registry(str(registry))
        if not checked['ok']:
            error = '确认登记记录完整性检查失败，请修复登记记录后重试'
        else:
            for line in registry.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    ev = json.loads(line)
                    if ev.get('kind') == 'freeze': latest[ev['hyp_id']] = ev
    rows=[]
    for item in pending:
        row=dict(item); options=[]
        try:
            ast=_canonical_ast_hash(str(item.get('expression') or ''))
            if ast != item.get('ast_hash'): raise ValueError('候选标识与表达式不一致')
            for hid, ev in latest.items():
                c=ev['contract']
                if not isinstance(c,dict): continue
                try: contract_ast=_canonical_ast_hash(str(c.get('expression') or ''))
                except Exception: continue
                if contract_ast != ast: continue
                if item.get('prescreen_source') and c.get('prescreen_source') != item['prescreen_source']:
                    continue
                if c.get('factor_id') and c['factor_id'] != item.get('factor_id'): continue
                try: issues=strict_contract_issues(c)
                except Exception: issues=['contract.schema']
                if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',str(c.get('run_id') or '')):
                    issues.append('run_id')
                used=(workdir/str(c.get('run_id') or '')).exists() if c.get('run_id') else True
                options.append({'hyp_id':hid,'contract_sha256':ev['contract_sha256'],
                    'run_id':c.get('run_id',''),'title':c.get('title') or hid,
                    'execution':{k:(c.get('execution') or {}).get(k,'') for k in ('data_source','universe','start_date','end_date')},
                    'available':not issues and not used,'missing':issues,
                    'reason':'该确认任务已提交或已保留，不能重复使用' if used else '冻结合同缺少材料' if issues else '材料已登记，提交时核验版本及授权'})
            row['confirmation']={'contracts':options,'status':'contract_available' if any(o['available'] for o in options) else 'preregistration_required',
                'reason':error or ('' if any(o['available'] for o in options) else '尚无可用的冻结确认合同；请先登记独立评价区间、版本指纹及授权材料')}
            if error: row['confirmation'].update(status='registry_invalid',contracts=[])
        except Exception:
            row['confirmation']={'contracts':[],'status':'invalid_candidate','reason':'候选或确认登记材料无法读取，请检查原始记录'}
        rows.append(row)
    return rows


def _public_run(rec):
    return {k:rec.get(k) for k in ('runId','kind','status','factor','startedAt','finishedAt','executionMode','demo')}


def confirm_selected(runner, body, *, repo_root, workdir, pending_file, read_pending, history_rows):
    """Durable, idempotent batch receipt; each valid row dispatches a real worker."""
    if not isinstance(body,dict): raise ValueError('确认请求须为对象')
    items=body.get('items')
    if items is None:
        return {'submitted':0,'runs':[],'skipped':[{'ast_hash':p.get('ast_hash',''),
            'factor_id':p.get('factor_id',''),'status':'preregistration_required',
            'reason':'请选择因子并提供对应冻结确认合同和独立评价授权码'} for p in read_pending()],
            'reason':'CONFIRM_PREREG_REQUIRED'}
    rid=body.get('requestId')
    if not isinstance(rid,str) or not re.fullmatch(r'[A-Za-z0-9_-]{8,100}',rid):
        raise ValueError('缺少有效的本次提交编号')
    if not isinstance(items,list) or not 1<=len(items)<=100: raise ValueError('每批请选择 1 至 100 项因子')
    allowed={'ast_hash','hyp_id','contract_sha256','run_id','holdoutToken'}
    clean=[]
    for item in items:
        if not isinstance(item,dict) or set(item)-allowed: raise ValueError('批量确认仅接受候选及冻结合同身份')
        if any(not isinstance(v,str) or len(v)>16384 for v in item.values()):raise ValueError('确认材料格式错误')
        if not re.fullmatch(r'(?:[0-9a-f]{16}|[0-9a-f]{64})',item.get('ast_hash','')): raise ValueError('候选标识无效')
        clean.append({**{k:item.get(k,'') for k in allowed if k!='holdoutToken'},
            'authorization_sha256':hashlib.sha256(item.get('holdoutToken','').encode()).hexdigest()})
    digest=hashlib.sha256(json.dumps(clean,sort_keys=True).encode()).hexdigest()
    directory=workdir/'confirmation_submissions';directory.mkdir(parents=True,exist_ok=True)
    receipt=directory/(rid+'.json')
    with file_lock(directory/'dispatch',timeout=10) as locked:
        if not locked: raise ValueError('另一批确认正在提交，请稍后重试本次请求')
        if receipt.exists():
            saved=json.loads(receipt.read_text(encoding='utf-8'))
            if saved['request_hash']!=digest: raise ValueError('本次提交编号已用于另一组选择，请刷新后重新提交')
            result=saved['result']
            if saved.get('inflight'):
                result={**result,'skipped':result['skipped']+[{'ast_hash':x['ast_hash'],'factor_id':'',
                    'status':'submission_unknown','reason':'上次提交中断，请先核对对应任务，避免重复执行'} for x in saved['inflight']]}
            return {**result,'replayed':True,'requestId':rid}
        result={'submitted':0,'runs':[],'skipped':[],'requestId':rid}
        state={'schema':'confirmation-submission-v1','request_hash':digest,'result':result,'inflight':[]}
        def persist(): atomic_write_text(receipt,json.dumps(state,ensure_ascii=False,indent=2))
        persist()
        pending={p.get('ast_hash'):p for p in read_pending()}
        seen=set(); used_authorizations=set()
        for item in items:
            ast=item['ast_hash']; candidate=pending.get(ast)
            failure={'ast_hash':ast,'factor_id':(candidate or {}).get('factor_id','')}
            if ast in seen:
                result['skipped'].append({**failure,'status':'duplicate','reason':'本批次已处理该因子'})
                persist();continue
            seen.add(ast)
            if candidate is None:
                result['skipped'].append({**failure,'status':'not_pending','reason':'该因子已不在待确认队列，请刷新状态'})
                persist();continue
            state['inflight']=[{'ast_hash':ast,'run_id':item.get('run_id','')}];persist()
            try:
                authorization_sha=hashlib.sha256(item.get('holdoutToken','').encode()).hexdigest()
                if authorization_sha in used_authorizations:
                    raise SubmissionBlocked('authorization_reused','一次性授权已用于本批次另一项因子，请提供独立授权')
                if _canonical_ast_hash(candidate['expression'])!=ast:
                    raise SubmissionBlocked('candidate_mismatch','待确认因子标识与表达式不一致')
                # Never accept a client-supplied expression, threshold or window.
                rec=submit_confirmation(runner,{**item,'source_factor_id':candidate.get('factor_id')},item.get('holdoutToken',''),repo_root=repo_root,
                    history_rows=history_rows(),via='selected_confirmation_ui')
                result['runs'].append(_public_run(rec));result['submitted']+=1
                used_authorizations.add(authorization_sha)
                # Serialize with worker appends. Remove only the exact queued version.
                with file_lock(pending_file,timeout=10) as queue_locked:
                    if not queue_locked: raise RuntimeError('队列清理暂时不可用')
                    old=pending_file.read_text(encoding='utf-8').splitlines() if pending_file.exists() else []
                    kept=[]
                    for line in old:
                        try: remove=json.loads(line)==candidate
                        except ValueError:remove=False
                        if not remove:kept.append(line)
                    atomic_write_text(pending_file,'\n'.join(kept)+ ('\n' if kept else ''))
            except SubmissionBlocked as exc:
                result['skipped'].append({**failure,'status':exc.status,'reason':exc.reason})
            except Exception:
                if any(r['runId']==item.get('run_id') for r in result['runs']):
                    result.setdefault('warnings',[]).append({'ast_hash':ast,'reason':'任务已提交，队列显示可能尚未更新，请勿重复执行'})
                else:
                    result['skipped'].append({**failure,'status':'submission_error','reason':'本项提交未完成，请核对任务状态后重试'})
            state['inflight']=[];persist()
        return result
