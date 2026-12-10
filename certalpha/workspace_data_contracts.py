"""Read-only registered data contracts for the local workspace."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bound(root, pointer, field, hash_field, base):
    binding = json.loads(pointer.read_text(encoding='utf-8'))
    path = (base / binding[field]).resolve()
    if not path.is_relative_to((root/'certalpha_runs').resolve()):
        raise ValueError('登记报告路径越界')
    if _sha(path) != binding[hash_field]:
        raise ValueError('登记报告哈希不一致')
    return json.loads(path.read_text(encoding='utf-8')), path, binding[hash_field]


def overview(root):
    root = Path(root).resolve()
    runs = root/'certalpha_runs'
    rows = []
    definitions = [
        ('hmm', 'HMM 市场序列与交易日历', runs/'d2_hmm_research/latest.json'),
        ('d2', 'D2 冻结因子研究输入', runs/'d2_research_v2/latest.json'),
        ('daily', 'D2 每日输入口径核对', runs/'d2_daily_20261102/csmar_contract_latest.json'),
    ]
    for ident, name, pointer in definitions:
        row = dict(id=ident, name=name, state='unregistered', recorded_status='', interval=[],
                   reason='未登记报告', report_sha256='', bindings={})
        try:
            if not pointer.is_file():
                rows.append(row)
                continue
            if ident == 'daily':
                binding = json.loads(pointer.read_text(encoding='utf-8'))
                directory = (pointer.parent/binding['directory']).resolve()
                if not directory.is_relative_to(runs.resolve()):
                    raise ValueError('登记目录越界')
                path = directory/'report.json'
                digest = _sha(path)
                if digest != binding['report_sha256']:
                    raise ValueError('输入核对报告哈希不一致')
                report = json.loads(path.read_text(encoding='utf-8'))
                if not isinstance(report, dict):
                    raise ValueError('报告结构无效')
                row.update(interval=[report.get('official_feature_last_session'), report.get('requested_session')],
                           recorded_status=report.get('status',''), reason='官方特征覆盖日与所请求日期分别列示',
                           bindings={'最近官方交易日':report.get('csmar_last_session','未知')})
            else:
                base = pointer.parent if ident == 'hmm' else root
                report, path, digest = _bound(root,pointer,'report','sha256',base)
                if not isinstance(report, dict):
                    raise ValueError('报告结构无效')
                scope = report.get('scope') or {}
                if not isinstance(scope, dict):
                    raise ValueError('合同结构无效')
                if ident == 'hmm':
                    if report.get('schema') not in ('d2-hmm-research/v1','d2-hmm-research/v2'):
                        raise ValueError('未知 HMM 合同版本')
                    if _sha(path.with_name('observations.json')) != report['observations_sha256']:
                        raise ValueError('HMM 观察工件发生变化')
                    row.update(interval=[scope.get('start'),scope.get('end')],
                               recorded_status=report['schema'],
                               reason='登记市场观察及其交易日历，逐日可用性以研究报告为准',
                               bindings={k:scope[k] for k in ('market_id','market_sha256','calendar_sha256') if k in scope})
                else:
                    if report.get('schema') != 'd2-three-layer-research/v2':
                        raise ValueError('未知 D2 合同版本')
                    row.update(interval=scope.get('interval',[]),recorded_status=report.get('status',''),
                               reason='冻结开发区输入，覆盖范围按所登记的报告显示',
                               bindings={k:scope[k] for k in ('data_version','input_panel_sha256','input_manifest_sha256','label','protocol_hash') if k in scope})
            row.update(state='bound', report_sha256=digest, report=str(path.relative_to(root)))
        except (OSError, ValueError, KeyError, TypeError):
            row.update(state='blocked',reason='报告缺失、格式错误或身份绑定失败，请核对登记工件')
        rows.append(row)
    return dict(schema='workspace-data-contracts/v1',
                checked_at=datetime.now(timezone.utc).isoformat(),rows=rows,
                note='这里展示登记快照及其身份核验。数据实时性、逐日缺口和准入结论以相应任务的检查报告为准。')

