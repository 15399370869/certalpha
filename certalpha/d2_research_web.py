"""Read only the server-bound D2 numerical research artifact, checking its chain."""
import json
from pathlib import Path
from .public_factor_catalog import file_sha
from .d2_research_v2 import SCHEMA,code_binding


def overview(root):
    from .d2_indicator_web import overview as indicators
    current=indicators(root)
    if current is not None:return current
    root=Path(root).resolve(); base=(root/'certalpha_runs').resolve()
    pointer=base/'d2_research_v2/latest.json'
    if not pointer.exists(): return None
    try:
        binding=json.loads(pointer.read_text(encoding='utf-8'))
        report_path=(root/binding['report']).resolve()
        if not report_path.is_relative_to(base): raise ValueError('D2 report outside evidence directory')
        if file_sha(report_path)!=binding['sha256']: raise ValueError('D2 report hash changed')
        report=json.loads(report_path.read_text(encoding='utf-8'))
        if report.get('schema')!=SCHEMA or report.get('status')!='COMPLETED_DEVELOPMENT':
            raise ValueError('D2 research is incomplete')
        for name,digest in report['artifacts'].items():
            path=(report_path.parent/name).resolve()
            if not path.is_relative_to(report_path.parent) or file_sha(path)!=digest:
                raise ValueError('D2 evidence changed: '+name)
        result={k:report[k] for k in ('schema','status','scope','factor_count','decision_count','snapshots',
            'latest','diagnostic','budget','independent_evaluation','production_use_allowed')}
        result['code_matches']=report['scope']['code_version']==code_binding()
        return result
    except Exception as exc:
        return dict(error=str(exc),status='EVIDENCE_BLOCKED',production_use_allowed=False)
