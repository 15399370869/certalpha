"""Hash-bound active D2 indicator bundle. Browser cannot choose evidence paths."""
import json
from pathlib import Path
from .public_factor_catalog import file_sha

def overview(root):
    root=Path(root).resolve();base=root/'certalpha_runs/d2_indicators'
    pointer=base/'active.json'
    if not pointer.exists():return None
    try:
        binding=json.loads(pointer.read_text(encoding='utf-8'))
        def load(key):
            ref=binding[key];path=(base/ref['path']).resolve()
            if not path.is_relative_to(base) or file_sha(path)!=ref['sha256']:raise ValueError('D2 artifact binding changed: '+key)
            report=json.loads(path.read_text(encoding='utf-8'))
            if key=='ledger':
                if report.get('schema')!='d2-research-ledger/v1':raise ValueError('unknown ledger schema')
                for name,sha in report['artifacts'].items():
                    artifact=(path.parent/name).resolve()
                    if not artifact.is_relative_to(path.parent) or file_sha(artifact)!=sha:raise ValueError('D2 ledger artifact changed')
            else:
                if file_sha(path.with_name('panels.npz'))!=report['panel_sha256']:raise ValueError('D2 input panel changed')
                if report['schema']!='d2-factor-indicators/v1':raise ValueError('unknown indicator schema')
            return report
        result=load('latest');result['historical']=load('historical');result['historical_ledger']=load('ledger')
        if result['historical_ledger']['input_report_sha256']!=binding['historical']['sha256']:raise ValueError('ledger historical binding mismatch')
        result['published_at']=binding['published_at'];return result
    except (OSError,ValueError,KeyError,TypeError) as exc:
        return dict(schema='d2-factor-indicators/v1',error=str(exc),production_use_allowed=False)
