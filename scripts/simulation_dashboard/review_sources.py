"""Download only source-bound public research artifacts, never arbitrary URL paths."""
import hashlib
import json
from pathlib import Path

MAX_BYTES = 20 * 1024 * 1024


def receipt(path, label, evidence_id, *, expected=None):
    path = Path(path)
    if path.suffix.lower() not in {'.json', '.csv'} or path.stat().st_size > MAX_BYTES:
        raise ValueError('来源格式或大小超出可下载范围')
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if expected is not None and sha != expected:
        raise ValueError('来源文件与已验收指纹不一致')
    return dict(path=str(path.resolve()), label=label, evidence_id=evidence_id, sha256=sha,
                size=len(raw), filename=path.name), raw


def read_bound(reference, allowed_roots):
    path = Path(reference['path']).resolve()
    if not any(path.is_relative_to(Path(root).resolve()) for root in allowed_roots):
        raise ValueError('来源文件不属于登记材料目录')
    _, raw = receipt(path, reference['label'], reference['evidence_id'], expected=reference['sha256'])
    return raw


def allowed_roots(project):
    project = Path(project)
    catalog = project / 'certalpha_runs/simulation_dashboard/catalog.json'
    rows = json.loads(catalog.read_text('utf-8-sig'))['datasets'] if catalog.exists() else []
    return [project, *(Path(row['root']) for row in rows),
            *(Path(row['original_root']) / 'historical_contract' for row in rows if row.get('continuous_journals') and row.get('original_root'))]
