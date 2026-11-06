import json
import pytest
from certalpha.public_factor_catalog import file_sha
from certalpha.d2_indicator_web import overview
from scripts.publish_d2_indicators import publish

def fixtures(tmp_path):
    folders=[]
    for name in ('latest','historical','ledger'):
        p=tmp_path/name;p.mkdir();folders.append(p)
        if name=='ledger':r=dict(schema='d2-research-ledger/v1',artifacts={},input_report_sha256=file_sha(tmp_path/'historical/report.json'))
        else:
            (p/'panels.npz').write_bytes(b'verified panel')
            r=dict(schema='d2-factor-indicators/v1',status='COMPLETED_RETROSPECTIVE_DIAGNOSTIC',
                panel_sha256=file_sha(p/'panels.npz'),scope=dict(stock_count=240,latest_input='2026-11-05'),
                validation=dict(feature_prefix_reproduced=True,latest_observed_stocks=226),
                frozen_d2=dict(metrics=dict(valid_ic_days=58)))
        (p/'report.json').write_text(json.dumps(r))
    return folders

def test_publish_and_fail_closed_on_changed_panel(tmp_path):
    latest,historical,ledger=fixtures(tmp_path);root=tmp_path/'root'
    binding=publish(root,latest,historical,ledger,'2026-11-05')
    assert overview(root)['scope']['latest_input']=='2026-11-05'
    p=root/'certalpha_runs/d2_indicators'/binding['latest']['path']
    p.with_name('panels.npz').write_bytes(b'changed')
    assert 'error' in overview(root)

def test_invalid_new_date_preserves_active_report(tmp_path):
    folders=fixtures(tmp_path);root=tmp_path/'root'
    publish(root,*folders,'2026-11-05');pointer=root/'certalpha_runs/d2_indicators/active.json'
    previous=pointer.read_bytes()
    with pytest.raises(ValueError):publish(root,*folders,'2026-11-06')
    assert pointer.read_bytes()==previous
