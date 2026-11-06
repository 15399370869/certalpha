"""Publish verified research reports atomically, retaining every previous binding."""
import argparse,json,os,shutil
from datetime import datetime,timezone
from pathlib import Path
from certalpha.public_factor_catalog import file_sha
from certalpha.d2_indicator_web import overview

def publish(root,latest,historical,ledger,asof):
    root=Path(root);base=root/'certalpha_runs/d2_indicators';base.mkdir(parents=True,exist_ok=True)
    reports={}
    for key,folder in [('latest',latest),('historical',historical),('ledger',ledger)]:
        folder=Path(folder);report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
        if key!='ledger':
            if (report.get('schema')!='d2-factor-indicators/v1' or report['status']!='COMPLETED_RETROSPECTIVE_DIAGNOSTIC'
                or not report['validation']['feature_prefix_reproduced'] or report['scope']['stock_count']!=240
                or file_sha(folder/'panels.npz')!=report['panel_sha256']):raise ValueError('input integrity gate failed: '+key)
        if key=='latest' and report['scope']['latest_input']!=asof:raise ValueError('latest report does not match expected close')
        if key=='latest' and (report['validation']['latest_observed_stocks']<.8*report['scope']['stock_count']
            or report['frozen_d2']['metrics']['valid_ic_days']<20):raise ValueError('latest numerical coverage gate failed')
        if key=='ledger':
            if (report.get('schema')!='d2-research-ledger/v1' or
                report['input_report_sha256']!=file_sha(Path(historical)/'report.json')):raise ValueError('ledger is not bound to historical report')
            for name,sha in report['artifacts'].items():
                p=(folder/name).resolve()
                if not p.is_relative_to(folder.resolve()) or file_sha(p)!=sha:raise ValueError('ledger hash mismatch')
        digest=file_sha(folder/'report.json');target=base/(key+'_'+digest[:16])
        if not target.exists():shutil.copytree(folder,target)
        if file_sha(target/'report.json')!=digest:raise ValueError('archive collision')
        reports[key]=dict(path=str((target/'report.json').relative_to(base)).replace('\\','/'),sha256=digest)
    binding=dict(schema='d2-active-indicators/v1',published_at=datetime.now(timezone.utc).isoformat(),**reports)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    archive=base/('binding_'+stamp+'.json');archive.write_text(json.dumps(binding,ensure_ascii=False,indent=2),encoding='utf-8')
    # Validate all references using a temporary root before replacing the active binding.
    for ref in reports.values():
        if file_sha(base/ref['path'])!=ref['sha256']:raise ValueError('archived report changed')
    tmp=base/('active_'+stamp+'.tmp');tmp.write_text(archive.read_text(encoding='utf-8'),encoding='utf-8')
    previous=(base/'active.json').read_bytes() if (base/'active.json').exists() else None
    os.replace(tmp,base/'active.json')
    result=overview(root)
    if result is None or result.get('error'):
        if previous is None:(base/'active.json').unlink()
        else:
            tmp.write_bytes(previous);os.replace(tmp,base/'active.json')
        raise ValueError('published binding verification failed; previous binding restored')
    return binding

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    for n in ('latest','historical','ledger'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--asof',required=True);a=p.parse_args()
    print(json.dumps(publish(a.root,a.latest,a.historical,a.ledger,a.asof)))
