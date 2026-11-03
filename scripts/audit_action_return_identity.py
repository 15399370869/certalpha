"""Reconcile development corporate actions against raw/adjusted price identity."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from certalpha.csmar_loader import CSMAR_DIR
from certalpha.corporate_action_reconciliation import reconcile_actions
from certalpha.evaluation_protocol import content_hash


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();source=Path(a.package)
    package=json.loads(source.read_text(encoding='utf8'))
    if package.get('sha256')!=content_hash({k:v for k,v in package.items() if k!='sha256'}):
        raise ValueError('source package modified')
    if package['query']['end']>='2026-10-27':raise ValueError('development-only audit')
    rows=package['rows']+package['rejected']
    files=[f for f in sorted((Path(CSMAR_DIR)/'TRD_Dalyr').glob('*.parquet')) if f.name[:4] in ('2021','2022','2023')]
    data=pd.concat([pd.read_parquet(f,columns=['Stkcd','Trddt','Clsprc','Adjprcwd']) for f in files],ignore_index=True)
    data=data[data.Stkcd.isin(package['query']['codes'])].sort_values(['Stkcd','Trddt'])
    if data.duplicated(['Stkcd','Trddt']).any():raise ValueError('duplicate raw price source')
    data['previous_close']=data.groupby('Stkcd').Clsprc.shift(1)
    data['previous_adjusted']=data.groupby('Stkcd').Adjprcwd.shift(1)
    quotes=data.set_index(['Stkcd','Trddt'])
    inputs=[]
    for r in rows:
        f=r['source_fields']; key=(f['Stkcd'],f['Exdistdt'])
        q=quotes.loc[key] if key in quotes.index else {}
        item={'event_id':r.get('event_id', '|'.join(str(v) for v in r['event_key'])),
              'source_ref':r['source_ref'],'event_scope_complete':r in package['rows'],
              'raw_previous_close':q.get('previous_close'),'raw_close':q.get('Clsprc'),
              'adjusted_previous_close':q.get('previous_adjusted'),'adjusted_close':q.get('Adjprcwd'),
              'split_numerator':r.get('split_numerator'),'split_denominator':r.get('split_denominator'),
              'gross_cash_per_old_share':f['Btperdiv']}
        inputs.append(item)
    report=reconcile_actions(inputs)
    report.update({'source_package':str(source.resolve()),'source_package_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                   'price_files_sha256':{str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
                   'development_only':True,'labels_accessed':False,
                   'queue_rule':'missing evidence remains queued; identity conflicts require source investigation, no automatic patch'})
    report['sha256']=content_hash({k:v for k,v in report.items() if k!='sha256'})
    target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x',encoding='utf8') as f:json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(report['counts'],indent=2))


if __name__=='__main__':main()
