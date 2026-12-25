"""Materialize the reviewed 12-announcement scope; never edit supplier exports."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from certalpha.csmar_settlement import _identity, AUDIT_FIELDS
from certalpha.evaluation_protocol import content_hash
from certalpha.action_supplements import REGISTRY_REL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit', type=Path, required=True)
    args = parser.parse_args()
    source = args.audit
    out = (ROOT / REGISTRY_REL).parent
    out.mkdir(parents=True, exist_ok=False)
    receipts = json.loads((source / 'action_announcement_receipts.json').read_text(encoding='utf-8'))
    inventory = json.loads((source / 'source_manifest.json').read_text(encoding='utf-8'))
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files, docs = {}, {}
    for item in receipts:
        r = item['receipts'][0]
        src = Path(r['pdf_path'])
        if sha(src) != r['sha256'] or inventory[str(src.resolve())] != sha(src):
            raise ValueError('source PDF changed')
        dst = out / src.name
        shutil.copyfile(src, dst)
        text = src.with_suffix('.txt')
        if inventory[str(text.resolve())] != sha(text):
            raise ValueError('source extraction changed')
        shutil.copyfile(text, out / text.name)
        files[str(dst.resolve())] = sha(dst)
        files[str((out / text.name).resolve())] = sha(out / text.name)
        docs[item['code']] = {**r, 'pdf_path': str(dst.resolve()), 'pdf_sha256':r['sha256'],
            'plan_reviewed': True, 'reviewer_type': 'assistant_source_review',
            'human_review_status': 'NOT_REVIEWED',
            'review_date': '2026-11-03',
            'page_number': 1,
            'quote': text.read_text(encoding='utf-8').split('PAGE 2')[0],
            'method': 'complete implementation allocation plan; zero only for omitted share leg in this event',
            'historical_vendor_availability_certified': False}
    snapshot = source / 'hs300_sample_corporate_action_source.csv'
    if inventory[str(snapshot.resolve())] != sha(snapshot):
        raise ValueError('source snapshot changed')
    shutil.copyfile(snapshot, out / snapshot.name)
    files[str((out / snapshot.name).resolve())] = sha(out / snapshot.name)
    events = []
    for row in csv.DictReader(snapshot.open(encoding='utf-8-sig')):
        row['Schedu'] = '3'
        changes = {f:'0' for f in ('Perspt', 'Pertran') if not row[f]}
        if changes:
            events.append({'event_key': list(_identity(row)), 'changes': changes,
                'expected_source_fields': {f:row.get(f) or None for f in AUDIT_FIELDS},
                'review': docs[row['Stkcd']]})
    if len(events) != 11 or sum(len(e['changes']) for e in events) != 20:
        raise ValueError('unexpected supplement scope')
    payload = {'schema':'certalpha.event-supplements/v1',
        'scope':'2022-01-04 to 2022-04-29 hs300 sample; 11 amended events / 12 source announcements',
        'events': events, 'source_files_sha256':files,
        'blanket_null_fill':False, 'full_market_pit_certified':False,
        'investor_tax_model_certified':False}
    payload['sha256'] = content_hash(payload)
    (out / 'registry.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'registry':str(out/'registry.json'),'events':len(events),'fields':20}))


if __name__ == '__main__':
    main()
