"""Archive a bounded set of public issuer documents; never modify raw data."""
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone
import requests
import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'certalpha_runs/historical_pit_hardening_20261103_v1/sources'
SOURCES = [
    ('600817_restructuring', 'https://static.cninfo.com.cn/finalpage/2012-12-31/61971073.PDF'),
    ('000935_compensation', 'https://static.cninfo.com.cn/finalpage/2013-06-07/62565940.PDF'),
    ('002131_compensation', 'https://epaper.stcn.com/paper/zqsb/page/1/2013-06/18/B053/20130618B053_pdf.pdf'),
    ('000035_implementation', 'https://static.cninfo.com.cn/finalpage/2012-11-28/61843804.PDF'),
    ('000751_implementation', 'https://epaper.stcn.com/paper/zqsb/page/1/2013-12/26/B040/20131226B040_pdf.pdf'),
    ('000972_implementation', 'https://epaper.stcn.com/paper/zqsb/page/1/2013-02/20/B001/20130220B001_pdf.pdf'),
    ('000155_retrospective', 'https://static.cninfo.com.cn/finalpage/2017-06-22/1203638401.PDF'),
    ('002608_retrospective', 'https://disc.static.szse.cn/disc/disk03/finalpage/2022-04-29/411a26b6-3880-4f02-849f-68ba6332c74f.PDF'),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    old = {r['id']: r for r in json.loads((OUT/'receipts.json').read_text(encoding='utf-8'))} if (OUT/'receipts.json').exists() else {}
    receipts = []
    for name, url in SOURCES:
        receipt = {'id': name, 'url': url, 'retrieved_at': datetime.now(timezone.utc).isoformat()}
        try:
            path = OUT/(name+'.pdf')
            if path.exists() and name in old:
                content = path.read_bytes()
                if hashlib.sha256(content).hexdigest() != old[name]['sha256']:
                    raise ValueError('archived source changed')
                receipt['retrieved_at'] = old[name]['retrieved_at']
            else:
                r = requests.get(url, timeout=35, headers={'User-Agent': 'Mozilla/5.0'})
                r.raise_for_status()
                content = r.content
                if not content.startswith(b'%PDF'):
                    raise ValueError('response is not PDF')
                path.write_bytes(content)
            receipt.update(path=str(path), sha256=hashlib.sha256(content).hexdigest())
            with fitz.open(path) as doc:
                pages = [{'page': i+1, 'text': p.get_text()} for i, p in enumerate(doc)]
                hits = [p for p in pages if any(t in p['text'] for t in
                    ('0.079055', '22,246,847', '3,218.2016', '643.6403', '2012年转增',
                     '不需再作除权', '原股东持股数量不变', '13.870379'))]
                receipt['relevant_pages'] = [p['page'] for p in hits]
                for item in hits[:3]:
                    doc[item['page']-1].get_pixmap(matrix=fitz.Matrix(1.4,1.4)).save(OUT/f"{name}_p{item['page']}.png")
            (OUT/(name+'_text.json')).write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding='utf-8')
            receipt['status'] = 'ARCHIVED_NOT_SETTLEMENT_CERTIFIED'
        except Exception as exc:
            receipt.update(status='FETCH_FAILED', error=type(exc).__name__+': '+str(exc))
        receipts.append(receipt)
        print(json.dumps(receipt, ensure_ascii=False), flush=True)
    (OUT/'receipts.json').write_text(json.dumps(receipts, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
