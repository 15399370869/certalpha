"""Expand observed OTC daily trade bars onto explicit account valuation dates."""
import argparse,json
from pathlib import Path
import pandas as pd
from certalpha.d2_otc_evidence import daily_evidence
from certalpha.hithink_increment import envelope
from certalpha.public_factor_catalog import file_sha

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--calendar',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    read=lambda path:json.loads(path.read_text(encoding='utf-8'))
    manifest=read(a.capture/'manifest.json')
    if file_sha(a.capture/'response.json')!=manifest['response_sha256']:raise ValueError('OTC capture changed')
    index=envelope(read(a.calendar))
    dates=pd.to_datetime([r['date_ms'] for r in index['data']['item']],unit='ms',utc=True).tz_convert('Asia/Shanghai').strftime('%Y-%m-%d').tolist()
    dates=sorted(d for d in dates if manifest['requested_start']<=d<=manifest['requested_end'])
    rows=daily_evidence(dates,read(a.capture/'response.json'),manifest)
    a.out.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(rows).to_csv(a.out/'price_evidence.csv',index=False,encoding='utf-8-sig')
    report=dict(schema='d2-otc-price-evidence/v1',calendar_scope='A-share account valuation dates; not proof of OTC trading schedule',
        observed_days=sum(r['evidence_state']=='OBSERVED_MARKET_PRICE' for r in rows),unknown_days=sum(r['evidence_state']=='UNKNOWN' for r in rows),
        latest=rows[-1],source=manifest,calendar_sha256=file_sha(a.calendar),evidence_sha256=file_sha(a.out/'price_evidence.csv'))
    (a.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(observed_days=report['observed_days'],unknown_days=report['unknown_days'],latest_state=rows[-1]['evidence_state'],latest_date=rows[-1]['date'])))
