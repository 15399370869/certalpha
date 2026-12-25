"""Flag supplier/summary numeric conflicts; summaries are not announcement proof."""
import json,re
from decimal import Decimal
from pathlib import Path
from certalpha.daily_sim_campaign import save_new,sha

def main():
    root=Path(__file__).resolve().parents[1]
    source=root/'certalpha_runs/csmar_dividend_refresh_20261030/announcement_closeout_v3/merged_rows.json'
    rows=json.loads(source.read_text(encoding='utf8'))['rows'];suspects=[]
    for r in rows:
        text=r.get('Annocont') or ''
        if not text.startswith('10'):continue
        for field,pattern in [('Btperdiv',r'派(?:现)?([0-9.]+)元'),('Pertran',r'转增([0-9.]+)'),('Perspt',r'送([0-9.]+)股')]:
            hit=re.search(pattern,text)
            if hit and r.get(field) is not None:
                reported=Decimal(str(r[field]));summary=Decimal(hit.group(1))/10
                if reported!=summary:
                    suspects.append({'event_key':[str(r[k]) for k in ('Stkcd','Finyear','Disye','Rank')],
                        'field':field,'supplier_per_share':str(reported),'summary_per_share':str(summary),
                        'summary':text,'status':'REQUIRES_IMPLEMENTATION_ANNOUNCEMENT_NO_AUTOMATIC_REPAIR'})
    out=source.parent/'summary_precision_queue.json'
    save_new(out,{'source_path':str(source.resolve()),'source_sha256':sha(source),'checked_rows':len(rows),
        'suspects':suspects,'suspect_fields':len(suspects),'summary_is_not_primary_evidence':True,
        'numeric_parser_scope':'simple explicit ten-share summaries only; unmatched summaries unverified',
        'formal_evaluation_authorized':False})
    print(json.dumps({'suspect_fields':len(suspects),'events':len({tuple(x['event_key']) for x in suspects})}))

if __name__=='__main__':main()
