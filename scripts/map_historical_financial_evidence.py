"""Map each suspect financial row to original issuer PDFs; never auto-approve text hits."""
import hashlib,json,re,sys
from pathlib import Path
from decimal import Decimal
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from certalpha.csmar_loader import FIN_CSMAR_FIELDS
OUT=ROOT/'certalpha_runs/historical_source_adjudication_20261103_v1'
OLD=ROOT/'certalpha_runs/historical_pit_hardening_20261103_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    suspects=json.loads((OLD/'financial_consumption_audit.json').read_text(encoding='utf-8'))['prior_temporal_metadata_recheck']
    receipts=json.loads((OUT/'collection.json').read_text(encoding='utf-8'))['receipts']
    frames={};rows=[];bindings={}
    for rec in suspects:
        table=rec['table'];period=rec['report_period'];code=rec['code'];key=(table,period[:4])
        if key not in frames:
            parts=[]
            for p in sorted((ROOT/'data_csmar'/table).glob(period[:4]+'*.parquet')):
                w=pd.read_parquet(p);w['_source_file']=str(p.relative_to(ROOT));w['_source_row']=w.index;parts.append(w);bindings[str(p.relative_to(ROOT))]=sha(p)
            frames[key]=pd.concat(parts,ignore_index=True)
        raw=frames[key]; found=raw[raw.Stkcd.eq(code)&raw.Accper.eq(period)&raw.Typrep.eq('A')]
        if len(found)!=1:raise ValueError(f'ambiguous financial identity {code} {period} {table}')
        source=found.iloc[0];values={fld:None if pd.isna(source[col]) else format(Decimal(str(source[col])),'f') for fld,(tbl,col) in FIN_CSMAR_FIELDS.items() if tbl==table}
        candidates=[]
        for doc in receipts:
            if doc['code']!=code or doc['role']!='FINANCIAL_REPORT_CANDIDATE':continue
            title=doc['title'];keys={'03-31':['第一季度','一季度'],'06-30':['半年度','半年','中期'],'09-30':['第三季度','三季度'],'12-31':['年度','年报']}[period[5:]]
            if period[:4] not in title or not any(x in title for x in keys) or (period[5:]=='12-31' and '半年度' in title):continue
            pages=json.loads((ROOT/doc['pages_path']).read_text(encoding='utf-8'))
            hits={}
            for fld,value in values.items():
                if value is None or Decimal(value)==0:continue
                token=f'{Decimal(value):,.2f}'
                hit=[]
                for p in pages:
                    for match in re.finditer(re.escape(token),p['text']):
                        hit.append({'page':p['page'],'start':match.start(),'end':match.end(),'context':p['text'][max(0,match.start()-65):match.end()+65]})
                if hit:hits[fld]=hit
            candidates.append({**doc,'numeric_occurrences':hits,'nonzero_source_field_count':sum(v is not None and Decimal(v)!=0 for v in values.values()),'matched_nonzero_fields':len(hits),
                'review_status':'VALUE_OCCURRENCES_ONLY_NOT_PERIOD_COLUMN_OR_ENTAILMENT_APPROVAL'})
        rows.append({**rec,'raw_file':source['_source_file'],'raw_file_sha256':bindings[source['_source_file']],'raw_row':int(source['_source_row']),
            'raw_identity':{k:str(source[k]) for k in ['Stkcd','Accper','Typrep','IfCorrect','DeclareDate']},'source_values':values,'candidates':candidates,
            'status':'SOURCE_FOUND_PENDING_FIELD_AND_VERSION_REVIEW' if candidates else 'NO_MATCHING_REPORT','production_action':'KEEP_QUARANTINED'})
    dictionaries={str((ROOT/'data/shufe_raw/_dicts'/f'{t}.txt').relative_to(ROOT)):sha(ROOT/'data/shufe_raw/_dicts'/f'{t}.txt') for t in ['FS_Combas','FS_Comins']}
    result={'rows':rows,'dictionary_sha256':dictionaries,'source_files_sha256':bindings,'summary':{'suspect_rows':len(rows),'rows_with_pdf_candidates':sum(bool(r['candidates']) for r in rows),'rows_with_all_nonzero_value_occurrences':sum(any(c['matched_nonzero_fields']==c['nonzero_source_field_count'] for c in r['candidates']) for r in rows)},
        'critical_semantics':'IfCorrect is a correction flag, not a revision sequence ID; DeclareDate can contain multiple correction dates. Numeric occurrences alone do not establish report column, version or availability.'}
    (OUT/'financial_version_evidence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result['summary']))
if __name__=='__main__':main()
