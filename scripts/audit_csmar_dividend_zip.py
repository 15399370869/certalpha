"""Inspect a new supplier ZIP without replacing any existing source version."""
import argparse,hashlib,io,json,zipfile
from pathlib import Path
from collections import Counter
import openpyxl
import pandas as pd
from certalpha.daily_sim_campaign import save_new
from certalpha.csmar_settlement import normalize_dividends


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['zip','package','output']:p.add_argument('--'+k,required=True)
    a=p.parse_args();src=Path(a.zip);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    blob=src.read_bytes();(out/'source.zip').write_bytes(blob)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        raw=z.read(next(n for n in z.namelist() if n.endswith('.xlsx')))
        dictionary=z.read('CD_Dividend[DES][xlsx].txt')
        try:text=dictionary.decode('utf-8-sig')
        except UnicodeDecodeError:text=dictionary.decode('gb18030')
        (out/'CD_Dividend_dictionary.txt').write_text(text,encoding='utf8')
        w=openpyxl.load_workbook(io.BytesIO(raw),read_only=True,data_only=True)
        sheet=w[w.sheetnames[0]];sheet.reset_dimensions();it=sheet.iter_rows(values_only=True)
        header=list(next(it));next(it);next(it)
        rows=[dict(zip(header,row)) for row in it if row and row[0] is not None];w.close()
    frame=pd.DataFrame(rows)
    numbers={'Perspt','Pertran','Btperdiv','Atperdiv','Disye','Schedu','Rank','DistributionBaseShares',
             'Numsptr','Numdiv','Price1','Price2','Ammopub','Annopub'}
    for field in frame.columns:
        if field not in numbers:frame[field]=frame[field].map(lambda v:None if pd.isna(v) else str(v))
    path=out/'raw_table.parquet';frame.to_parquet(path,index=False)
    ref=str(path.resolve());digest=hashlib.sha256(path.read_bytes()).hexdigest()
    def key(r):return (str(r['Stkcd']),str(int(float(r['Finyear']))),str(int(float(r['Disye']))),str(int(float(r['Rank']))))
    lookup={};duplicates=Counter()
    for idx,r in frame.iterrows():
        try:k=key(r)
        except (ValueError,TypeError):continue
        duplicates[k]+=1;lookup[k]=(idx,r.to_dict())
    target=json.loads(Path(a.package).read_text(encoding='utf8'))
    selected=[];changes=[];unmatched=[]
    for t in target['rejected']:
        f=t['source_fields'];k=key(f)
        if k not in lookup or duplicates[k]!=1:
            unmatched.append({'event_key':list(k),'matches':duplicates[k]});continue
        idx,r=lookup[k];selected.append({**r,'source_ref':ref+'#row='+str(idx),'source_sha256':digest})
        delta={}
        for field in ['Perspt','Pertran','Btperdiv','Regdt','Exdistdt','Paydt','Divdt','Ddadt']:
            before=f.get(field);v=r.get(field);after=None if pd.isna(v) else str(v)
            if before!=after:delta[field]={'old':before,'new':after}
        if delta:changes.append({'event_key':list(k),'changes':delta})
    package=normalize_dividends(selected,dictionary_path=out/'CD_Dividend_dictionary.txt',
        cash_basis='supplier_reported_gross',source_files={ref:digest})
    (out/'strict_target_package.json').write_text(json.dumps(package,ensure_ascii=False,indent=2),encoding='utf8')
    report=save_new(out/'comparison.json',{'zip_sha256':hashlib.sha256(blob).hexdigest(),
        'xlsx_sha256':hashlib.sha256(raw).hexdigest(),'total_rows':len(frame),
        'fiscal_year_min':str(frame.Finyear.dropna().min()),'fiscal_year_max':str(frame.Finyear.dropna().max()),
        'proposal_date_max':str(frame.Ppdadt.dropna().max()),'target_rows':len(target['rejected']),
        'matched_unique':len(selected),'unmatched':unmatched,'changed_target_rows':len(changes),'changes':changes,
        'strict_accepted_target_rows':package['accepted_rows'],'strict_rejected_target_rows':package['rejected_rows'],
        'reason_counts':package['reason_counts'],'original_files_replaced':False})
    print(json.dumps({k:v for k,v in report.items() if k not in ['changes','unmatched']},indent=2))


if __name__=='__main__':main()
