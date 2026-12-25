"""Register verified source archives and prior profiles without admitting trading data."""
import argparse,hashlib,json,zipfile
from pathlib import Path
from datetime import datetime,timezone

def file_sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def register(profile_path,out):
    profile_path=Path(profile_path);profiles=json.loads(profile_path.read_text(encoding='utf-8'))
    verified=[]
    for profile in profiles:
        source=Path(profile['path'])
        if file_sha(source)!=profile['zip_sha256']:raise ValueError('source changed: '+str(source))
        with zipfile.ZipFile(source) as z:
            dictionaries=[n for n in z.namelist() if n.endswith('.txt')]
            if len(dictionaries)!=1:raise ValueError('ambiguous dictionary')
            raw=z.read(dictionaries[0])
            try:text=raw.decode('utf-8-sig')
            except UnicodeError:text=raw.decode('gb18030')
            if text!=profile['schema']:raise ValueError('dictionary/profile mismatch')
        verified.append((profile,raw,text))
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    records=[]
    for profile,raw,text in verified:
        name=profile['id']+'_dictionary.txt';(out/name).write_text(text,encoding='utf-8')
        fields=[line.split(' [',1)[0] for line in text.splitlines() if ' [' in line]
        records.append({'source_id':profile['id'],'path':profile['path'],'zip_sha256':profile['zip_sha256'],
            'dictionary':name,'dictionary_sha256':file_sha(out/name),'fields':fields,
            'profile_scope':profile['profile_scope'],'status':'PROFILED_UNADMITTED','formal_use_allowed':False,
            'coverage_denominator_registered':False,'profile':{k:profile[k] for k in ('rows','stocks','null_counts','date_ranges','enums') if k in profile}})
    body={'schema':'certalpha.csmar-upload-registry/v1','registered_at':datetime.now(timezone.utc).isoformat(),
        'source_profiles_sha256':file_sha(profile_path),'sources':records,'formal_use_allowed':False,
        'blockers':['No source-specific coverage denominator and complete event reconciliation registered',
                    'Schema-only financial workbook is not row-certified',
                    'Admission requires a separate frozen contract; status flags cannot grant execution rights'],
        'code_sha256':file_sha(__file__)}
    (out/'source_profiles.json').write_bytes(profile_path.read_bytes())
    (out/'registry.json').write_text(json.dumps(body,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'registry.json.sha256').write_text(file_sha(out/'registry.json')+'\n',encoding='ascii')
    return {'registered':len(records),'formal_use_allowed':False,'registry_sha256':file_sha(out/'registry.json')}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--profiles',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    print(json.dumps(register(a.profiles,a.out)))
