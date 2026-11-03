"""Install explicit direct snapshots after rechecking original workbook rows."""
from pathlib import Path
import argparse,datetime,hashlib,io,json,shutil,zipfile
from lxml import etree as E

ROOT=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--inspection',type=Path,required=True);args=ap.parse_args()
 inv=json.loads((args.inspection/'archive_inventory.json').read_text(encoding='utf8'))
 groups=json.loads((args.inspection/'snapshots.json').read_text(encoding='utf8'))
 selected=[g for g in groups if (g['index'],g['date']) in {('000300','2011-12-30'),('000300','2014-12-31'),('000852','2014-12-31')}]
 if len(selected)!=3:raise ValueError('expected three direct snapshots')
 folder=ROOT/'data_csmar/universe_snapshots';dest=folder/'accepted_v3'
 if (folder/'active_registry_v3.json').exists():raise FileExistsError('registry already exists; new acceptance requires a new version')
 copied={};N='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
 for a in inv:
  src=Path(a['path'])
  if digest(src)!=a['sha256']:raise ValueError('uploaded archive changed')
  wanted={}
  for g in selected:
   for code,r in g['members'].items():
    if r['archive']==src.name:wanted.setdefault(r['workbook'],{})[r['row']]=(g,code,r)
  with zipfile.ZipFile(src) as z:
   for book,rows in wanted.items():
    blob=z.read(book);known=next(x['sha256'] for x in a['workbooks'] if x['name']==book)
    if hashlib.sha256(blob).hexdigest()!=known:raise ValueError('workbook hash changed')
    found=set()
    with zipfile.ZipFile(io.BytesIO(blob)) as wb:
     for _,node in E.iterparse(wb.open('xl/worksheets/sheet1.xml'),events=('end',),tag=N+'row'):
      rn=int(node.get('r'))
      if rn in rows:
       values={''.join(c for c in cell.get('r') if c.isalpha()):''.join(cell.itertext()).strip() for cell in node}
       g,code,item=rows[rn]
       if (values.get('D'),values.get('M'),values.get('N'),values.get('P'))!=(g['index'],g['date'],code,item['weight']):raise ValueError('extracted snapshot does not match original row')
       found.add(rn)
      node.clear()
      while node.getprevious() is not None:del node.getparent()[0]
      if rn>=max(rows):break
    if found!=set(rows):raise ValueError('source rows missing')
  target=dest/'sources'/src.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,target)
  if digest(target)!=a['sha256']:raise ValueError('archive copy hash mismatch')
  copied[src.name]=a['sha256']
 entries=[]
 for g in selected:
  idx,date=g['index'],g['date'];stem=f'{idx}_{date}';source=dest/(stem+'_source.json')
  write(source,{'index_code':idx,'effective_date':date,'members':sorted(g['members']),'source_rows':g['members']})
  archives=sorted({x['archive'] for x in g['members'].values()})
  snap={'index_code':idx,'effective_date':date,'available_date':str(datetime.date.fromisoformat(date)+datetime.timedelta(days=1)),
    'members':sorted(g['members']),'source_file':source.name,'source_sha256':digest(source),'source_format':'membership-json/v1',
    'provider_version':'RESSET:sha256:'+copied[archives[0]],'historical_publication_verified':False,
    'availability_basis':'historical supplier close snapshot; usable from following calendar day under user acceptance; exact release time not asserted',
    'supporting_sources':[{'source_file':'sources/'+n,'source_sha256':copied[n]} for n in archives],
    'acceptance':{'status':'PASS','scope':{'index_code':idx,'start':date,'end':date,'fields':['constituent_membership']},
      'checks':['direct workbook rows re-extracted','unique expected membership count','original archive and workbook SHA256'],
      'original_notice_required':False,'all_fields_pit_certified':False}}
  expected=300 if idx=='000300' else 1000
  if len(snap['members'])!=expected or len(set(snap['members']))!=expected:raise ValueError('bad seed cardinality')
  path=dest/(stem+'.json');write(path,snap);entries.append({'index_code':idx,'path':path.relative_to(folder).as_posix(),'sha256':digest(path)})
 registry={'schema':'active-index-snapshots/v3','indices':['000300','000852'],'snapshots':entries,
   'authorization':'2026-11-03 user: integrate accepted snapshots and match acceptance scope to checks',
   'historical_files_preserved':True,'reconstructed_launch_seed_activated':False}
 write(folder/'active_registry_v3.json',registry)
 write(ROOT/'certalpha_runs/index_scope_acceptance_20261103_v3/anchor_installation.json',registry|{'source_archives':copied})
 print(json.dumps({'installed_snapshots':len(entries),'verified_original_rows':sum(len(g['members']) for g in selected),'registry_sha256':digest(folder/'active_registry_v3.json')},ensure_ascii=False))
if __name__=='__main__':main()
