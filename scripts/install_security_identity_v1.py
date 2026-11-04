"""Install the authorized source-bound CSI1000 identity correction, once."""
from pathlib import Path
import copy
import hashlib
import json
import shutil
import sys
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from certalpha.universe_coverage import members_sha256


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf8'))
def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def main():
    base=ROOT/'data_csmar/universe_snapshots'
    run=ROOT/'certalpha_runs/security_identity_601313_20261103_v1'
    evidence=ROOT/'certalpha_runs/index_member_anomaly_20261103_v2'
    target=base/'identity_v1'
    registry_path=base/'active_registry_v4.json'
    if target.exists() or registry_path.exists():raise FileExistsError('preserve installed version; do not overwrite')
    registry=read(base/'active_registry_v3.json')
    snapshot_path=base/'accepted_v3/000852_2014-12-31.json'
    snap=read(snapshot_path)
    if '601313' in snap['members'] or '601360' not in snap['members']:raise ValueError('unexpected source identity')
    if sha(snapshot_path)!=next(e['sha256'] for e in registry['snapshots'] if e['index_code']=='000852'):
        raise ValueError('v3 source changed')
    status=read(evidence/'evidence_status.json')
    archive=Path(status['source_zip'])
    if sha(archive)!=status['source_sha256']:raise ValueError('RESSET2016 archive changed')
    inventory=read(evidence/'artifact_manifest.json')['files']
    for name in ['snapshots.json','reconciliation.json']:
        if sha(evidence/name)!=inventory[name]:raise ValueError('reference extraction changed')
    refs=[g for g in read(evidence/'snapshots.json') if g['index']=='000852']
    if sorted(g['date'] for g in refs)!=['2016-11-30','2016-12-30'] or any(len(g['members'])!=1000 for g in refs):
        raise ValueError('reference roster coverage changed')
    issuer=run/'issuer_2018_q1.html'
    text=issuer.read_bytes().decode('gb18030')
    if '2018年2月28日' not in text or '证券代码由601313变更为601360' not in text:
        raise ValueError('issuer identity fact missing')
    before={str(p.relative_to(ROOT)):sha(p) for p in list(base.rglob('*.json'))+list((ROOT/'data_csmar/IDX_Samples').glob('*.parquet'))}
    write(run/'protected_inputs_before.json',before)
    target.mkdir()
    sources=target/'sources';sources.mkdir()
    shutil.copy2(issuer,sources/'issuer_2018_q1.html')
    shutil.copy2(archive,sources/'resset_index_weights_2016.zip')
    master=ROOT/'data_csmar/AF_Co/ALL_p000.parquet'
    listing=pd.read_parquet(master)
    if not ((listing.Stkcd=='601313') & (listing.Listdt=='2012-01-16')).any():raise ValueError('old listing date mismatch')
    shutil.copy2(master,sources/'AF_Co_source.parquet')
    write(sources/'reference_snapshots_2016.json',{'archive_sha256':status['source_sha256'],'snapshots':refs})
    write(sources/'identity_fact.json',{
        'old_code':'601313','new_code':'601360','change_effective_date':'2018-02-28',
        'issuer_report':'issuer_2018_q1.html','section':'3.2','page':7,
        'url':'https://money.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?id=4365763&stockid=601360',
        'evidence_observed_at':'2026-11-03','retrospective_identity_correction':True,
        'historical_publication_verified':False,
        'scope':'Identity of bound historical constituent row only; not economic-model input available in 2014.'})
    normalized=['601313' if c=='601360' else c for c in snap['members']]
    rule={'schema':'security-identity-mapping/v1','mapping_id':'SSE_601313_601360_v1','version':1,
        'old_code':'601313','new_code':'601360','old_valid_from':'2012-01-16','new_valid_from':'2018-02-28',
        'index_code':'000852','snapshot_effective_date':'2014-12-31',
        'bound_snapshot_sha256':sha(snapshot_path),'bound_source_sha256':snap['source_sha256'],
        'normalized_members_sha256':members_sha256(normalized),
        'source_evidence':[{'path':str(p.relative_to(base)).replace('\\','/'),'sha256':sha(p)} for p in sorted(sources.iterdir())],
        'authorization':'2026-11-03 user: dated source-bound mapping version, production integration and replay',
        'acceptance_boundary':'Only this source-bound membership snapshot; issuer evidence observed retrospectively; not full PIT.'}
    mapping=target/'601313_601360_v1.json';write(mapping,rule)
    new=copy.deepcopy(registry);new['schema']='active-index-snapshots/v4'
    new['supersedes']={'path':'active_registry_v3.json','sha256':sha(base/'active_registry_v3.json')}
    for e in new['snapshots']:
        if e['index_code']=='000852':
            e['identity_normalization_required']=True
            e['identity_mapping']={'path':'identity_v1/601313_601360_v1.json','sha256':sha(mapping)}
    new['authorization']=rule['authorization']
    # Activation is the final write. No old snapshot or event is edited.
    write(registry_path,new)
    changed=[p for p,h in before.items() if sha(ROOT/p)!=h]
    write(run/'installation.json',{'registry':str(registry_path),'registry_sha256':sha(registry_path),
        'mapping_sha256':sha(mapping),'protected_inputs_changed':changed,
        'historical_publication_verified':False,'all_fields_pit_certified':False})
    if changed:raise RuntimeError('protected input changed')
    print('Activated v4 registry with dated, source-bound identity mapping',flush=True)


if __name__=='__main__':main()
