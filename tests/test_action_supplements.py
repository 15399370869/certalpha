import hashlib
import json
from pathlib import Path
import pytest
from certalpha.action_supplements import apply_action_supplements, REGISTRY_REL
from certalpha.csmar_settlement import AUDIT_FIELDS, _identity
from certalpha.evaluation_protocol import content_hash


@pytest.fixture
def fixture(tmp_path):
    pdf = tmp_path/'announcement.pdf'
    pdf.write_bytes(b'%PDF-test allocation plan')
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    row = dict(Stkcd='600030', Finyear=2021, Disye=2, Rank=1, Schedu=3,
               Regdt='2022-04-01', Exdistdt='2022-04-06', Ddadt='2022-03-29',
               Divdt='2022-04-06', Paydt=None, Perspt=None, Pertran=None,
               Btperdiv=1, Atperdiv=1, Annocont='cash only')
    entry = {'event_key':list(_identity(row)), 'changes':{'Perspt':'0','Pertran':'0'},
        'expected_source_fields':{k:row.get(k) for k in AUDIT_FIELDS},
        'review':{'plan_reviewed':True,'quote':'cash only plan',
                  'pdf_path':str(pdf),'pdf_sha256':digest}}
    registry={'schema':'certalpha.event-supplements/v1','events':[entry],
              'source_files_sha256':{str(pdf):digest}}
    path=tmp_path/REGISTRY_REL
    path.parent.mkdir(parents=True)
    def save():
        registry['sha256']=content_hash({k:v for k,v in registry.items() if k!='sha256'})
        path.write_text(json.dumps(registry),encoding='utf-8')
    save()
    return tmp_path,row,registry,save,pdf


def test_only_exact_event_filled_and_original_preserved(fixture):
    root,row,_,_,_=fixture
    other=dict(row,Rank=2)
    out,audit=apply_action_supplements([row,other],root=root)
    assert out[0]['Perspt']=='0' and out[1]['Perspt'] is None
    assert row['Perspt'] is None
    assert audit['applied_fields']==2
    assert out[0]['supplement_provenance']['original_fields']['Perspt'] is None


@pytest.mark.parametrize('field,value',[('Exdistdt','2022-04-07'),('Btperdiv',2),('Perspt',0.1)])
def test_source_snapshot_mismatch_rejected(fixture,field,value):
    root,row,_,_,_=fixture;row[field]=value
    with pytest.raises(ValueError,match='source row mismatch'):
        apply_action_supplements([row],root=root)


def test_replaced_pdf_fails(fixture):
    root,row,_,_,pdf=fixture;pdf.write_bytes(b'changed')
    with pytest.raises(ValueError,match='source changed'):
        apply_action_supplements([row],root=root)


def test_missing_pdf_fails(fixture):
    root,row,_,_,pdf=fixture;pdf.unlink()
    with pytest.raises(FileNotFoundError):apply_action_supplements([row],root=root)


def test_duplicate_event_rejected(fixture):
    root,row,r,save,_=fixture;r['events']*=2;save()
    with pytest.raises(ValueError,match='duplicate'):
        apply_action_supplements([row],root=root)


def test_unreviewed_or_illegal_change_rejected(fixture):
    root,row,r,save,_=fixture
    r['events'][0]['review']['plan_reviewed']=False;save()
    with pytest.raises(ValueError,match='unreviewed'):
        apply_action_supplements([row],root=root)
    r['events'][0]['review']['plan_reviewed']=True
    r['events'][0]['changes']['Divdt']='2022-04-01';save()
    with pytest.raises(ValueError,match='unsupported'):
        apply_action_supplements([row],root=root)


def test_unmatched_or_missing_registry_never_fills(tmp_path):
    row={'Stkcd':'600030','Perspt':None}
    out,audit=apply_action_supplements([row],root=tmp_path)
    assert out==[row] and audit['applied_fields']==0
