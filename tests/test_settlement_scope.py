import json
import pytest
from certalpha.settlement_scope import apply_settlement_scope, POLICY_REL
from certalpha.evaluation_protocol import content_hash
from certalpha.csmar_settlement import AUDIT_FIELDS


@pytest.fixture
def scoped(tmp_path):
    row={'Stkcd':'600887','Finyear':'1995.0','Disye':'2.0','Rank':'1.0',
         'Schedu':'3.0','Regdt':'1995-12-31','Ddadt':'1996-05-16',
         'Btperdiv':'0.2','source_sha256':'a'*64,'source_ref':'original#row=1'}
    e={'event_key':['600887','1995','2','1'],'source_sha256':'a'*64,
       'source_fields':{f:row.get(f) for f in AUDIT_FIELDS},'reason':'explicit user ruling'}
    p={'schema':'certalpha.settlement-scope/v1','scope_start':'2015-01-01',
       'authorization':'test authorization','explicit_exclusions':[e]}
    p['sha256']=content_hash(p)
    path=tmp_path/POLICY_REL;path.parent.mkdir(parents=True);path.write_text(json.dumps(p))
    return tmp_path,row


def test_exact_authorized_event_excluded_and_retained_in_audit(scoped):
    root,row=scoped
    kept,audit=apply_settlement_scope([row],root=root,start='2015-01-01')
    assert not kept and len(audit['excluded_events'])==1
    assert audit['excluded_events'][0]['source_fields']['Regdt']=='1995-12-31'
    assert row['Finyear']=='1995.0'


def test_older_query_does_not_rewrite_history(scoped):
    root,row=scoped
    kept,audit=apply_settlement_scope([row],root=root,start='1995-01-01')
    assert kept==[row] and not audit['applied']


def test_unknown_new_event_not_dropped(scoped):
    root,row=scoped
    new={**row,'Finyear':'2020.0','Ddadt':'2021-06-01'}
    kept,audit=apply_settlement_scope([row,new],root=root,start='2015-01-01')
    assert kept==[new] and len(audit['excluded_events'])==1


@pytest.mark.parametrize('field,value',[('source_sha256','b'*64),('Exdistdt','2015-06-01'),('Btperdiv','0.3')])
def test_changed_event_requires_new_ruling(scoped,field,value):
    root,row=scoped;row[field]=value
    with pytest.raises(ValueError,match='changed'):
        apply_settlement_scope([row],root=root,start='2022-01-01')


def test_old_financial_year_with_new_execution_is_retained(scoped):
    root,row=scoped;row={**row,'Finyear':'2014.0','Exdistdt':'2015-06-01'}
    kept,_=apply_settlement_scope([row],root=root,start='2015-01-01')
    assert kept==[row]
