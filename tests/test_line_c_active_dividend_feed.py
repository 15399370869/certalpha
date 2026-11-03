import importlib.util
from pathlib import Path
from copy import deepcopy

s=importlib.util.spec_from_file_location('active_actions',Path(__file__).resolve().parents[1]/'scripts/line_c_active_dividend_feed.py')
c=importlib.util.module_from_spec(s);s.loader.exec_module(c)

def record(cash='0.4',date='2026-10-30'):
    return {'instrument':'002142','source_announcement_date':date,'Schedu':3,
        'record_date':'2026-11-04','ex_date':'2026-11-05','Perspt':'0','Pertran':'0','Btperdiv':cash,'raw_progress':'实施'}

def test_new_revision_and_provider_disappearance_are_distinct():
    a=record();key=c.observation_key(a)
    assert c.changes({}, {key:a})['new']==[key]
    b=record('0.45');d=c.changes({key:a},{key:b})
    assert d['revised']==[key] and not d['new']
    assert c.changes({key:a},{})['not_returned']==[key]
    assert a['Btperdiv']=='0.4'

def test_identical_rows_deduplicated_and_ambiguous_identity_quarantined():
    a=record();unique,collision=c.unique_records([a,deepcopy(a)])
    assert len(unique)==1 and not collision
    unique,collision=c.unique_records([a,record('0.45')])
    assert not unique and len(collision)==1

def test_partial_failure_or_empty_response_is_not_complete():
    assert c.coverage_status(300,299,[],{'002142':'timeout'})=='PARTIAL_OR_UNCERTAIN'
    assert c.coverage_status(300,299,['002142'],{})=='PARTIAL_OR_UNCERTAIN'
    assert 'NOT_FEED_COMPLETENESS' in c.coverage_status(300,300,[],{})

def test_old_announcement_with_future_ex_date_remains_relevant():
    a=record(date='2026-09-01');assert c.relevant(a)
    a['record_date']='2026-09-02';a['ex_date']='2026-09-03'
    assert not c.relevant(a)
