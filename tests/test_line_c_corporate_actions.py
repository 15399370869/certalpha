import importlib.util
from pathlib import Path
from copy import deepcopy

spec=importlib.util.spec_from_file_location('line_c_actions',Path(__file__).resolve().parents[1]/'scripts/line_c_corporate_actions.py')
line_c=importlib.util.module_from_spec(spec);spec.loader.exec_module(line_c)

def observation(digest='a',cash=1.0):
    return {'fields':{'Stkcd':'002142','Finyear':'2026','Disye':1.0,'Rank':1.0,
                     'Schedu':3.0,'Btperdiv':cash,'Perspt':None,'Pertran':None},
            'source_sha256':digest*64,'source_row':5,'first_observed_at_utc':'2026-10-30T13:00:00Z'}

def test_duplicate_observation_is_not_a_second_entitlement():
    a=observation();r=line_c.group_versions([a,deepcopy(a)])
    assert len(r)==1 and r[0]['version_count']==1
    assert r[0]['amounts_from_versions_summed'] is False

def test_conflicting_versions_quarantined_not_summed_or_overwritten():
    a=observation(cash=1);b=observation('b',cash=2)
    r=line_c.group_versions([a,b])[0]
    assert r['conflicts']=={'Btperdiv':['1','2']}
    assert len(r['observations'])==2
    assert a['fields']['Btperdiv']==1

def test_missing_and_explicit_zero_have_different_states():
    assert line_c.field_state(None)=='missing'
    assert line_c.field_state('0')=='explicit_zero'
    assert line_c.field_state(.5)=='reported_positive'

def test_identity_normalizes_numeric_parts_without_merging_distributions():
    a=observation();b=deepcopy(a);b['fields']['Rank']=2
    assert line_c.event_key(a['fields'])==('002142','2026','1','1')
    assert len(line_c.group_versions([a,b]))==2
