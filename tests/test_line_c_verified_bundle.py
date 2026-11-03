import importlib.util
from pathlib import Path
from copy import deepcopy
import pytest
from certalpha.daily_sim_campaign import sha
from certalpha.evaluation_protocol import content_hash
from certalpha.strict_execution_inputs import SettlementBook

spec=importlib.util.spec_from_file_location('verified_bundle',Path(__file__).resolve().parents[1]/'scripts/line_c_build_verified_bundle.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def package(tmp_path):
    source=tmp_path/'issuer.pdf';source.write_bytes(b'fixture issuer facts')
    row={'event_id':'ISSUER/000001/fixture','instrument':'000001','record_date':'2026-11-06',
        'ex_date':'2026-11-09','pay_date':'2026-11-09','cash_dividend_per_share':'0.10',
        'cash_tax_basis':'issuer_reported_gross','split_numerator':1,'split_denominator':1,
        'ex_reference_cash_adjustment_per_share':'0.0994331','source_ref':str(source),'source_sha256':sha(source)}
    body={'schema':'certalpha.reviewed-dated-action-bundle/v1','rows':[row],'source_files_sha256':{str(source):sha(source)}}
    body['sha256']=content_hash(body);return body

def test_reference_adjustment_does_not_replace_holder_cash(tmp_path):
    rows=module.require_bundle(package(tmp_path));book=SettlementBook(rows,'2026-10-31')
    book.after_close('2026-11-06',{'000001':100})
    book.before_open('2026-11-09',{'000001':100})
    assert book.receivable_cents==1000

def test_source_changes_block_consumption(tmp_path):
    p=package(tmp_path);Path(next(iter(p['source_files_sha256']))).write_bytes(b'changed')
    with pytest.raises(ValueError,match='source changed'):module.require_bundle(p)

def test_same_day_identity_collision_never_double_credits(tmp_path):
    p=package(tmp_path);row=deepcopy(p['rows'][0]);row['event_id']='another_source_id';p['rows'].append(row)
    p['sha256']=content_hash({k:v for k,v in p.items() if k!='sha256'})
    with pytest.raises(ValueError,match='same-day event'):module.require_bundle(p)
