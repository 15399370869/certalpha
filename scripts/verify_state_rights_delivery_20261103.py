"""Recheck bound receipts and reproducible event outputs; never promote to full PIT."""
import os as _ca_os


def _ca_path(env_name, tail):
    """env 覆盖的个人路径解析 (CERTALPHA_* 环境变量), 未设置时退化为相对路径。"""
    return _ca_os.environ.get(env_name, "") + tail


def _ca_repo(tail):
    """仓库自身绝对路径的免硬编码推导 (scripts/tests -> parents[1])。"""
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1]) + tail

from pathlib import Path
import csv
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from decimal import Decimal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'certalpha_runs/state_rights_finance_closure_20261103_v1'


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    import pandas as pd
    from certalpha.pit_data import export_contract
    from certalpha.rights_issue_replay import ex_reference, replay_subscription
    from certalpha import csmar_loader as loader
    from certalpha.financial_date_supplements import apply_date_supplements
    from certalpha.state_rulings import load_rulings, verify_ruling, registry_hash

    state = json.loads((OUT / 'state_verification.json').read_text(encoding='utf-8'))
    rulings = load_rulings()
    if state['registry_sha256'] != registry_hash() or len(rulings) != state['rows'] or state['status'] != 'PASS_EXACT_22_CASES':
        raise ValueError('state verification binding changed')
    for rule in rulings.values():
        verify_ruling(rule, rule['expected_name'].strip().upper(), rule['expected_suspension_st'])

    sources = json.loads((OUT / 'finance_denominator_source_manifest.json').read_text(encoding='utf-8'))
    resset = Path(_ca_path('CERTALPHA_USER_ROOT', '/Documents/Codex/2026-10-09/d3-freeze/finance_source_audit/resset_delisting_20261102/RESSET_DELINFO_1.xlsx'))
    sources[str(resset)] = '6c3e35e20fea0f32fec619464af7dfd87fde4d12e4ab51214a65d79878a457f5'
    for path, expected in sources.items():
        if sha(path) != expected:
            raise ValueError('changed bound source: ' + path)
    (OUT / 'finance_denominator_source_manifest.json').write_text(json.dumps(sources, ensure_ascii=False, indent=2), encoding='utf-8')

    rights = json.loads((OUT / '002884_rights_replay.json').read_text(encoding='utf-8'))
    for receipt in rights['sources']:
        if sha(receipt['path']) != receipt['sha256']:
            raise ValueError('changed rights source')
    ref = ex_reference('15.89', '7.71', 57909102, 194547916)
    if ref != Decimal(rights['calculated_ex_reference']):
        raise ValueError('rights reference changed')
    raw = pd.read_csv(OUT / '002884_raw_event_window.csv', dtype=str).set_index('Trddt')
    prices, last = [], None
    for date in pd.bdate_range('2020-03-20', '2020-04-09'):
        day = date.strftime('%Y-%m-%d')
        if day == '2020-04-06':
            continue
        observed = day in raw.index
        if observed:
            last = raw.loc[day, 'Clsprc']
        if last is None:
            raise ValueError('missing initial valuation')
        prices.append({'date': day, 'close': last, 'suspended': not observed})
    replay = replay_subscription(prices, old_shares=1000, cash=10000, ratio='.3', subscription_price='7.71',
        payment_date='2020-03-23', ex_date='2020-03-31', available_date='2020-04-09')
    with (OUT / '002884_subscription_ledger.csv').open(encoding='utf-8-sig', newline='') as handle:
        saved = list(csv.DictReader(handle))
    if len(saved) != len(replay):
        raise ValueError('ledger length mismatch')
    for before, after in zip(saved, replay):
        for key, value in after.items():
            equal = before[key] == str(value) if key in ('date', 'suspended') else Decimal(before[key]) == Decimal(value)
            if not equal:
                raise ValueError(f'ledger mismatch {key} {after["date"]}')

    balances = loader._load_table('FS_Combas')
    disclosures = loader._load_table('FIN_PreDisclosure')
    supplemented = apply_date_supplements('FS_Combas', balances, disclosures)
    applied = int(supplemented['_first_disclosure_supplement'].notna().sum())
    if applied != 35:
        raise ValueError('financial supplement count changed')

    tests = ET.parse(OUT / 'tests_verified.xml').getroot()
    suites = list(tests.iter('testsuite'))
    if sum(int(s.attrib.get('failures', 0)) + int(s.attrib.get('errors', 0)) for s in suites):
        raise ValueError('regression suite failed')
    legacy = (OUT / 'legacy_loader_regression.log').read_text(encoding='utf-8')
    if '[FAIL]' in legacy or '14 / 14' not in legacy:
        raise ValueError('standalone loader regression incomplete or failed')
    export_contract(OUT / 'pit_field_contract_v5.json')
    summary = {'status': 'PASS_BOUNDED_DELIVERY_VERIFICATION', 'state_cases': len(rulings),
        'rights_ledger_reproduced': True, 'financial_supplements_reverified': applied,
        'pytest_passed': sum(int(s.attrib['tests']) for s in suites), 'standalone_loader_checks_passed': 14,
        'full_market_PIT_certified': False, 'production_rights_executor_integrated': False}
    (OUT / 'delivery_verification.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    paths = list(OUT.rglob('*')) + [ROOT / p for p in (
        'certalpha/csmar_loader.py', 'certalpha/st_evidence.py', 'certalpha/state_rulings.py',
        'certalpha/financial_date_supplements.py', 'certalpha/rights_issue_replay.py', 'certalpha/pit_data.py',
        'scripts/close_finance_denominator_20261103.py', 'scripts/collect_state_rights_closure_20261103.py',
        'scripts/verify_state_rights_delivery_20261103.py', 'tests/test_st_evidence.py',
        'tests/test_rights_issue_replay.py', 'tests/test_pit_version_chain.py',
        'tests/test_csmar_loader.py', 'tests/test_adjustment_quarantine.py', 'tests/test_pit_quality_scope.py',
        'profiles/pku_certalpha/state_conflict_rulings_20261103_v1.json',
        'profiles/pku_certalpha/financial_date_supplements_20261103_v1.json',
        'docs/state_rights_finance_closure_20261103_v1.md')]
    files = {str(path.relative_to(ROOT)): sha(path) for path in sorted(set(paths))
             if path.is_file() and path.name != 'delivery_manifest.json'}
    manifest = {'scope': 'bounded state/rights/finance/coverage closure; not full PIT certification',
        'files': files, 'source_manifest': 'finance_denominator_source_manifest.json',
        'prior_failed_attempts_retained': ['tests_final.xml'],
        'result': summary}
    (OUT / 'delivery_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
